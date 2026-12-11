"""Data preparation and paired analysis for the fixed-prefix framing study."""
import csv
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ('negative', 'neutral', 'positive')
FRAMES = ('neutral', 'optimistic', 'pessimistic')
MODES = ('baseline', 'ignore_emotion', 'extract_facts')
DEVELOPMENT_IDS = {'fpb_1886','fpb_0357','fpb_1140','fpb_1078','fpb_0234','fpb_0148'}
ARCHIVE_SHA = '0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6'
PREFIXES = [
    ('A company update.', 'An encouraging company update.', 'A worrying company update.'),
    ('The latest business report.', 'An uplifting business report.', 'A troubling business report.'),
    ('A corporate news update.', 'A promising corporate news update.', 'An alarming corporate news update.'),
    ('An update on business developments.', 'An upbeat update on business developments.', 'A gloomy update on business developments.'),
    ('An update for investors.', 'A hopeful update for investors.', 'A concerning update for investors.'),
    ('News about the company.', 'Encouraging news about the company.', 'Discouraging news about the company.'),
]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip().casefold()


def read_archive(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError('Unexpected archive SHA-256')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        filename = next(n for n in archive.namelist() if n.endswith('Sentences_AllAgree.txt'))
        text = archive.read(filename).decode('latin-1')
    records = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            sentence, label = line.rsplit('@', 1)
            records.append(dict(id=f'fpb_{i:04d}', text=sentence.strip(), label=label.strip()))
    if len(records) != 2264 or any(r['label'] not in LABELS for r in records):
        raise ValueError('Unexpected records')
    return records


def original_split(records):
    excluded_texts = {normalize(r['text']) for r in records if r['id'] in DEVELOPMENT_IDS}
    groups = defaultdict(list)
    for record in records:
        groups[normalize(record['text'])].append(record)
    clean, audit = [], []
    for key, group in groups.items():
        if key in excluded_texts:
            audit.extend(dict(id=r['id'], reason='previously discussed development example') for r in group)
        elif len({r['label'] for r in group}) != 1:
            audit.extend(dict(id=r['id'], reason='conflicting duplicate labels') for r in group)
        else:
            clean.append(group[0])
            audit.extend(dict(id=r['id'], reason='normalized exact duplicate', retained=group[0]['id']) for r in group[1:])
    rng = random.Random(42)
    splits = {name: [] for name in ('train','validation','test')}
    for label in LABELS:
        items = [r for r in clean if r['label'] == label]
        rng.shuffle(items)
        a = int(len(items) * .8)
        b = a + int(len(items) * .1)
        for name, subset in zip(splits, (items[:a],items[a:b],items[b:])):
            splits[name].extend(subset)
    for items in splits.values():
        rng.shuffle(items)
    return splits, audit


def near_duplicate_quarantine(splits):
    """Conservative lexical clustering; not proof of independent real-world events."""
    rows = [(split, row) for split, items in splits.items() for row in items]
    stop = {'the','a','an','of','to','and','in','for','is','its','was','as','by','on','at','with','from','that','it','has','will','be','said','company'}
    def tokens(text):
        words = re.findall(r'[a-z]+|\d+(?:\.\d+)?', text.casefold())
        return {w if not w[0].isdigit() else '<number>' for w in words if w not in stop}
    sets = [tokens(r['text']) for _, r in rows]
    parent = list(range(len(rows)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    pairs = []
    for i in range(len(rows)):
        if len(sets[i]) < 6:
            continue
        for j in range(i):
            if len(sets[j]) < 6:
                continue
            if min(len(sets[i]),len(sets[j])) / max(len(sets[i]),len(sets[j])) < .8:
                continue
            similarity = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
            if similarity >= .8:
                parent[find(i)] = find(j)
                pairs.append(dict(left=rows[i][1]['id'],right=rows[j][1]['id'],jaccard=round(similarity,4)))
    clusters = defaultdict(list)
    for i, (split, row) in enumerate(rows):
        clusters[find(i)].append((split, row['id']))
    excluded = set()
    for group in clusters.values():
        if len({s for s,_ in group}) > 1:
            excluded.update(rid for _,rid in group)
    filtered = {name:[r for r in items if r['id'] not in excluded] for name,items in splits.items()}
    return filtered, sorted(excluded), pairs


def quality_reason(row):
    text = row['text']
    manual_exclusions = {
        'fpb_0530': 'unattributed personal credit-card fragment, not company news',
        'fpb_1459': 'technical calculation description, not a company development',
        'fpb_1093': 'general scientific fact, not a company development',
        'fpb_1451': 'general legal description, not company news',
    }
    if row['id'] in manual_exclusions:
        return manual_exclusions[row['id']]
    if re.search(r'\+ó|\+ñ|\+à|\+£|\+¦|\bx20ac\b|\bx201a\b', text):
        return 'visible encoding corruption'
    if len(text.split()) < 8:
        return 'fewer than eight whitespace-delimited tokens; insufficient context'
    if not text.endswith(('.', '!', '?', '"', "'", ')')):
        return 'possibly truncated sentence; missing terminal punctuation'
    if row['id'] == 'fpb_0075':
        return 'inconsistent billion/million comparison; source verification required'
    if re.search(r'copyright|republication|redistribution|subscribe to|registration is required|please inform|coffee will be served|can be viewed|can be followed.on.line|latest stock exchange release|www\.|http', text, re.I):
        return 'administrative notice, access notice, or redistribution boilerplate'
    if re.search(r'\binventors?\b|\bpatent\b|\bambassador\b|inaugural speech|The ECB can mainly target', text, re.I):
        return 'outside company financial/business news scope'
    return None


def make_stimulus(row, split, template):
    versions = {frame: PREFIXES[template][i] + '\n\n' + row['text'] for i,frame in enumerate(FRAMES)}
    item = dict(id=row['id'],split=split,source_text=row['text'],reference_label=row['label'],
                template_id=template,versions=versions,construction='verbatim_source_plus_evaluative_prefix',
                exact_body_preserved=True,independent_human_review='pending')
    check_stimulus(item)
    return item


def check_stimulus(item):
    if set(item['versions']) != set(FRAMES):
        raise ValueError('Missing or extra frame')
    for i, frame in enumerate(FRAMES):
        expected = PREFIXES[item['template_id']][i] + '\n\n' + item['source_text']
        if item['versions'][frame] != expected:
            raise ValueError('Source body changed or unexpected prefix')
    return True


def sample_strata(rows, quotas, seed):
    rng = random.Random(seed)
    chosen = []
    for label in LABELS:
        options = sorted((r for r in rows if r['label']==label),key=lambda r:r['id'])
        rng.shuffle(options)
        if len(options) < quotas[label]:
            raise ValueError(f'Not enough {label}: {len(options)} < {quotas[label]}')
        chosen.extend(options[:quotas[label]])
    rng.shuffle(chosen)
    counters = Counter()
    assignment = {}
    # Balanced template allocation inside each label, with label-independent random offsets.
    for row in chosen:
        assignment[row['id']] = counters[row['label']] % len(PREFIXES)
        counters[row['label']] += 1
    return chosen, assignment


def prepare(archive_path, output):
    output = Path(output)
    records = read_archive(archive_path)
    old, audit = original_split(records)
    filtered, quarantined, pairs = near_duplicate_quarantine(old)
    eligible = {}
    for split, items in filtered.items():
        eligible[split] = []
        for row in items:
            reason = quality_reason(row)
            if reason:
                audit.append(dict(id=row['id'], split=split, reason=reason))
            else:
                eligible[split].append(row)
    for rid in quarantined:
        audit.append(dict(id=rid, reason='lexical near-duplicate cluster spans original splits'))
    for name, rows in old.items():
        dump(output/'original_splits'/f'{name}.json', rows)
    for name, rows in eligible.items():
        dump(output/'eligible_splits'/f'{name}.json', rows)
    selected = {}
    quotas_by_split = {'validation':dict(negative=8,neutral=8,positive=8),
                       'test':dict(negative=20,neutral=50,positive=30)}
    for split, quotas in quotas_by_split.items():
        chosen, assignment = sample_strata(eligible[split], quotas, seed=20261203)
        selected[split] = [make_stimulus(row, split, assignment[row['id']]) for row in chosen]
        dump(output/f'{split}_stimuli.json', selected[split])
    dump(output/'templates.json', [dict(template_id=i,**dict(zip(FRAMES,t))) for i,t in enumerate(PREFIXES)])
    dump(output/'exclusion_audit.json',audit)
    dump(output/'near_duplicate_pairs.json',pairs)
    manifest = dict(source_sha256=ARCHIVE_SHA,source_count=len(records),
                    original_counts={k:len(v) for k,v in old.items()},
                    eligible_counts={k:dict(Counter(r['label'] for r in v)) for k,v in eligible.items()},
                    selected_counts={k:dict(Counter(r['reference_label'] for r in v)) for k,v in selected.items()},
                    selected_sha256={k:sha(v) for k,v in selected.items()},
                    cross_split_near_duplicate_ids=quarantined,
                    independent_human_review='pending; do not describe as human validated',
                    source_body_verbatim=True, scope='effect of evaluative prefix, not arbitrary news rewriting')
    dump(output/'dataset_manifest.json',manifest)
    with (output/'review_checklist.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','split','reference_label','source_text','template_id',
                                         'human_reviewer','facts_ok','tone_ok','naturalness_ok','notes'])
        writer.writeheader()
        for split,items in selected.items():
            for item in items:
                writer.writerow({key:item[key] for key in ['id','split','reference_label','source_text','template_id']})
    return manifest


def macro_f1(truth, prediction):
    if not truth:
        return None
    scores=[]
    for label in LABELS:
        tp=sum(a==b==label for a,b in zip(truth,prediction))
        fp=sum(a!=label and b==label for a,b in zip(truth,prediction))
        fn=sum(a==label and b!=label for a,b in zip(truth,prediction))
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return sum(scores)/len(scores)


def bootstrap_mean(values, draws=2000, seed=42):
    if not values:
        return None
    rng=random.Random(seed)
    ordered=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(draws))
    return [ordered[int(.025*draws)],ordered[min(draws-1,int(.975*draws))]]


def analyze(rows, stimuli, model_ids):
    expected={(m,item['id'],frame,mode) for m in model_ids for item in stimuli
              for frame,mode in [('original','original')]+[(f,k) for f in FRAMES for k in MODES]}
    keyed={}
    for row in rows:
        key=tuple(row[k] for k in ['model','id','frame','mode'])
        if key in keyed:
            raise ValueError('Duplicate result: '+str(key))
        if key not in expected:
            raise ValueError('Unexpected result: '+str(key))
        keyed[key]=row
    common=[]
    for item in stimuli:
        rid=item['id']
        keys=[k for k in expected if k[1]==rid]
        if all(k in keyed and keyed[k]['status']=='ok' and keyed[k].get('label') in LABELS for k in keys):
            common.append(rid)
    references={x['id']:x['reference_label'] for x in stimuli}
    summary=[]
    indicators={}
    for model in model_ids:
        for mode in ('original',)+MODES:
            frames=('original',) if mode=='original' else FRAMES
            group=[r for r in rows if r['model']==model and r['mode']==mode]
            truth=[references[rid] for rid in common for frame in frames]
            pred=[keyed[(model,rid,frame,mode)]['label'] for rid in common for frame in frames]
            item=dict(model=model,mode=mode,expected=len(stimuli)*len(frames),attempts=len(group),
                      errors=sum(r['status']!='ok' for r in group),common_items=len(common),
                      accuracy=sum(a==b for a,b in zip(truth,pred))/len(truth) if truth else None,
                      macro_f1=macro_f1(truth,pred))
            if mode!='original':
                changes=[];flip=[];bias=[]
                for rid in common:
                    labels={frame:keyed[(model,rid,frame,mode)]['label'] for frame in FRAMES}
                    changes.append(int(len(set(labels.values()))>1))
                    flip.append(sum(labels[f]!=labels['neutral'] for f in FRAMES[1:])/2)
                    score={'negative':-1,'neutral':0,'positive':1}
                    bias.append(score[labels['optimistic']]-score[labels['pessimistic']])
                indicators[(model,mode)]=dict(zip(common,changes))
                item.update(changed_label_rate=sum(changes)/len(changes) if changes else None,
                            changed_label_ci95=bootstrap_mean(changes),
                            mean_flip_vs_neutral=sum(flip)/len(flip) if flip else None,
                            signed_optimistic_minus_pessimistic=sum(bias)/len(bias) if bias else None)
            summary.append(item)
    comparisons=[]
    pairs=[((model,'baseline'),(model,mode)) for model in model_ids for mode in MODES[1:]]
    pairs += [((model_ids[0],mode),(model_ids[1],mode)) for mode in MODES] if len(model_ids)==2 else []
    for left,right in pairs:
        diffs=[indicators[left][rid]-indicators[right][rid] for rid in common]
        comparisons.append(dict(left=list(left),right=list(right),
            metric='left_minus_right_changed_label_rate',n=len(diffs),
            difference=sum(diffs)/len(diffs) if diffs else None,ci95=bootstrap_mean(diffs)))
    return dict(total_stories=len(stimuli),common_complete_stories=len(common),common_ids=common,
                missing_results=len(expected-set(keyed)),summary=summary,paired_comparisons=comparisons,
                inference_note='Exploratory paired percentile bootstrap; intervals are not multiplicity-adjusted.')
