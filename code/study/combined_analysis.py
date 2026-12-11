"""Recompute experiment metrics from saved responses using only the standard library.

No training, inference, HTML reports or document generation.
First-phase parsing is post-hoc; fine-tuning parsing was declared before evaluation.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .core import FRAMES, analyze, bootstrap_mean, dump, macro_f1, sha
from .finetune import first_label, strict_label
from .posthoc_analysis import reinterpret

QWEN = 'Qwen/Qwen3-4B-Instruct-2507'
PHI = 'microsoft/Phi-3.5-mini-instruct'
CONDITIONS = {
    'qwen_baseline': ('Qwen · baseline', QWEN, 'baseline', '#64748b'),
    'qwen_ignore': ('Qwen · ignore emotion', QWEN, 'ignore_emotion', '#2879ae'),
    'qwen_extract': ('Qwen · extract facts', QWEN, 'extract_facts', '#16816c'),
    'qwen_ordinary': ('Qwen · ordinary LoRA', QWEN, 'ordinary', '#cf7d26'),
    'qwen_framing': ('Qwen · framing LoRA', QWEN, 'framing', '#7950a1'),
    'phi_baseline': ('Phi · baseline', PHI, 'baseline', '#64748b'),
    'phi_ignore': ('Phi · ignore emotion', PHI, 'ignore_emotion', '#2879ae'),
    'phi_extract': ('Phi · extract facts', PHI, 'extract_facts', '#16816c'),
}
QWEN_CONDITIONS = list(CONDITIONS)[:5]
FT_CONDITIONS = ['qwen_baseline', 'qwen_ordinary', 'qwen_framing']


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def complete_ids(records, items, conditions):
    """Use exactly the same complete stories for every row of a comparison."""
    return [x['id'] for x in items if all(
        (c, x['id'], f) in records and records[c, x['id'], f].get('status') == 'ok'
        for c in conditions for f in ('original',) + FRAMES)]


def summarize(records, items, conditions, cohort):
    ids = complete_ids(records, items, conditions)
    references = {x['id']: x['reference_label'] for x in items}
    summaries = []
    per_story = {}
    for c in conditions:
        truth = [references[rid] for rid in ids for _ in FRAMES]
        predictions = [records[c, rid, f]['label'] for rid in ids for f in FRAMES]
        change = [int(len({records[c, rid, f]['label'] for f in FRAMES}) > 1) for rid in ids]
        correctness = [sum(records[c, rid, f]['label'] == references[rid] for f in FRAMES) / 3 for rid in ids]
        per_story[c] = dict(zip(ids, change))
        summaries.append(dict(
            condition=c, name=CONDITIONS[c][0], cohort=cohort, stories=len(ids),
            framed_texts=len(truth), correct=sum(a == b for a, b in zip(truth, predictions)),
            accuracy=sum(correctness) / len(ids) if ids else None,
            macro_f1=macro_f1(truth, predictions), changed_stories=sum(change),
            changed_label_rate=sum(change) / len(ids) if ids else None,
            changed_label_bootstrap_ci95=bootstrap_mean(change),
            original_accuracy=sum(records[c, rid, 'original']['label'] == references[rid] for rid in ids) / len(ids) if ids else None,
            changed_including_original=sum(len({records[c, rid, f]['label'] for f in ('original',) + FRAMES}) > 1 for rid in ids),
            prediction_counts=dict(Counter(predictions)),
            per_frame_accuracy={f: sum(records[c, rid, f]['label'] == references[rid] for rid in ids) / len(ids) if ids else None for f in ('original',) + FRAMES},
        ))
    pairs = [('qwen_baseline', 'qwen_ignore'), ('qwen_baseline', 'qwen_extract'),
             ('phi_baseline', 'phi_ignore'), ('phi_baseline', 'phi_extract'),
             ('qwen_baseline', 'phi_baseline'), ('qwen_extract', 'phi_extract'),
             ('qwen_baseline', 'qwen_ordinary'), ('qwen_baseline', 'qwen_framing'),
             ('qwen_ordinary', 'qwen_framing')]
    comparisons = []
    for left, right in pairs:
        if left not in conditions or right not in conditions:
            continue
        differences = [per_story[left][rid] - per_story[right][rid] for rid in ids]
        comparisons.append(dict(left=left, right=right, n=len(ids), cohort=cohort,
                                change_rate_difference=sum(differences) / len(ids) if ids else None,
                                ci95=bootstrap_mean(differences)))
    excluded = [dict(id=x['id'], unavailable=[dict(condition=c, frame=f,
                      error=records.get((c, x['id'], f), {}).get('error', 'missing output'))
                      for c in conditions for f in ('original',) + FRAMES
                      if records.get((c, x['id'], f), {}).get('status') != 'ok'])
                for x in items if x['id'] not in ids]
    return dict(cohort=cohort, requested_stories=len(items), common_ids=ids,
                class_counts=dict(Counter(references[rid] for rid in ids)),
                excluded=excluded, summary=summaries, paired_comparisons=comparisons,
                interval_note='Exploratory paired story bootstrap, 2000 draws, seed 42, no multiplicity correction. A zero-event percentile interval [0,0] is degenerate, not evidence of zero population risk.')


def run(inference, finetune, data, config_path, output):
    inference, finetune, data, output = map(lambda p: Path(p).resolve(), (inference, finetune, data, output))
    if any(output == p or output.is_relative_to(p) for p in (inference, finetune, data)):
        raise ValueError('Output must be outside source result/data directories')
    sources = {f'inference/{name}': inference/name for name in ('responses.jsonl','extractions.jsonl','protocol.json')}
    sources.update({f'finetune/{name}': finetune/name for name in ('responses.jsonl',)})
    sources.update({f'data/{split}_stimuli.json': data/f'{split}_stimuli.json' for split in ('test','validation')})
    sources['data/finetune_config.json'] = Path(config_path).resolve()
    before = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    protocol = load(inference/'protocol.json'); config = load(config_path)
    datasets = {s: load(data/f'{s}_stimuli.json') for s in ('validation','test')}
    for split, items in datasets.items():
        if sha(items) != protocol['data_sha256'][split] or sha(items) != config['evaluation_data_sha256'][split]:
            raise ValueError('Frozen dataset mismatch: ' + split)
    items = datasets['validation'] + datasets['test']; by_id = {x['id']: x for x in items}
    original_rows = jsonl(inference/'responses.jsonl'); derived = [reinterpret(r) for r in original_rows]
    extraction_rows = jsonl(inference/'extractions.jsonl')
    extractions = {(r['model'],r['id'],r['frame']):r for r in extraction_rows}
    if len(extractions) != len(extraction_rows):raise ValueError('Duplicate extraction row')
    by_mode = {(r['model'],r['mode'],r['id'],r['frame']):r for r in derived}
    if len(by_mode) != len(derived):raise ValueError('Duplicate inference row')
    ft_rows = jsonl(finetune/'responses.jsonl')
    ft_key = {(r['condition'],r['id'],r['frame']):r for r in ft_rows}
    if len(ft_key) != len(ft_rows):raise ValueError('Duplicate fine-tuning row')
    for r in derived:
        x=by_id[r['id']]
        if r['split'] != x['split'] or r['reference_label'] != x['reference_label']:raise ValueError('Metadata mismatch')
        if r['mode'] in ('original','baseline','ignore_emotion'):
            text = x['source_text'] if r['frame']=='original' else x['versions'][r['frame']]
            if r['input_text'] != text:raise ValueError('Inference input mismatch')
        elif r.get('extraction_status') != 'error':
            if r.get('input_text') != extractions[r['model'],r['id'],r['frame']].get('raw'):raise ValueError('Extraction pipeline input mismatch')
    for r in ft_rows:
        x=by_id[r['id']]; text=x['source_text'] if r['frame']=='original' else x['versions'][r['frame']]
        if r['input_text']!=text or r['reference_label']!=x['reference_label'] or r['split']!=x['split'] or r['template_id']!=x['template_id']:raise ValueError('Fine-tuning metadata/input mismatch')
        if r.get('status')=='ok' and first_label(r['raw'])!=r['label']:raise ValueError('Fine-tuning parse mismatch')
        if r.get('strict_status')=='ok' and strict_label(r['raw'],r['hit_token_limit'])!=r['strict_label']:raise ValueError('Strict parse mismatch')
    if len(original_rows)!=2480 or len(ft_rows)!=1488 or len(extractions)!=744:raise ValueError('Unexpected run size')
    records={}
    for c,(_,model,mode,_) in CONDITIONS.items():
        for x in items:
            for f in ('original',)+FRAMES:
                if mode in ('ordinary','framing'):
                    r=ft_key[mode,x['id'],f]
                else:
                    r=by_mode[model,'original' if f=='original' else mode,x['id'],f]
                records[c,x['id'],f]=r
    base_differences=[dict(id=x['id'],frame=f) for x in items for f in ('original',)+FRAMES
                      if records['qwen_baseline',x['id'],f].get('label')!=ft_key['base',x['id'],f].get('label')]
    if base_differences:raise ValueError('Base rerun differs; do not silently combine phases: '+str(base_differences[:3]))
    reports={
        'common_test_97':summarize(records,datasets['test'],list(CONDITIONS),'all_approaches_common_test'),
        'qwen_test_100':summarize(records,datasets['test'],QWEN_CONDITIONS,'qwen_only_full_test'),
        'finetune_test_100':summarize(records,datasets['test'],FT_CONDITIONS,'finetune_full_test'),
        'finetune_seen_64':summarize(records,[x for x in datasets['test'] if x['template_id'] not in config['held_out_template_ids']],FT_CONDITIONS,'seen_prefix_families'),
        'finetune_unseen_36':summarize(records,[x for x in datasets['test'] if x['template_id'] in config['held_out_template_ids']],FT_CONDITIONS,'held_out_prefix_families'),
        'common_validation_22':summarize(records,datasets['validation'],list(CONDITIONS),'all_approaches_common_validation'),
        'finetune_validation_24':summarize(records,datasets['validation'],FT_CONDITIONS,'finetune_full_validation'),
    }
    strict_test=analyze([r for r in original_rows if r['split']=='test'],datasets['test'],[QWEN,PHI])
    audit=dict(first_phase_classifications=len(derived), strict_errors=sum(r['status']!='ok' for r in original_rows),
               recovered=sum(a['status']!='ok' and b['status']=='ok' for a,b in zip(original_rows,derived)),
               remaining_errors=sum(r['status']!='ok' for r in derived), strict_test_common_stories=strict_test['common_complete_stories'],
               finetune_classifications=len(ft_rows),finetune_errors=sum(r['status']!='ok' for r in ft_rows),
               finetune_strict_errors=sum(r.get('strict_status')!='ok' for r in ft_rows),
               qwen_base_rerun_compared=4*len(items),qwen_base_rerun_label_differences=base_differences)
    after={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in sources.items()}
    if before!=after:
        raise ValueError('Source file changed during analysis')
    output.mkdir(parents=True,exist_ok=True)
    dump(output/'metrics.json',dict(reports=reports,audit=audit,strict_original_test=strict_test))
    print('Common test:',len(reports['common_test_97']['common_ids']),'stories; Qwen-only test:',len(reports['qwen_test_100']['common_ids']),'stories')
    for row in reports['common_test_97']['summary']:
        print(f"{row['name']}: accuracy={row['accuracy']:.1%}, macro-F1={row['macro_f1']:.3f}, label changes={row['changed_stories']}/{row['stories']}")
    print('Metrics:', output/'metrics.json')
    return reports, audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference',type=Path,required=True)
    parser.add_argument('--finetune',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    parser.add_argument('--config',type=Path,default=Path(__file__).parent/'finetune_config.json')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/combined_analysis')
    args=parser.parse_args()
    run(args.inference,args.finetune,args.data,args.config,args.output)
