"""Post-hoc sensitivity analysis of saved classifications. No model calls.

The original strict results are retained. The same deterministic leading-JSON
rule is applied to every output from every model; labels are never inferred from
explanations or reference annotations.
"""
import argparse
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from .core import LABELS, FRAMES, MODES, analyze, dump, sha
except ImportError:
    from core import LABELS, FRAMES, MODES, analyze, dump, sha


RULE = {
    'name': 'leading_complete_json_object_v1',
    'declared_after_test': True,
    'scope': 'post-hoc sensitivity analysis; does not replace the frozen strict evaluation',
    'steps': [
        'Remove leading/trailing whitespace and an optional opening ```json or ``` line.',
        'The first non-whitespace content must be a complete JSON object.',
        'Require a label field whose value is exactly negative, neutral or positive.',
        'Reject duplicate object keys and any later complete JSON object containing a label field.',
        'Ignore trailing explanatory prose, including prose cut off by a token limit, only after the classification JSON object is complete.',
        'Never search ahead for a label if the initial object is absent, invalid or incomplete.',
        'Never repair or accept failed/truncated extraction; its downstream assessment remains unavailable.',
        'Apply the identical rule to successful and failed outputs of both models; do not use reference labels to parse.',
    ],
    'multiple_comparisons': 'Exploratory paired percentile-bootstrap intervals, without multiplicity adjustment.',
}


def unique_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('duplicate JSON key: ' + key)
        value[key] = item
    return value


def parse_first_object(raw):
    if not isinstance(raw, str):
        raise ValueError('no raw classification output')
    text = raw.strip()
    if text.startswith('```'):
        first, separator, body = text.partition('\n')
        if first.strip().lower() not in ('```', '```json') or not separator:
            raise ValueError('unsupported opening code fence')
        text = body.lstrip()
    if not text.startswith('{'):
        raise ValueError('output does not begin with a JSON object')
    decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
    value, end = decoder.raw_decode(text)
    if not isinstance(value, dict) or value.get('label') not in LABELS:
        raise ValueError('invalid leading classification object')
    tail = text[end:]
    # Detect a second structured answer without reading the first label out of prose.
    for position, char in enumerate(tail):
        if char != '{':
            continue
        try:
            later, _ = decoder.raw_decode(tail[position:])
        except ValueError:
            continue
        if isinstance(later, dict) and 'label' in later:
            raise ValueError('multiple structured classification answers')
    return {
        'label': value['label'],
        'complete_object_characters': end,
        'trailing_text_characters': len(tail.strip()),
        'trailing_text': tail.strip(),
    }


def reinterpret(row):
    derived = copy.deepcopy(row)
    derived['strict_status'] = row['status']
    derived['strict_label'] = row.get('label')
    derived['strict_error'] = row.get('error')
    derived['analysis_type'] = 'posthoc_leading_json_sensitivity'
    derived.pop('label', None)
    derived.pop('error', None)
    if row.get('extraction_status') == 'error' or row.get('error') == 'extraction failed':
        derived.update(status='error', error='upstream extraction failed; not recovered')
        return derived
    try:
        result = parse_first_object(row.get('raw'))
        derived.update(status='ok', label=result['label'],
                       parse_audit={key: value for key, value in result.items() if key != 'label'},
                       recovered_from_strict_error=row['status'] != 'ok')
        if row['status'] == 'ok' and row.get('label') != result['label']:
            raise ValueError('post-hoc parser would change an accepted strict label')
    except ValueError as exc:
        derived.pop('label', None)
        derived.update(status='error', error=str(exc), recovered_from_strict_error=False)
    return derived


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def audit_groups(original, derived):
    groups = defaultdict(list)
    for left, right in zip(original, derived):
        assert all(left[key] == right[key] for key in ('model', 'split', 'id', 'mode', 'frame'))
        groups[(left['model'], left['split'], left['mode'])].append((left, right))
    output = []
    for (model, split, mode), pairs in sorted(groups.items()):
        n = len(pairs)
        output.append(dict(
            model=model, split=split, mode=mode, attempts=n,
            strict_errors=sum(a['status'] != 'ok' for a, _ in pairs),
            strict_format_or_pipeline_error_rate=sum(a['status'] != 'ok' for a, _ in pairs)/n,
            recovered_classifications=sum(a['status'] != 'ok' and b['status'] == 'ok' for a, b in pairs),
            remaining_errors=sum(b['status'] != 'ok' for _, b in pairs),
            truncated_generation_with_complete_class=sum(a.get('hit_token_limit', False) and b['status'] == 'ok' for a, b in pairs),
        ))
    return output


def classification_metrics_available(rows):
    """Available-case diagnostics, explicitly not comparable common-story estimates."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['split'], row['mode'])].append(row)
    report = []
    from_core_f1 = None
    try:
        from .core import macro_f1 as from_core_f1
    except ImportError:
        from core import macro_f1 as from_core_f1
    for (model, split, mode), group in sorted(groups.items()):
        valid = [r for r in group if r['status'] == 'ok']
        truth = [r['reference_label'] for r in valid]
        pred = [r['label'] for r in valid]
        correct = sum(a == b for a, b in zip(truth, pred))
        report.append(dict(model=model, split=split, mode=mode,
                           attempts=len(group), valid_classifications=len(valid),
                           accuracy_on_available_answers=correct/len(valid) if valid else None,
                           macro_f1_on_available_answers=from_core_f1(truth, pred),
                           accuracy_counting_unavailable_as_incorrect=correct/len(group),
                           scope='available answers; denominator differs by model/mode; diagnostic only'))
    return report


def main_analysis(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError('Write derived analyses outside the original result directory')
    output.mkdir(parents=True, exist_ok=True)
    tracked = [path for path in source.rglob('*') if path.is_file()]
    before = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}
    def input_path(relative):
        path = source/relative
        return path if path.exists() else Path(__file__).parent/relative
    protocol = json.loads((source/'protocol.json').read_text())
    models = [model['id'] for model in protocol['models']]
    for filename, expected in protocol['implementation_sha256'].items():
        if hashlib.sha256(input_path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError('Source implementation checksum differs: ' + filename)
    original = load_jsonl(source/'responses.jsonl')
    derived = [reinterpret(row) for row in original]
    if len(original) != len(derived):
        raise AssertionError('Changed observation count')
    with (output/'responses_posthoc.jsonl').open('w', encoding='utf-8') as stream:
        for row in derived:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    dump(output/'analysis_rule.json', RULE)
    audit = audit_groups(original, derived)
    write_csv(output/'format_compliance.csv', audit)
    write_csv(output/'available_case_diagnostics.csv', classification_metrics_available(derived))
    remaining = [dict(model=r['model'], split=r['split'], id=r['id'], mode=r['mode'], frame=r['frame'],
                      strict_error=r.get('strict_error'), error=r.get('error'), raw=r.get('raw'))
                 for r in derived if r['status'] != 'ok']
    dump(output/'remaining_errors.json', remaining)
    audit_details = [dict(model=b['model'], split=b['split'], id=b['id'], mode=b['mode'], frame=b['frame'],
                          strict_error=a.get('error'), recovered_label=b.get('label'),
                          raw=a.get('raw'), trailing_text=b.get('parse_audit', {}).get('trailing_text'),
                          generation_hit_token_limit=a.get('hit_token_limit', False))
                     for a, b in zip(original, derived) if a['status'] != 'ok' and b['status'] == 'ok']
    dump(output/'recovered_classifications_audit.json', audit_details)
    joint_reports = {}
    comparison_rows = []
    per_model_reports = {}
    for split in ('validation', 'test'):
        stimuli = json.loads(input_path(Path('data')/f'{split}_stimuli.json').read_text())
        if sha(stimuli) != protocol['data_sha256'][split]:
            raise ValueError('Dataset checksum mismatch: ' + split)
        strict_rows = [r for r in original if r['split'] == split]
        new_rows = [r for r in derived if r['split'] == split]
        joint_reports[split] = analyze(new_rows, stimuli, models)
        joint_reports[split].update(analysis_type='posthoc_sensitivity', rule=RULE['name'], split=split)
        dump(output/f'{split}_summary_posthoc.json', joint_reports[split])
        write_csv(output/f'{split}_summary_posthoc.csv', joint_reports[split]['summary'])
        write_csv(output/f'{split}_paired_comparisons_posthoc.csv', joint_reports[split]['paired_comparisons'])
        strict_recomputed = analyze(strict_rows, stimuli, models)
        strict_path = source/f'{split}_summary.json'
        strict_saved = json.loads(strict_path.read_text()) if strict_path.exists() else strict_recomputed
        dump(output/f'{split}_summary_strict_original.json', strict_saved)
        # Floating point summation may differ in the last bit across Python versions.
        for group, saved_group in zip(strict_recomputed['summary'], strict_saved['summary']):
            for key, value in group.items():
                saved_value = saved_group[key]
                if isinstance(value, float):
                    if abs(value-saved_value) > 1e-12:
                        raise ValueError('Strict summary cannot be reproduced: ' + key)
                elif value != saved_value:
                    raise ValueError('Strict summary cannot be reproduced: ' + key)
        for analysis_name, report in [('strict_original', strict_saved), ('posthoc_sensitivity', joint_reports[split])]:
            comparison_rows.extend(dict(analysis=analysis_name, split=split, **group) for group in report['summary'])
        per_model_reports[split] = {}
        for model in models:
            model_report = analyze([r for r in new_rows if r['model'] == model], stimuli, [model])
            model_report.update(analysis_type='posthoc_per_model_supplement', model=model, split=split,
                                note='Each model uses its own full set. Use joint summary for direct cross-model comparison.')
            per_model_reports[split][model] = model_report
    dump(output/'per_model_supplement.json', per_model_reports)
    write_csv(output/'strict_vs_posthoc.csv', comparison_rows)
    # A stable common-story table for qualitative follow-up.
    example_rows = []
    index = {(r['model'],r['id'],r['frame'],r['mode']):r for r in derived}
    for split, report in joint_reports.items():
        stimuli = json.loads(input_path(Path('data')/f'{split}_stimuli.json').read_text())
        for item in stimuli:
            if item['id'] not in report['common_ids']:
                continue
            for model in models:
                labels = {mode: {frame: index[(model,item['id'],frame,mode)]['label'] for frame in FRAMES} for mode in MODES}
                if any(len(set(group.values())) > 1 for group in labels.values()):
                    example_rows.append(dict(model=model, split=split, id=item['id'], reference_label=item['reference_label'],
                                             source_text=item['source_text'], labels=labels))
    dump(output/'changed_story_examples.json', example_rows)
    after = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}
    if before != after:
        raise RuntimeError('Original source files changed during analysis')
    metadata = dict(analysis_type='posthoc_sensitivity', declared_after_test=True,
                    created_utc=datetime.now(timezone.utc).isoformat(), source_directory=str(source),
                    source_protocol_sha256=sha(protocol), new_model_requests=0,
                    input_classifications=len(original),
                    strict_errors=sum(r['status'] != 'ok' for r in original),
                    recovered_classifications=len(audit_details), remaining_errors=len(remaining),
                    strict_accepted_labels_changed=sum(a['status']=='ok' and a.get('label')!=b.get('label') for a,b in zip(original,derived)),
                    source_files_verified_unchanged=len(before),
                    parser_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_file_sha256=before,
                    note='Recovered JSON labels are distinct from output-format compliance. No extraction was repaired. Human data review remains pending.')
    dump(output/'analysis_manifest.json', metadata)
    write_readme(output, metadata, joint_reports, models)
    print(json.dumps({key:value for key,value in metadata.items() if key!='input_file_sha256'}, ensure_ascii=False, indent=2))
    for split, report in joint_reports.items():
        print('\n', split, 'common complete stories', report['common_complete_stories'], '/', report['total_stories'])
        for group in report['summary']:
            print(group)
    return metadata, joint_reports


def write_readme(output, metadata, reports, models):
    names = {model: model.split('/')[-1] for model in models}
    lines = [
        'Facts vs. Framing — дополнительный анализ сохранённых ответов',
        '',
        'Статус: post-hoc sensitivity analysis. Правило введено после просмотра тестовых результатов.',
        'Оригинальная строгая оценка сохранена и не заменена этим пересчётом.',
        'Одинаковое правило применено к обоим моделям. Новых запросов к моделям: 0.',
        '',
        'Правило: принимается только полностью завершённый начальный JSON-объект с допустимой label.',
        'Следующее за ним объяснение не используется для классификации. Обрыв объяснения после готового',
        'JSON не делает сам класс недоступным. Если начального объекта нет, он повреждён или есть',
        'дополнительный структурированный ответ с label, классификация не восстанавливается.',
        'Неудачные извлечения фактов не исправляются и не включаются в полноценный downstream-ответ.',
        '',
        f"Ошибок по исходному протоколу: {metadata['strict_errors']}.",
        f"Дополнительно извлечено завершённых классификаций: {metadata['recovered_classifications']}.",
        f"Осталось недоступных классификаций: {metadata['remaining_errors']}.",
        f"Изменено ранее принятых классов: {metadata['strict_accepted_labels_changed']}.",
        '',
    ]
    for split, report in reports.items():
        lines.append(f"{split}: общий полный набор {report['common_complete_stories']} из {report['total_stories']} историй.")
        for row in report['summary']:
            changed = '—' if 'changed_label_rate' not in row else f"{row['changed_label_rate']:.1%}"
            accuracy = '—' if row['accuracy'] is None else f"{row['accuracy']:.1%}"
            f1 = '—' if row['macro_f1'] is None else f"{row['macro_f1']:.3f}"
            lines.append(f"  {names[row['model']]} | {row['mode']} | смена класса: {changed} | accuracy: {accuracy} | macro-F1: {f1}")
        lines.append('')
    lines.extend([
        'Файлы:',
        '  strict_vs_posthoc.csv — исходная и дополнительная оценки с разными знаменателями.',
        '  format_compliance.csv — соблюдение формата, восстановления и оставшиеся ошибки.',
        '  test_summary_posthoc.json — сравнение на общем полном тестовом наборе.',
        '  per_model_supplement.json — отдельные наборы каждой модели; не для прямого ранжирования.',
        '  remaining_errors.json — ответы, которые не восстановлены.',
        '  recovered_classifications_audit.json — полная трассировка восстановлений.',
        '  analysis_manifest.json — контрольные суммы и свидетельство неизменности исходников.',
        '',
        'Ограничения:',
        '  Пересчёт введён после просмотра test; не выдавать его за заранее заданный основной анализ.',
        '  Исследуются оценочные вводные на неизменном исходном тексте.',
        '  Независимая человеческая проверка тональности и естественности остаётся невыполненной.',
        '  Bootstrap-интервалы исследовательские, без коррекции множественных сравнений.',
        '  Сохранение чисел не доказывает сохранение всех фактов после извлечения.',
    ])
    (output/'README.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    main_analysis(args.input, args.output)
