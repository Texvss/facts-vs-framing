import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study'))
from core import FRAMES, LABELS, MODES, analyze, dump, sha
from posthoc_analysis import main_analysis, parse_first_object, reinterpret


class PosthocParsingTests(unittest.TestCase):
    def test_complete_label_with_cut_explanation_is_recoverable(self):
        row=dict(status='error',error='token limit reached',hit_token_limit=True,
                 raw='{"label":"negative"}\nJustification: a sentence that was cut',reference_label='positive')
        result=reinterpret(row)
        self.assertEqual(result['label'],'negative')
        self.assertEqual(result['status'],'ok')
        self.assertEqual(result['strict_status'],'error')
        self.assertTrue(result['recovered_from_strict_error'])
        self.assertTrue(result['hit_token_limit'])
        self.assertEqual(row['status'],'error')

    def test_no_guessing_from_prose_scalar_or_unfinished_json(self):
        for raw in ['The answer is negative.', '"negative"\n{"label":"negative"}',
                    '{"label":"neg', 'Explanation\n{"label":"positive"}',
                    '{"label":"positive"', '{"label":"unknown"}']:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):parse_first_object(raw)

    def test_duplicate_and_multiple_answers_rejected(self):
        for raw in ['{"label":"positive","label":"negative"}',
                    '{"label":"positive"}\n{"label":"negative"}',
                    '{"label":"neutral"}\n{"label":"neutral"}']:
            with self.assertRaises(ValueError):parse_first_object(raw)

    def test_optional_fences_supported_without_searching_ahead(self):
        for raw in ['```json\n{"label":"neutral"}\n```',
                    '```\n{"label":"neutral"}\n```\nAn explanation.']:
            self.assertEqual(parse_first_object(raw)['label'],'neutral')
        with self.assertRaises(ValueError):parse_first_object('```python\n{"label":"neutral"}\n```')

    def test_upstream_failed_extraction_cannot_be_repaired(self):
        result=reinterpret(dict(status='error',error='extraction failed',extraction_status='error',
                                raw='{"label":"positive"}'))
        self.assertEqual(result['status'],'error')
        self.assertNotIn('label',result)

    def test_reference_annotation_is_not_used_to_extract_label(self):
        row=dict(status='error',error='Extra data',raw='{"label":"neutral"}\nBecause ...')
        for reference in LABELS:
            self.assertEqual(reinterpret(dict(row,reference_label=reference))['label'],'neutral')

    def test_existing_accepted_labels_preserved(self):
        for label in LABELS:
            row=dict(status='ok',label=label,raw=json.dumps(dict(label=label)))
            result=reinterpret(row)
            self.assertEqual(result['label'],label)
            self.assertFalse(result['recovered_from_strict_error'])


class PosthocIntegrationTests(unittest.TestCase):
    def test_same_rule_for_both_models_source_unchanged_common_cases_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source'
            output=Path(tmp)/'analysis'
            source.mkdir()
            rows=[];datasets={}
            models=['model_a','model_b']
            for split in ['validation','test']:
                items=[dict(id=f'{split}_{i}',reference_label=label,source_text='Source.') for i,label in enumerate(LABELS)]
                datasets[split]=items
                dump(source/'data'/f'{split}_stimuli.json',items)
                for model in models:
                    for item in items:
                        for frame,mode in [('original','original')]+[(f,m) for f in FRAMES for m in MODES]:
                            rows.append(dict(model=model,id=item['id'],split=split,frame=frame,mode=mode,
                                             label=item['reference_label'],reference_label=item['reference_label'],
                                             status='ok',raw=json.dumps(dict(label=item['reference_label']))))
            # Both models have one recoverable format error. Reference annotations are not used in parsing.
            for model in models:
                row=next(r for r in rows if r['model']==model and r['id']=='test_0' and r['mode']=='original')
                row.update(status='error',error='token limit reached',hit_token_limit=True)
                row['raw']+='\nJustification: unfinished'
                row.pop('label')
            # A true upstream failure is retained, shrinking both models' common set equally.
            row=next(r for r in rows if r['model']=='model_b' and r['id']=='test_1' and r['mode']=='extract_facts' and r['frame']=='pessimistic')
            row.update(status='error',error='extraction failed',extraction_status='error')
            row.pop('label');row.pop('raw')
            (source/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            implementations={}
            for filename in ['core.py','run_colab.py']:
                data=b'# immutable source fixture\n'
                (source/filename).write_bytes(data)
                implementations[filename]=hashlib.sha256(data).hexdigest()
            dump(source/'protocol.json',dict(models=[dict(id=model) for model in models],
                                            implementation_sha256=implementations,
                                            data_sha256={split:sha(items) for split,items in datasets.items()}))
            for split,items in datasets.items():
                dump(source/f'{split}_summary.json',analyze([r for r in rows if r['split']==split],items,models))
            before={str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                metadata,reports=main_analysis(source,output)
            after={str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            self.assertEqual(metadata['new_model_requests'],0)
            self.assertEqual(metadata['recovered_classifications'],2)
            self.assertEqual(metadata['remaining_errors'],1)
            self.assertEqual(metadata['strict_accepted_labels_changed'],0)
            self.assertEqual(reports['test']['common_complete_stories'],2)
            self.assertEqual(reports['validation']['common_complete_stories'],3)
            self.assertTrue((output/'test_summary_strict_original.json').exists())
            self.assertTrue((output/'format_compliance.csv').exists())
            self.assertTrue((output/'recovered_classifications_audit.json').exists())

    def test_refuses_to_write_into_original_result_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)
            with self.assertRaises(ValueError):main_analysis(source,source/'derived')


if __name__=='__main__':unittest.main()
