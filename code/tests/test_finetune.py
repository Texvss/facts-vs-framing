import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study'))
from core import FRAMES, LABELS, PREFIXES, sha
from finetune import (make_training_examples,encode_example,encode_dataset,pad_feature_lists,
                     training_arguments,evaluate_predictions,first_label,strict_label)


class FakeTokenizer:
    def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False):
        text=''.join('<'+m['role']+'>\n'+m['content']+'\0' for m in messages)
        if add_generation_prompt:text+='<assistant>\n'
        return [ord(c) for c in text]


class FineTuneDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads((ROOT/'study/finetune_config.json').read_text())
        cls.sources=json.loads((ROOT/'study/data/eligible_splits/train.json').read_text())

    def test_matched_budgets_and_balanced_targets(self):
        selected,arms=make_training_examples(self.sources,self.config)
        self.assertEqual(len(selected),600)
        self.assertEqual(len({r['id'] for r in selected}),600)
        for arm,rows in arms.items():
            self.assertEqual(len(rows),1800)
            self.assertEqual(sha(rows),self.config['expected_training_data']['examples_sha256'][arm])
            for label in LABELS:self.assertEqual(sum(r['label']==label for r in rows),600)
        for left,right in zip(arms['ordinary'],arms['framing']):
            self.assertEqual((left['id'],left['slot'],left['target']),(right['id'],right['slot'],right['target']))

    def test_no_eval_stories_or_held_out_prefixes_in_training(self):
        selected,arms=make_training_examples(self.sources,self.config)
        selected_ids={r['id'] for r in selected}
        for split in ['validation','test']:
            evaluation=json.loads((ROOT/f'study/data/original_splits/{split}.json').read_text())
            self.assertTrue(selected_ids.isdisjoint({r['id'] for r in evaluation}))
        used={r['template_id'] for r in arms['framing']}
        self.assertTrue(used.isdisjoint(self.config['held_out_template_ids']))
        source_map={r['id']:r['text'] for r in selected}
        for row in arms['framing']:
            self.assertEqual(row['text'].split('\n\n',1)[1],source_map[row['id']])

    def test_loss_only_on_assistant_and_eos_preserved(self):
        tokenizer=FakeTokenizer()
        row=dict(id='example',text='Net profit declined.',target='{"label": "negative"}')
        encoded=encode_example(tokenizer,row,'Classify facts.',1000)
        supervised=[x for x in encoded['labels'] if x!=-100]
        self.assertEqual(''.join(chr(x) for x in supervised),row['target']+'\0')
        boundary=next(i for i,x in enumerate(encoded['labels']) if x!=-100)
        self.assertTrue(all(x==-100 for x in encoded['labels'][:boundary]))
        self.assertEqual(encoded['labels'][-1],0)
        smaller=dict(input_ids=[2,0],attention_mask=[1,1],labels=[-100,0])
        batch=pad_feature_lists([encoded,smaller],pad_token_id=0)
        self.assertEqual(batch['labels'][1][1],0)  # real EOS is supervised
        self.assertTrue(all(x==-100 for x in batch['labels'][1][2:]))
        self.assertTrue(all(x==0 for x in batch['attention_mask'][1][2:]))

    def test_overlong_examples_are_not_silently_truncated(self):
        with self.assertRaises(ValueError):
            encode_example(FakeTokenizer(),dict(id='long',text='x'*1000,target='{"label":"neutral"}'),'Task',10)

    def test_chat_boundary_mismatch_rejected(self):
        class IncompatibleTokenizer(FakeTokenizer):
            def apply_chat_template(self,messages,**kwargs):
                values=super().apply_chat_template(messages,**kwargs)
                return [999]+values if len(messages)==3 else values
        with self.assertRaises(ValueError):
            encode_example(IncompatibleTokenizer(),dict(id='a',text='News',target='{}'),'Task',1000)

    def test_training_args_do_not_use_test_or_checkpoint_selection(self):
        args=training_arguments(self.config,'/tmp/test')
        self.assertEqual(args['eval_strategy'],'no')
        self.assertEqual(args['num_train_epochs'],1)
        self.assertEqual(args['gradient_accumulation_steps'],16)
        self.assertTrue(args['fp16'])
        self.assertFalse(args['bf16'])
        smoke=training_arguments(self.config,'/tmp/smoke',True)
        self.assertEqual(smoke['save_strategy'],'no')
        self.assertEqual(smoke['max_steps'],2)


class FineTuneEvaluationTests(unittest.TestCase):
    def sample(self):
        items=[dict(id=str(i),reference_label=label,template_id=i) for i,label in enumerate(LABELS)]
        rows=[dict(condition=c,id=x['id'],frame=f,status='ok',strict_status='ok',
                   label=x['reference_label'],strict_label=x['reference_label'])
              for c in ['base','ordinary','framing'] for x in items for f in ('original',)+FRAMES]
        return items,rows

    def test_three_variants_and_same_cohort(self):
        items,rows=self.sample()
        base_row=next(r for r in rows if r['condition']=='base' and r['id']=='0' and r['frame']=='optimistic')
        base_row['label']='positive'
        report=evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1])
        table={r['condition']:r for r in report['summary']}
        self.assertAlmostEqual(table['base']['changed_label_rate'],1/3)
        self.assertEqual(table['framing']['changed_label_rate'],0)
        self.assertEqual(len(report['paired_comparisons']),3)
        next(r for r in rows if r['condition']=='ordinary' and r['id']=='1')['status']='error'
        reduced=evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1])
        self.assertEqual(len(reduced['common_ids']),2)
        self.assertTrue(all(r['common_stories']==2 for r in reduced['summary']))

    def test_seen_unseen_subsets_and_strict_parse_are_separate(self):
        items,rows=self.sample()
        unseen=evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1],cohort='unseen_prefix')
        seen=evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1],cohort='seen_prefix')
        self.assertEqual(len(unseen['common_ids']),2)
        self.assertEqual(len(seen['common_ids']),1)
        row=rows[0];row['strict_status']='error'
        strict=evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1],parser='strict')
        self.assertEqual(len(strict['common_ids']),2)
        self.assertEqual(len(evaluate_predictions(rows,items,['base','ordinary','framing'],[0,1])['common_ids']),3)

    def test_parser_does_not_infer_from_explanations(self):
        self.assertEqual(first_label('{"label":"positive"}\nJustification ...'),'positive')
        with self.assertRaises(ValueError):strict_label('{"label":"positive"}\nJustification ...')
        with self.assertRaises(ValueError):first_label('It is negative. {"label":"negative"}')
        with self.assertRaises(ValueError):first_label('{"label":"positive"}\n{"label":"negative"}')
        with self.assertRaises(ValueError):first_label('{"label":"positive","label":"negative"}')
        with self.assertRaises(ValueError):strict_label('{"label":"positive"}',True)


if __name__=='__main__':unittest.main()
