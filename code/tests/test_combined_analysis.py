import copy
import unittest

from study.combined_analysis import complete_ids, summarize


def fixture():
    items = [dict(id='a', reference_label='positive'), dict(id='b', reference_label='negative')]
    records = {}
    for c in ('qwen_baseline','qwen_ordinary','qwen_framing'):
        for x in items:
            for f in ('original','neutral','optimistic','pessimistic'):
                records[c,x['id'],f] = dict(status='ok',label=x['reference_label'])
    return items,records


class CombinedAnalysisTests(unittest.TestCase):
    def test_incomplete_story_is_removed_from_every_compared_condition(self):
        items,records=fixture()
        records['qwen_ordinary','a','optimistic']=dict(status='error',error='Unavailable')
        result=summarize(records,items,['qwen_baseline','qwen_ordinary','qwen_framing'],'test')
        self.assertEqual(result['common_ids'],['b'])
        self.assertTrue(all(r['stories']==1 and r['framed_texts']==3 for r in result['summary']))
        self.assertEqual(result['excluded'][0]['unavailable'],[dict(condition='qwen_ordinary',frame='optimistic',error='Unavailable')])
        self.assertEqual(complete_ids(records,items,['qwen_baseline','qwen_framing']),['a','b'])

    def test_accuracy_and_instability_are_distinct_with_stable_wrong_answers(self):
        items,records=fixture()
        for f in ('neutral','optimistic','pessimistic'):
            records['qwen_framing','a',f]['label']='negative'
        result=summarize(records,items,['qwen_framing'],'test')['summary'][0]
        self.assertEqual(result['accuracy'],.5)
        self.assertEqual(result['changed_label_rate'],0.)
        self.assertEqual(result['original_accuracy'],1.)
        self.assertEqual(result['changed_including_original'],1)
        self.assertEqual(result['prediction_counts'],dict(negative=6))

    def test_paired_difference_uses_story_ids_in_shared_order(self):
        items,records=fixture()
        records['qwen_baseline','a','pessimistic']['label']='negative'
        records['qwen_ordinary','b','optimistic']['label']='positive'
        report=summarize(records,items,['qwen_baseline','qwen_ordinary','qwen_framing'],'test')
        comparisons={(r['left'],r['right']):r for r in report['paired_comparisons']}
        self.assertEqual(comparisons['qwen_baseline','qwen_ordinary']['change_rate_difference'],0.)
        self.assertEqual(comparisons['qwen_ordinary','qwen_framing']['change_rate_difference'],.5)
        self.assertEqual(comparisons['qwen_ordinary','qwen_framing']['n'],2)

    def test_original_control_required_and_inputs_are_not_mutated(self):
        items,records=fixture();before=copy.deepcopy(records)
        summarize(records,items,['qwen_baseline'],'test')
        self.assertEqual(before,records)
        records.pop(('qwen_baseline','b','original'))
        self.assertEqual(complete_ids(records,items,['qwen_baseline']),['a'])


if __name__=='__main__':
    unittest.main()
