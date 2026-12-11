"""Read the frozen datasets without importing GPU libraries."""
from collections import Counter
from utils import ROOT, read_json
from study.core import check_stimulus, normalize, sha


class FinancialNewsDataLoader:
    def __init__(self, root=ROOT):
        self.root = root
        self.folder = root / 'study' / 'data'

    def stimuli(self, split):
        if split not in ('validation', 'test'):
            raise ValueError('Use validation or test')
        rows = read_json(self.folder / (split + '_stimuli.json'))
        for row in rows:
            check_stimulus(row)
        return rows

    def verify(self):
        protocol = read_json(self.root / 'study/protocol.json')
        config = read_json(self.root / 'study/finetune_config.json')
        selected = read_json(self.root / 'study/finetune_data/selected_train_sources.json')
        report = {}
        for split in ('validation', 'test'):
            rows = self.stimuli(split)
            assert sha(rows) == protocol['data_sha256'][split] == config['evaluation_data_sha256'][split]
            assert not ({x['id'] for x in selected} & {x['id'] for x in rows})
            assert not ({normalize(x['text']) for x in selected} & {normalize(x['source_text']) for x in rows})
            report[split] = dict(stories=len(rows), labels=dict(Counter(x['reference_label'] for x in rows)))
        assert sha(selected) == config['expected_training_data']['selected_sources_sha256']
        report['training'] = dict(stories=len(selected), labels=dict(Counter(x['label'] for x in selected)))
        return report
