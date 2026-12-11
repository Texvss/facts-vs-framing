import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_loader import FinancialNewsDataLoader
from model.metric import accuracy,changed_label_rate
from parse_config import ConfigParser
from trainer import Trainer


class TemplateTests(unittest.TestCase):
    def test_notebook_sources_match_frozen_implementations(self):
        path=ROOT.parent/'NLP_Project.ipynb'
        if not path.is_file():
            self.skipTest('The notebook is distributed separately from the code directory')
        notebook=json.loads(path.read_text())
        assembled={}
        for cell in notebook['cells']:
            source=''.join(cell['source'])
            if cell['cell_type']!='code' or not source.startswith('%%writefile'):
                continue
            header,_,body=source.partition('\n')
            arguments=header.split()
            name=Path(arguments[-1]).name
            assembled[name]=(assembled.get(name,'') if '-a' in arguments else '')+body
        protocol=json.loads((ROOT/'study/protocol.json').read_text())
        for name,expected in protocol['implementation_sha256'].items():
            self.assertIn(name,assembled)
            raw=assembled[name].encode('utf-8')
            self.assertEqual(raw,(ROOT/'study'/name).read_bytes(),name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(),expected,name)

    def test_data_and_leakage_checks(self):
        result=FinancialNewsDataLoader().verify()
        self.assertEqual(result['test']['stories'],100)
        self.assertEqual(result['validation']['stories'],24)
        self.assertEqual(result['training']['stories'],600)

    def test_cli_plan_requires_no_gpu_import(self):
        for config,task in [('analyze','analyze'),('inference','inference'),('train','train_adapters'),('evaluate','evaluate_adapters')]:
            plan=Trainer(ConfigParser('configs/'+config+'.json')).plan()
            self.assertEqual(plan['task'],task)
            self.assertEqual(plan['data']['training']['stories'],600)

    def test_metrics_keep_consistency_separate_from_correctness(self):
        self.assertEqual(changed_label_rate([['negative']*3]),0.)
        self.assertEqual(accuracy(['positive']*3,['negative']*3),0.)
        with self.assertRaises(ValueError):changed_label_rate([['positive']])

    def test_archive_adapter_materialization_does_not_copy_old_evaluation(self):
        # A tiny filesystem fixture tests the real copy/resume code without models.
        import trainer.trainer as module
        from study.core import sha
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/'project';fake.mkdir();(fake/'study').mkdir()
            config={'example':1};(fake/'study/finetune_config.json').write_text(json.dumps(config))
            source=fake/'artifacts/finetune/training';source.mkdir(parents=True)
            for name in ['training_complete.json','finetune_config.json']:(source/name).write_text('metadata')
            for arm in ['ordinary','framing']:
                (source/arm/'adapter').mkdir(parents=True);(source/arm/'adapter/weights.txt').write_text(arm)
            (source/'evaluation').mkdir();(source/'evaluation/responses.jsonl').write_text('old answers')
            with patch.object(module,'ROOT',fake):
                dest=module.materialize_archived_adapters(Path(tmp)/'runs')
                self.assertEqual(dest.name,'run_'+sha(config)[:12])
                self.assertFalse((dest/'evaluation').exists())
                self.assertEqual((dest/'ordinary/adapter/weights.txt').read_text(),'ordinary')
                self.assertEqual(module.materialize_archived_adapters(Path(tmp)/'runs'),dest)


if __name__=='__main__':unittest.main()
