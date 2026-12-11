import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'study'))
import finetune
from core import dump


class FineTuneEvaluationRunnerTest(unittest.TestCase):
    def test_all_three_variants_and_resume_without_new_calls(self):
        config=json.loads((ROOT/'study/finetune_config.json').read_text())
        calls=[]
        fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda:None))
        fake_peft=types.SimpleNamespace(PeftModel=types.SimpleNamespace(from_pretrained=lambda base,*args,**kwargs:base))
        fake_transformers=types.SimpleNamespace(set_seed=lambda seed:None)
        def fake_base(conf):
            return types.SimpleNamespace(config=types.SimpleNamespace(use_cache=False),eval=lambda:None),types.SimpleNamespace(padding_side='right')
        def fake_batch(model,tokenizer,texts,instruction,max_tokens):
            calls.extend(texts)
            return [dict(raw='{"label":"neutral"}',status='ok',strict_status='ok',label='neutral',strict_label='neutral') for _ in texts]
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            run.mkdir()
            dump(run/'finetune_config.json',config)
            dump(run/'training_complete.json',dict(backend='OFFLINE TEST'))
            for arm in ['ordinary','framing']:
                path=run/arm/'adapter'
                path.mkdir(parents=True)
                dump(path/'adapter_config.json',dict(base_model_name_or_path=config['model_id'],r=config['lora_rank'],target_modules=config['target_modules']))
                (path/'adapter_model.safetensors').write_bytes(b'OFFLINE TEST, NOT WEIGHTS')
                dump(run/arm/'completed.json',dict(adapter_files_sha256=finetune.adapter_checksums(path)))
            with patch.dict(sys.modules,{'torch':fake_torch,'peft':fake_peft,'transformers':fake_transformers}), \
                 patch.object(finetune,'load_base',side_effect=fake_base), \
                 patch.object(finetune,'safe_infer_batch',side_effect=fake_batch), \
                 patch.object(finetune,'environment',return_value=dict(backend='OFFLINE TEST')), \
                 contextlib.redirect_stdout(io.StringIO()):
                output=finetune.evaluate_adapters(config,ROOT/'study/data',run)
                self.assertEqual(len(calls),1488)
                report=json.loads((output/'test_first_object_all.json').read_text())
                self.assertEqual(len(report['common_ids']),100)
                self.assertTrue(all(r['framed_accuracy']==.5 for r in report['summary']))
                self.assertTrue(all(r['changed_label_rate']==0 for r in report['summary']))
                held=json.loads((output/'test_first_object_unseen_prefix.json').read_text())
                self.assertEqual(len(held['common_ids']),36)
                self.assertTrue(json.loads((output/'completion.json').read_text())['all_jobs_attempted'])
                finetune.evaluate_adapters(config,ROOT/'study/data',run)
                self.assertEqual(len(calls),1488)


if __name__=='__main__':unittest.main()
