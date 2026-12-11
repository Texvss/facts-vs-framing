"""Offline scheduling/integrity checks. Fake outputs are never research results."""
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
import run_colab


class RunnerTest(unittest.TestCase):
    def test_complete_two_model_schedule_and_resume(self):
        protocol=json.loads((ROOT/'study/protocol.json').read_text())
        revision={m['id']:m['revision'] for m in protocol['models']}
        class FakeTokenizer:
            pad_token_id=0
        class Loader:
            @staticmethod
            def from_pretrained(model_id,**kwargs):
                if kwargs.get('device_map'):
                    return types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=revision[model_id]),
                                                 eval=lambda:None,get_memory_footprint=lambda:0)
                return FakeTokenizer()
        fake_torch=types.SimpleNamespace(float16='float16',version=types.SimpleNamespace(cuda='OFFLINE TEST'),
            cuda=types.SimpleNamespace(is_available=lambda:True,get_device_name=lambda i:'OFFLINE TEST',empty_cache=lambda:None))
        fake_transformers=types.SimpleNamespace(AutoTokenizer=Loader,AutoModelForCausalLM=Loader,
                                              BitsAndBytesConfig=lambda **kwargs:kwargs)
        calls=[]
        def fake_batch(model,tokenizer,texts,system,max_tokens):
            calls.extend(texts)
            extraction=system==protocol['prompts']['extraction']
            return [dict(raw=(text.split('\n\n',1)[-1] if extraction else '{"label":"neutral"}'),
                         hit_token_limit=False,input_tokens=1,output_tokens=1) for text in texts]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'torch':fake_torch,'transformers':fake_transformers}), \
                 patch.object(run_colab,'robust_batch',side_effect=fake_batch), \
                 patch.object(run_colab.importlib.metadata,'version',return_value='OFFLINE TEST'), \
                 contextlib.redirect_stdout(io.StringIO()):
                run=run_colab.run_all(ROOT/'study',output_root=tmp)
                self.assertEqual(len(calls),3224)
                for split,n in [('validation',24),('test',100)]:
                    report=json.loads((run/f'{split}_summary.json').read_text())
                    self.assertTrue(report['complete'])
                    self.assertEqual(report['common_complete_stories'],n)
                self.assertEqual(len(run_colab.read_rows(run/'responses.jsonl')),2480)
                self.assertEqual(len(run_colab.read_rows(run/'extractions.jsonl')),744)
                run_colab.run_all(ROOT/'study',output_root=tmp)
                self.assertEqual(len(calls),3224)


if __name__=='__main__':unittest.main()
