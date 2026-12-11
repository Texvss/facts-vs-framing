import json
import shutil
import sys
from pathlib import Path

from base import BaseTrainer
from data_loader import FinancialNewsDataLoader
from logger import get_logger
from utils import ROOT, read_json, file_sha256
from study.core import sha


class Trainer(BaseTrainer):
    def __init__(self, config, output_root=None):
        self.config = config
        self.output_root = Path(output_root).resolve() if output_root else None
        self.log = get_logger()

    def plan(self):
        task = self.config['task']
        return dict(task=task, device='CPU' if task == 'analyze' else 'CUDA T4 or equivalent',
                    inference_calls=2480 if task == 'inference' else 1488 if task == 'evaluate_adapters' else 0,
                    extraction_calls=744 if task == 'inference' else 0,
                    optimizer_steps_per_adapter=113 if task == 'train_adapters' else 0,
                    output=str(self.output_root or self.config.resolve('output_root')),
                    data=FinancialNewsDataLoader().verify())

    def run(self):
        self.log.info(json.dumps(self.plan(), ensure_ascii=False))
        task = self.config['task']
        output = self.output_root or self.config.resolve('output_root')
        if task == 'analyze':
            from study.combined_analysis import run
            return run(self.config.resolve('inference_results'), self.config.resolve('finetune_results'),
                       ROOT/'study/data', ROOT/'study/finetune_config.json', output)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('This task requires a CUDA GPU. Use Colab T4; replay analysis works on Mac/CPU.')
        if task == 'inference':
            sys.path.insert(0, str(ROOT/'study'))
            from run_colab import run_all
            return run_all(ROOT/'study', batch_size=self.config['trainer']['batch_size'], output_root=output)
        from study.finetune import run_training, evaluate_adapters
        frozen = read_json(ROOT/'study/finetune_config.json')
        if task == 'train_adapters':
            return run_training(frozen, ROOT/'study/data', output, ROOT/'study/finetune.py',
                                run_smoke=self.config['trainer'].get('run_smoke', True))
        if task == 'evaluate_adapters':
            if self.config.config.get('use_archived_adapters'):
                run_dir = materialize_archived_adapters(output)
            else:
                run_dir = output/('run_'+sha(frozen)[:12])
            return evaluate_adapters(frozen, ROOT/'study/data', run_dir,
                                     batch_size=self.config['trainer']['batch_size'])
        raise ValueError(task)


def materialize_archived_adapters(output):
    frozen = read_json(ROOT/'study/finetune_config.json')
    destination = Path(output)/('run_'+sha(frozen)[:12])
    source = ROOT/'artifacts/finetune/training'
    destination.mkdir(parents=True, exist_ok=True)
    for arm in ('ordinary','framing'):
        for file in (source/arm).rglob('*'):
            if not file.is_file():continue
            target = destination/arm/file.relative_to(source/arm)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if file_sha256(target) != file_sha256(file):
                    raise ValueError('Existing run differs from archived adapter: '+str(target))
            else:shutil.copy2(file,target)
    for name in ('training_complete.json','finetune_config.json'):
        target=destination/name
        if target.exists() and file_sha256(target)!=file_sha256(source/name):
            raise ValueError('Existing archived-run metadata mismatch: '+name)
        if not target.exists():shutil.copy2(source/name,target)
    return destination
