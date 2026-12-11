"""Check frozen data, recorded code hashes and optional adapter files on CPU."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_loader import FinancialNewsDataLoader
from utils import read_json,file_sha256
from study.core import sha


def verify(require_weights=False):
    result=FinancialNewsDataLoader().verify()
    protocol=read_json(ROOT/'study/protocol.json')
    config=read_json(ROOT/'study/finetune_config.json')
    for settings in (protocol,config):
        for filename,checksum in settings['implementation_sha256'].items():
            assert file_sha256(ROOT/'study'/filename)==checksum,filename
    source=ROOT/'artifacts/finetune/training'
    assert read_json(source/'finetune_config.json')==config
    for arm in ('ordinary','framing'):
        completion=read_json(source/arm/'completed.json')
        assert completion['config_sha256']==sha(config)
        missing=[]
        for name,checksum in completion['adapter_files_sha256'].items():
            path=source/arm/'adapter'/name
            if not path.exists():missing.append(name)
            else:assert file_sha256(path)==checksum,str(path)
        if require_weights and missing:raise FileNotFoundError('Adapter files absent: '+str(missing))
        result[arm]=dict(global_steps=completion['global_steps'],missing_optional_files=missing)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--require-weights',action='store_true')
    args=parser.parse_args();print(json.dumps(verify(args.require_weights),ensure_ascii=False,indent=2))
