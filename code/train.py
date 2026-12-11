import argparse
import json
from parse_config import ConfigParser
from trainer import Trainer


def main(default_config='configs/train.json'):
    parser = argparse.ArgumentParser(description='Run the frozen Facts vs Framing experiment through the PyTorch Template layout.')
    parser.add_argument('-c','--config',default=default_config)
    parser.add_argument('--output-root',help='Optional run/output directory, e.g. a mounted Drive directory')
    parser.add_argument('--dry-run',action='store_true',help='Verify data and print the plan without importing torch')
    args = parser.parse_args()
    trainer=Trainer(ConfigParser(args.config),args.output_root)
    if args.dry_run:print(json.dumps(trainer.plan(),ensure_ascii=False,indent=2))
    else:trainer.run()


if __name__=='__main__':main()
