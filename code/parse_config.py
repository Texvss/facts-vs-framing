from utils import ROOT, read_json, resolve_path

TASKS = {'analyze', 'inference', 'train_adapters', 'evaluate_adapters'}


class ConfigParser:
    def __init__(self, path):
        self.path = resolve_path(path)
        self.config = read_json(self.path)
        if self.config.get('task') not in TASKS:
            raise ValueError('Unknown task: ' + str(self.config.get('task')))
        if not isinstance(self.config.get('trainer'), dict):
            raise ValueError('trainer configuration is required')

    def __getitem__(self, key):
        return self.config[key]

    def resolve(self, key):
        return resolve_path(self.config[key], ROOT)
