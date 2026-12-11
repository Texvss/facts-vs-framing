from dataclasses import dataclass
from utils import ROOT, read_json


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    attention: str

    @classmethod
    def available(cls):
        return [cls(x['id'], x['revision'], x['attention']) for x in read_json(ROOT/'study/protocol.json')['models']]
