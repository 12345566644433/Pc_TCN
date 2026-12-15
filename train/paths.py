"""Resolve project-relative paths without changing directories or creating files on import."""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re


def read_config(path='config.json'):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name.endswith('.'):
        raise ValueError(f'Invalid dataset or run identifier: {name!r}')
    return name


def run_id(tag=''):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    return checked_name(f'{stamp}_{tag}' if tag else stamp)


@dataclass(frozen=True)
class Paths:
    raw: Path = Path('data')
    datasets: Path = Path('params/datasets')
    models: Path = Path('params')
    logs: Path = Path('logs')
    figures: Path = Path('figures')

    @classmethod
    def from_config(cls, cfg):
        return cls(**{k: Path(v) for k, v in cfg.get('paths', {}).items()})

    def create_outputs(self):
        for path in (self.models, self.logs, self.figures):
            path.mkdir(parents=True, exist_ok=True)

    def saved_config(self, timestamp):
        cfg = read_config(self.models / f'config_{checked_name(timestamp)}.json')
        if 'version' in cfg['data'] and not cfg['data'].get('manifest_sha256'):
            raise ValueError('Saved run is missing its dataset fingerprint')
        return cfg
