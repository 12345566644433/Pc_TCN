"""Rebuild features without changing the historical sample order or holdout."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday
from tqdm import tqdm

from feature_generator import Feature_Generator, _dedup_key
from train.artifacts import HISTORICAL_HASHES, new_dataset_path, publish_dataset, verify_file
from train.paths import Paths, read_config


def signature(pc, e1, n1, e2, n2):
    return (round(float(pc), 13), *(round(float(v), 9) for v in (e1, n1, e2, n2)))


def prepare(config_path, version):
    cfg = read_config(config_path)
    new_dataset_path(cfg, version)
    root = Path(cfg['data'].get('historical_dir', 'params'))
    for name in ('features.npy', 'labels.npy'):
        verify_file(root / name, HISTORICAL_HASHES[name])
    old = np.load(root / 'features.npy', mmap_mode='r')
    labels = np.load(root / 'labels.npy')
    lookup = defaultdict(list)
    seen = set()
    for path in sorted(Paths.from_config(cfg).raw.glob('*.json')):
        for unit in read_config(path):
            key = _dedup_key(unit)
            if key in seen:
                continue
            seen.add(key)
            a, b = (Satrec.twoline2rv(*unit[k]) for k in ('sat_1', 'sat_2'))
            lookup[signature(unit['pc_gt'], a.ecco, np.log(a.no_kozai),
                             b.ecco, np.log(b.no_kozai))].append(unit)
    rebuilt = np.empty_like(old, subok=False)
    identities = []
    settings = {k: cfg['feature_generation'][k] for k in (
        'delta_t_minutes', 'time_step_seconds', 'near_tca_minutes', 'near_tca_time_step_seconds')}
    for i in tqdm(range(len(labels)), desc='Rebuild matched samples', mininterval=5):
        candidates = lookup[signature(labels[i], old[i, 0, 18], old[i, 0, 20],
                                      old[i, 0, 31], old[i, 0, 33])]
        matched = []
        for unit in candidates:
            tca = datetime.strptime(unit['TCA'], '%Y-%m-%d %H:%M:%S.%f')
            gen = Feature_Generator(*unit['sat_1'], *unit['sat_2'], tca,
                                    unit.get('sat_1_name'), unit.get('sat_2_name'), cfg.get('debris_phase'))
            # Verify identity against the OLD propagation convention, including
            # integer seconds. Labels are used only to identify existing rows.
            jd, fr = jday(tca.year, tca.month, tca.day, tca.hour, tca.minute, tca.second)
            e1, r1, v1 = gen.sat1.sgp4(jd, fr)
            e2, r2, v2 = gen.sat2.sgp4(jd, fr)
            state = np.r_[np.subtract(r2, r1), np.subtract(v2, v1)]
            if e1 == e2 == 0 and np.allclose(state, old[i, -1, 4:10], rtol=0, atol=1e-7):
                matched.append((unit, gen))
        if len(matched) != 1:
            raise ValueError(f'Row {i}: expected one verified identity, got {len(matched)}')
        unit, gen = matched[0]
        values = gen.calculate_relative_features(*gen.generate_tca_centered_data(**settings))
        if values.shape != old[i].shape or not np.isfinite(values).all():
            raise ValueError(f'Invalid regenerated feature shape/values for row {i}')
        rebuilt[i] = values
        identities.append(unit)
    output = publish_dataset(cfg, version, rebuilt, labels, identities, source='historical-match')
    print(f'Published {len(labels)} matched events to {output}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    prepare(args.config, args.version)
