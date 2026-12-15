"""Publish and verify complete, ordered dataset versions for the 44-column feature schema."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train.paths import Paths, checked_name, read_config


HISTORICAL = 'historical-corrected'
# The original manifest predates file checksums. Pin the reviewed files independently.
HISTORICAL_HASHES = {
    'features_corrected.manifest.json': '55d552675524729da207983ef74eb258433c5ccad020f4e2bce694b5a5f45fd0',
    'features_corrected.npy': '27ba0bde15c8b4f7c20b98167725a774939d851ee82266ca3791e0c8ef3bedad',
    'labels.npy': 'a75cd3667908c5d8d6390296c88289d72f68b432b01305c82776accc958437bf',
    'features.npy': 'b2cb7bc88ea1fb143ac7ec2302ea7d5a97b0d2f12025d720d4c406ffa1a63e8d',
}
GEO = ['range', 'range_rate', 'speed', 'tangential_speed', 'rx', 'ry', 'rz',
       'vx', 'vy', 'vz', 'r1', 'v1', 'r2', 'v2', 'encounter_distance',
       'log10_max_proxy', 'min_offset_steps', 'window_min_distance']
STATIC = ['eccentricity', 'inclination', 'log_n', 'log_abs_bstar', 'log1p_age',
          'age_abs_bstar', 'age_n', 'perigee', 'apogee', 'period', 'phase1', 'phase2', 'phase3']
SCHEMA = GEO + [f'sat{i}_{name}' for i in (1, 2) for name in STATIC]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')


def _validate(x, y, identities, shape):
    if x.ndim != 3 or not x.size or x.shape[-1] != len(SCHEMA) or list(x.shape) != shape:
        raise ValueError(f'Invalid feature shape {x.shape}, expected {shape} with 44 channels')
    if y.shape != (len(x),) or len(identities) != len(x):
        raise ValueError('Feature, label and identity counts must match')
    if y.dtype.kind != 'f' or not np.isfinite(y).all() or (y <= 0).any() or (y > 1).any():
        raise ValueError('Expected finite floating-point labels in (0, 1]')
    if x.dtype.kind != 'f' or not np.isfinite(x).all():
        raise ValueError('Expected finite floating-point features')
    seen = set()
    for i, row in enumerate(identities):
        if row.get('row') != i or not row.get('TCA'):
            raise ValueError(f'Invalid identity order at row {i}')
        for key in ('sat_1', 'sat_2'):
            lines = row.get(key)
            if not isinstance(lines, list) or len(lines) != 2 or not all(lines):
                raise ValueError(f'Invalid {key} identity at row {i}')
        key = (row['TCA'], *row['sat_1'], *row['sat_2'])
        if key in seen:
            raise ValueError(f'Duplicate event at row {i}')
        seen.add(key)


def _read_bundle(root, version, expected=None, *, mmap_mode='r'):
    manifest = root / 'manifest.json'
    fingerprint = sha256(manifest)
    if expected is not None and expected != fingerprint:
        raise ValueError('Dataset manifest SHA-256 differs from saved run')
    meta = read_config(manifest)
    if meta.get('format') != 1 or meta.get('version') != version or meta.get('columns') != SCHEMA:
        raise ValueError('Dataset version or feature schema mismatch')
    for name in ('features.npy', 'labels.npy', 'identities.json'):
        verify_file(root / name, meta['sha256'][name])
    x = np.load(root / 'features.npy', mmap_mode=mmap_mode)
    y = np.load(root / 'labels.npy')
    rows = read_config(root / 'identities.json')
    _validate(x, y, rows, meta['shape'])
    if any(row['pc_gt'] != value for row, value in zip(rows, y)):
        raise ValueError('Label order does not match event identities')
    return x, y, fingerprint


def load_dataset(cfg):
    """Validate before fitting or slicing. Pin the manifest in the run configuration."""
    data = cfg['data']
    if 'version' not in data and not {'feature_path', 'label_path'} <= data.keys():
        raise ValueError('Missing data.version')
    version = checked_name(data.get('version', HISTORICAL))
    if data.get('unc_dim', 26) != 26:
        raise ValueError('Expected 26 static channels')
    expected = data.get('manifest_sha256')
    if version == HISTORICAL:
        # Accept legacy run configs only for the exact historical pair.
        root = Path(data.get('historical_dir', 'params'))
        for field, name in [('feature_path', 'features_corrected.npy'), ('label_path', 'labels.npy')]:
            if field in data and Path(data[field]).resolve() != (root / name).resolve():
                raise ValueError(f'Unverified legacy {field}. Select a published data.version')
        for name in ('features_corrected.manifest.json', 'features_corrected.npy', 'labels.npy'):
            verify_file(root / name, HISTORICAL_HASHES[name])
        fingerprint = HISTORICAL_HASHES['features_corrected.manifest.json']
        if expected is not None and expected != fingerprint:
            raise ValueError('Historical dataset fingerprint mismatch')
        meta = read_config(root / 'features_corrected.manifest.json')
        x = np.load(root / 'features_corrected.npy', mmap_mode='r')
        y = np.load(root / 'labels.npy')
        _validate(x, y, meta['identities'], meta['shape'])
        if hashlib.sha256(y.tobytes()).hexdigest() != meta['label_sha256']:
            raise ValueError('Historical label order mismatch')
    else:
        if 'feature_path' in data or 'label_path' in data:
            raise ValueError('Use data.version without legacy feature_path or label_path')
        root = Paths.from_config(cfg).datasets / version
        x, y, fingerprint = _read_bundle(root, version, expected)
    if data.get('seq_length', x.shape[1]) != x.shape[1]:
        raise ValueError('Configured sequence length does not match the dataset')
    data.update(version=version, manifest_sha256=fingerprint)
    return x, y


def new_dataset_path(cfg, version):
    target = Paths.from_config(cfg).datasets / checked_name(version)
    if version.lower() == HISTORICAL or target.exists():
        raise FileExistsError(f'Dataset version is reserved or already published: {version}')
    return target


def publish_dataset(cfg, version, x, y, units, *, source):
    """Validate the serialized files, then publish by a same-filesystem directory rename."""
    target = new_dataset_path(cfg, version)
    if cfg['data'].get('unc_dim', 26) != 26 or x.shape[1:] != (cfg['data']['seq_length'], len(SCHEMA)):
        raise ValueError('Feature dimensions disagree with configuration')
    rows = [dict(row=i, TCA=u['TCA'], sat_1=u['sat_1'], sat_2=u['sat_2'],
                 pc_gt=float(u['pc_gt'])) for i, u in enumerate(units)]
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix='.building-') as tmp:
        stage = Path(tmp) / version
        stage.mkdir()
        np.save(stage / 'features.npy', x, allow_pickle=False)
        np.save(stage / 'labels.npy', y, allow_pickle=False)
        (stage / 'identities.json').write_text(json.dumps(rows), encoding='utf-8')
        names = ('features.npy', 'labels.npy', 'identities.json')
        meta = dict(format=1, version=version, source=source, shape=list(x.shape),
                    columns=SCHEMA, settings=cfg['feature_generation'],
                    debris_phase=cfg.get('debris_phase', {}),
                    sha256={name: sha256(stage / name) for name in names})
        (stage / 'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        # Don't leave a Windows memory mapping open during rename or failure cleanup.
        _read_bundle(stage, version, mmap_mode=None)
        stage.rename(target)
    return target
