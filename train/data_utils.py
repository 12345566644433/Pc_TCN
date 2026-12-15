import numpy as np
from sklearn.model_selection import train_test_split

from train.artifacts import HISTORICAL, load_dataset, verify_file


def split_indices(n, test_size=0.2, random_state=42):
    indices = np.arange(n)
    return train_test_split(indices, test_size=test_size, random_state=random_state)


def normalize_features(features, train_indices):
    mean = np.mean(features[train_indices], axis=(0, 1))
    std  = np.std(features[train_indices],  axis=(0, 1))
    std[std == 0] = 1.0
    return (features - mean) / std


def engineer_features(features, unc_dim=26):
    if features.ndim != 3 or features.shape[-1] != 44 or unc_dim != 26:
        raise ValueError('Expected 18 geometry + 26 static raw features')
    raw_geo  = features[:, :, :-unc_dim]
    raw_unc  = features[:, :, -unc_dim:]
    diff_geo = np.diff(raw_geo, axis=1, prepend=raw_geo[:, :1, :])
    return np.concatenate([raw_geo, diff_geo, raw_unc], axis=2)  


def validated_run_data(cfg, paths, run):
    """Check the dataset and the original split before replaying any saved model."""
    raw, labels = load_dataset(cfg)
    data = cfg['data']
    path = paths.models / f'scaler_{run}.npz'
    with np.load(path) as archive:
        saved = dict(archive)
    if 'manifest_sha256' not in saved and data['version'] == HISTORICAL:
        # All historical checkpoints and their frozen refinements used this exact scaler.
        verify_file(path, '0a0b1a5a8c5ffcfdcb1e707a0178ae25e5080507c4fa667f0f07e9d0aec8de83')
    elif str(saved.get('manifest_sha256')) != data['manifest_sha256']:
        raise ValueError('Scaler belongs to another dataset')
    expected = split_indices(len(raw), data['test_size'], data['random_state'])
    for key, values in zip(('train_indices', 'val_indices'), expected):
        if not np.array_equal(saved[key], values):
            raise ValueError(f'Saved {key} disagree with configured split')
    if int(saved['unc_dim']) != 26 or any(
            saved[k].shape != (62,) or not np.isfinite(saved[k]).all() for k in ('std', 'mean')
    ) or (saved['std'] <= 0).any():
        raise ValueError('Invalid saved standardization parameters')
    return raw, labels, saved


def load_hybrid_data(cfg, scaler_path=None):
    features, labels = load_dataset(cfg)
    data = cfg['data']
    unc_dim = data.get('unc_dim', 26)
    train_indices, val_indices = split_indices(len(features), data['test_size'], data['random_state'])

    features = engineer_features(features, unc_dim)
    mean = features[train_indices].mean(axis=(0, 1))
    std = features[train_indices].std(axis=(0, 1))
    std[std == 0] = 1.0
    if scaler_path:
        np.savez(scaler_path, mean=mean, std=std, train_indices=train_indices,
                 val_indices=val_indices, unc_dim=unc_dim, manifest_sha256=data['manifest_sha256'])
    features = ((features - mean) / std).astype(np.float32)

    geo_dim = features.shape[2] - unc_dim

    geo_seq = features[:, :, :geo_dim]     
    unc_static = features[:, 0, geo_dim:]           

    train_geo, val_geo = geo_seq[train_indices], geo_seq[val_indices]
    train_unc, val_unc = unc_static[train_indices], unc_static[val_indices]
    train_labels, val_labels = labels[train_indices], labels[val_indices]

    return train_geo, train_unc, train_labels, val_geo, val_unc, val_labels
