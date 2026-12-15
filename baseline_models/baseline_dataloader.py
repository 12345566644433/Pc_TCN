"""Shared, validated data loading for all three baselines."""
import numpy as np
from train.artifacts import load_dataset
from train.data_utils import engineer_features, normalize_features, split_indices


def load_baseline_data(cfg, use_last_timestep=True, return_train=False):
    features, labels = load_dataset(cfg)
    features = engineer_features(features)
    data = cfg['data']
    train_idx, val_idx = split_indices(len(features), data['test_size'], data['random_state'])

    # Normalize
    features = normalize_features(features, train_idx)

    # Clip labels to log10 space (same as TCN training)
    eps = 1e-10
    labels = np.clip(np.log10(np.maximum(labels, eps)), cfg['training']['log_target_min'], cfg['training']['log_target_max'])

    # Sequential form (for LSTM)
    X_seq_train = features[train_idx]
    X_seq_val = features[val_idx]

    # Flat form: use last timestep (closest to TCA)  (for XGBoost, MLP)
    if use_last_timestep:
        X_train = features[train_idx, -1, :]   # (N_train, n_features)
        X_val = features[val_idx, -1, :]       # (N_val, n_features)
    else:
        # Flatten the full sequence: (N, seq_len * n_features)
        X_train = features[train_idx].reshape(len(train_idx), -1)
        X_val = features[val_idx].reshape(len(val_idx), -1)

    y_train = labels[train_idx]
    y_val = labels[val_idx]

    if return_train:
        return (X_train, X_val, X_seq_train, X_seq_val, y_train, y_val)
    return (X_val, X_seq_val, y_val)
