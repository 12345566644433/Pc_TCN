"""Small fixed-hyperparameter control: no TCN, only corrected TCA features.

Run from the repository root: python -m experiments.tree_ablation
"""
import argparse
import json
from train.paths import Paths, read_config, run_id
from train.artifacts import load_dataset
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    cfg = read_config(parser.parse_args().config)
    paths = Paths.from_config(cfg)
    raw, labels = load_dataset(cfg)
    paths.create_outputs()
    name = run_id('ablation_tree')
    x = raw[:, -1, :].astype(np.float32)
    y = np.clip(np.log10(labels), cfg['training']['log_target_min'], cfg['training']['log_target_max'])
    train, val = train_test_split(np.arange(len(y)), test_size=cfg['data']['test_size'],
                                  random_state=cfg['data']['random_state'])
    model = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=.05,
        subsample=.8, colsample_bytree=.8, reg_alpha=.1, reg_lambda=1,
        random_state=42, n_jobs=4)
    model.fit(x[train], y[train])
    pred = model.predict(x[val])
    error = pred - y[val]
    metrics = dict(variant='XGBoost only, last timestep, fixed 500 trees',
                   mae=float(np.mean(np.abs(error))), sigma=float(np.std(error)), n=len(val))
    (paths.models / f'config_{name}.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    with open(paths.logs / f'{name}.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez(paths.models / f'{name}.npz', predictions=pred, targets=y[val], val_indices=val)
    model.save_model(paths.models / f'{name}.json')
