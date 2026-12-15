"""Replace fusion/tree embedding with a histogram-boosted head on frozen TCN features."""
import argparse
from train.paths import Paths, read_config, run_id
import json
import shutil

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch

from experiments.tune_fusion import build, metrics
from train.data_utils import engineer_features, validated_run_data
from train.evaluate import compute_breakdown, plot_eval_results, print_global_summary, print_breakdown
from logger import setup_file_handler


def run(parent, weights, seed=42, *, paths=Paths()):
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = paths.saved_config(parent)
    raw, labels, saved = validated_run_data(cfg, paths, parent)
    paths.create_outputs()
    state = torch.load(paths.models / f'best_model_{parent}.pth', weights_only=True, map_location='cpu')
    model = build(cfg, 'film').to(device)
    model.load_state_dict(state)
    model.eval()
    features = ((engineer_features(raw, int(saved['unc_dim'])) - saved['mean']) / saved['std']).astype(np.float32)
    with torch.no_grad():
        encoded = np.concatenate([model.geo_encoder(torch.from_numpy(features[i:i+256, :, :-26]).to(device)).cpu().numpy()
                                  for i in range(0, len(features), 256)])
    inputs = np.c_[encoded, features[:, 0, -26:]]
    del features
    labels = np.clip(np.log10(np.maximum(labels, 1e-10)),
                     cfg['training']['log_target_min'], cfg['training']['log_target_max']).astype(np.float32)
    tr, va = saved['train_indices'], saved['val_indices']
    results = {}
    for weight in weights:
        timestamp = run_id(f'hist_w{weight:g}_s{seed}')
        setup_file_handler(timestamp, paths.logs)
        head_cfg = dict(max_iter=300, max_leaf_nodes=15, min_samples_leaf=30,
            learning_rate=.05, l2_regularization=5., early_stopping=False, random_state=seed)
        head = HistGradientBoostingRegressor(**head_cfg)
        sample_weight = 1 + (weight - 1) * ((labels[tr] >= -4) & (labels[tr] < -3)).astype(float)
        with threadpool_limits(limits=4):
            head.fit(inputs[tr], labels[tr], sample_weight=sample_weight)
            pred = head.predict(inputs[va])
        result = metrics(pred, labels[va])
        print(timestamp, json.dumps(result), flush=True)
        out_cfg = json.loads(json.dumps(cfg))
        out_cfg['model']['head_type'] = 'hist'
        out_cfg['hist_head'] = head_cfg
        out_cfg['fine_tuning'] = dict(parent=parent, frozen_tcn=True, band_weight=weight,
                                      seed=seed, inputs='TCN embedding + 26 static features')
        (paths.models / f'config_{timestamp}.json').write_text(json.dumps(out_cfg, indent=2))
        torch.save(model.geo_encoder.state_dict(), paths.models / f'encoder_{timestamp}.pth')
        joblib.dump(head, paths.models / f'hist_head_{timestamp}.joblib')
        shutil.copyfile(paths.models / f'scaler_{parent}.npz', paths.models / f'scaler_{timestamp}.npz')
        np.savez(paths.models / f'predictions_{timestamp}.npz', predictions=pred, targets=labels[va], val_indices=va)
        (paths.logs / f'metrics_{timestamp}.json').write_text(json.dumps(result, indent=2))
        breakdown = compute_breakdown(pred, labels[va], result['sigma'])
        print_global_summary(result, len(va))
        print_breakdown(breakdown)
        plot_eval_results(pred, labels[va], result, breakdown, timestamp, paths)
        results[f'weight_{weight:g}'] = dict(timestamp=timestamp, **result)
    (paths.logs / f'hist_ablation_{parent}_s{seed}_{run_id()}.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='20260906_182937_corrected')
    parser.add_argument('--weights', nargs='+', type=float, default=[1, 3])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--config', default='config.json')
    args = parser.parse_args()
    paths = Paths.from_config(read_config(args.config))
    run(args.parent, args.weights, args.seed, paths=paths)
