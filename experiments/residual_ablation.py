"""Compare the pretrained TCN with fixed additive residual corrections."""
import argparse
import json
import numpy as np
import torch
import xgboost as xgb
from train.data_utils import load_hybrid_data
from train.models import GeoOnlyModel
from train.evaluate import compute_global_metrics
from train.paths import Paths, read_config, run_id


def run(timestamp, paths=Paths()):
    torch.set_num_threads(4)
    cfg = paths.saved_config(timestamp)
    tg, tu, ty, vg, vu, vy = load_hybrid_data(cfg)
    paths.create_outputs()
    output = run_id(timestamp)
    mc = cfg['model']
    model = GeoOnlyModel(tg.shape[-1], mc['num_channels'], mc['kernel_size'], mc['dropout'],
                         cfg['regression_head']['dims'])
    model.load_state_dict(torch.load(paths.models / f'geo_only_{timestamp}.pth', weights_only=True))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    def predict(geo):
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(geo[i:i+256]).to(device)).cpu().numpy().ravel()
                                   for i in range(0, len(geo), 256)])
    tp, vp = predict(tg), predict(vg)
    ty, vy = (np.clip(np.log10(y), cfg['training']['log_target_min'],
                      cfg['training']['log_target_max']) for y in (ty, vy))
    results = {'geo_only': compute_global_metrics(vp, vy)}
    np.savez(paths.models / f'geo_predictions_{output}.npz', train_predictions=tp, predictions=vp, targets=vy)
    # The original branch sees static inputs only. The second control also
    # sees TCA geometry, to correct geometry-dependent residuals.
    for name, train, val in [('static', tu, vu),
                             ('tca', np.c_[tu, tg[:, -1]], np.c_[vu, vg[:, -1]])]:
        branch = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=.05,
            subsample=.8, colsample_bytree=.8, reg_alpha=.1, reg_lambda=1,
            random_state=42, n_jobs=4)
        branch.fit(train, ty - tp)
        pred = vp + branch.predict(val)
        results[name] = compute_global_metrics(pred, vy)
        branch.save_model(paths.models / f'residual_{name}_{output}.json')
        np.savez(paths.models / f'residual_{name}_{output}.npz', predictions=pred, targets=vy)
    with open(paths.logs / f'residual_ablation_{output}.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timestamp', required=True)
    parser.add_argument('--config', default='config.json')
    args = parser.parse_args()
    run(args.timestamp, Paths.from_config(read_config(args.config)))
