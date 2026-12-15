"""Frozen-TCN controls for reducing [-4,-3) bias and global dispersion."""
import argparse
import copy
from train.paths import Paths, read_config, run_id
import json
import random
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train.data_utils import engineer_features, validated_run_data
from train.evaluate import compute_global_metrics, evaluate_saved_run
from train.models import HybridPcModel, XGBoostUncertaintyBranch
from logger import logger, setup_file_handler


def metrics(pred, target):
    return compute_global_metrics(pred, target)


def rank(result, baseline):
    if baseline['band_bias'] is None or result['band_bias'] is None:
        raise ValueError('Focus tuning requires validation samples in [-4, -3)')
    if not all(baseline[key] for key in ('band_bias', 'sigma', 'log10_mae')):
        raise ValueError('Focus tuning requires nonzero reference metrics')
    ratios = (result['sigma'] / baseline['sigma'],
              abs(result['band_bias']) / abs(baseline['band_bias']),
              result['log10_mae'] / baseline['log10_mae'])
    feasible = ratios[0] < 1 and ratios[1] < 1 and ratios[2] <= 1
    # Bias/sigma are primary, MAE is a non-regression constraint.
    return (0 if feasible else 1, .5 * (ratios[0] + ratios[1]) if feasible else max(ratios))


def build(cfg, fusion):
    mc, ec = cfg['model'], cfg['xgb_leaf_embed']
    return HybridPcModel(36, cfg['xgboost']['n_estimators'], ec['max_leaves'],
        mc['num_channels'], mc['kernel_size'], mc['dropout'], ec['embed_dim'],
        ec['out_dim'], cfg['regression_head']['dims'], fusion=fusion)


def run(parent, variants, epochs=60, seed=42, *, paths=Paths(), tag=''):
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = paths.saved_config(parent)
    raw, labels, saved = validated_run_data(cfg, paths, parent)
    paths.create_outputs()
    state = torch.load(paths.models / f'best_model_{parent}.pth', map_location='cpu', weights_only=True)
    model = build(cfg, 'film').to(device)
    model.load_state_dict(state)
    model.eval()
    unc_dim = int(saved['unc_dim'])
    feat = ((engineer_features(raw, unc_dim) - saved['mean']) / saved['std']).astype(np.float32)
    unc = feat[:, 0, -unc_dim:]
    branch = XGBoostUncertaintyBranch(**cfg['xgboost'])
    branch.model.load_model(paths.models / f'xgb_{parent}.json')
    leaves, tree_pred = branch.transform(unc)
    with torch.no_grad():
        encoded = torch.cat([model.geo_encoder(torch.from_numpy(feat[i:i+256, :, :-unc_dim]).to(device)).cpu()
                             for i in range(0, len(feat), 256)])
    del feat
    labels = np.clip(np.log10(np.maximum(labels, 1e-10)), cfg['training']['log_target_min'],
                     cfg['training']['log_target_max']).astype(np.float32)
    def dataset(indices):
        return TensorDataset(encoded[indices], torch.from_numpy(leaves[indices]),
            torch.from_numpy(tree_pred[indices, None]), torch.from_numpy(labels[indices, None]))
    tr, va = saved['train_indices'], saved['val_indices']
    val_loader = DataLoader(dataset(va), batch_size=512)
    def predict(net):
        net.eval()
        with torch.no_grad():
            return np.concatenate([net.forward_encoded(g.to(device), l.to(device), p.to(device)).cpu().numpy().ravel()
                                   for g, l, p, _ in val_loader])
    baseline = metrics(predict(model), labels[va])
    logger.info(f'Reference: {baseline}')
    all_results = {'baseline': baseline}
    for variant in variants:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        fusion = 'gate' if variant == 'gate_band' else 'film'
        band_weight = 1.0 if variant == 'film_control' else 3.0
        net = build(cfg, fusion).to(device)
        source = state if fusion == 'film' else {k: v for k, v in state.items() if not k.startswith('film.')}
        loaded = net.load_state_dict(source, strict=False)
        assert not loaded.unexpected_keys
        assert all(k.startswith('gate.') for k in loaded.missing_keys)
        net.geo_encoder.requires_grad_(False)
        timestamp = run_id(f'{variant}_s{seed}' + (f'_{tag}' if tag else ''))
        setup_file_handler(timestamp, paths.logs)
        out_cfg = copy.deepcopy(cfg)
        out_cfg['model']['fusion'] = fusion
        out_cfg['fine_tuning'] = dict(parent=parent, variant=variant, frozen_tcn=True,
            band_weight=band_weight, band_low=-4, band_high=-3, lr=1e-4,
            batch_size=128, epochs=epochs, seed=seed, patience=12,
            selection='reduce absolute band bias and sigma, with MAE <= parent')
        (paths.models / f'config_{timestamp}.json').write_text(json.dumps(out_cfg, indent=2))
        for stem, suffix in [('scaler', 'npz'), ('xgb', 'json')]:
            shutil.copyfile(paths.models / f'{stem}_{parent}.{suffix}', paths.models / f'{stem}_{timestamp}.{suffix}')
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                     lr=1e-4, weight_decay=1e-3)
        train_loader = DataLoader(dataset(tr), batch_size=128, shuffle=True)
        current = metrics(predict(net), labels[va])
        best, best_rank, best_epoch = current, rank(current, baseline), 0
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history = [dict(epoch=0, **current)]
        stale = 0
        for epoch in range(1, epochs + 1):
            net.train()
            net.geo_encoder.eval()
            for g, leaf, tree, target in train_loader:
                g, leaf, tree, target = (v.to(device) for v in (g, leaf, tree, target))
                optimizer.zero_grad()
                pred = net.forward_encoded(g, leaf, tree)
                weight = 1 + (band_weight - 1) * ((target >= -4) & (target < -3)).float()
                loss = (weight * (pred - target).square()).sum() / weight.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            current = metrics(predict(net), labels[va])
            history.append(dict(epoch=epoch, **current))
            if rank(current, baseline) < best_rank:
                best, best_rank, best_epoch = current, rank(current, baseline), epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if epoch % 5 == 0:
                logger.info(f'{variant} epoch={epoch}: MAE={current["log10_mae"]:.5f}, '
                            f'sigma={current["sigma"]:.5f}, band_bias={current["band_bias"]:.5f}, best_epoch={best_epoch}')
            if stale >= 12:
                break
        assert all(torch.equal(best_state[k], state[k]) for k in state if k.startswith('geo_encoder.'))
        torch.save(best_state, paths.models / f'best_model_{timestamp}.pth')
        (paths.logs / f'history_{timestamp}.json').write_text(json.dumps(history, indent=2))
        logger.info(f'Selected {variant} epoch {best_epoch}: {best}')
        # End-to-end inference reloads actual TCN, not the cached embeddings.
        replay = evaluate_saved_run(timestamp, device, paths=paths, read_only=False)
        assert abs(replay['sigma'] - best['sigma']) < 1e-6
        assert abs(replay['log10_mae'] - best['log10_mae']) < 1e-6
        all_results[variant] = dict(timestamp=timestamp, epoch=best_epoch, feasible=best_rank[0] == 0, **best)
    path = paths.logs / f'fusion_ablation_{parent}_s{seed}_{run_id()}.json'
    path.write_text(json.dumps(all_results, indent=2))
    print(json.dumps(all_results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='20260906_182937_corrected')
    parser.add_argument('--variants', nargs='+', choices=['film_control', 'film_band', 'gate_band'],
                        default=['film_control', 'film_band', 'gate_band'])
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--config', default='config.json')
    args = parser.parse_args()
    paths = Paths.from_config(read_config(args.config))
    run(args.parent, args.variants, args.epochs, args.seed, paths=paths)
