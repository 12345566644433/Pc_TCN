import torch
import numpy as np
import matplotlib.pyplot as plt
from train.paths import Paths, read_config
import json
from logger import logger

def format_breakdown_value(value, suffix=''):
    if value is None:
        return '-'
    return f"{value:.1f}{suffix}" if suffix else f"{value:+.4f}" if value < 0 else f"{value:.4f}"


def load_best_model(model, device, timestamp='', paths=Paths()):
    model.load_state_dict(
        torch.load(paths.models / f'best_model_{timestamp}.pth', map_location=device, weights_only=True),
        strict=True)
    model.eval()
    model.to(device)
    return model


def run_inference(model, val_loader, device):
    all_preds, all_gts = [], []
    with torch.no_grad():
        for geo_seq, leaf_idx, xgb_pred, batch_labels, _ in val_loader:
            geo_seq  = geo_seq.to(device)
            leaf_idx = leaf_idx.to(device)
            xgb_pred = xgb_pred.to(device)
            pred = model(geo_seq, leaf_idx, xgb_pred)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_gts.extend(batch_labels.numpy().flatten())
    return np.array(all_preds), np.array(all_gts)


def compute_global_metrics(log_preds, log_gts):
    signed = log_preds - log_gts
    errors = np.abs(signed)
    sigma  = float(np.std(signed))
    result = {
        'mean_bias': float(np.mean(signed)),
        'sigma': sigma,
        'within_1sigma': float(np.mean(errors < sigma) * 100.0),
        'within_2sigma': float(np.mean(errors < 2 * sigma) * 100.0),
        'log10_mae': float(np.mean(errors)),
        'log10_median': float(np.median(errors)),
    }
    band = (log_gts >= -4) & (log_gts < -3)
    result.update(band_count=int(band.sum()),
        band_bias=float(signed[band].mean()) if band.any() else None,
        band_mae=float(errors[band].mean()) if band.any() else None,
        band_sigma=float(signed[band].std()) if band.any() else None)
    return result


def compute_breakdown(log_preds, log_gts, global_sigma):
    signed  = log_preds - log_gts
    errors  = np.abs(signed)
    decades = [(-8, -6), (-6, -5), (-5, -4), (-4, -3), (-3, -2), (-2, 0)]
    rows = []
    for low, high in decades:
        mask  = (log_gts >= low) & (log_gts < high)
        count = int(np.sum(mask))
        if count > 0:
            d_sigma = float(np.std(signed[mask]))
            row = {
                'pc_interval': f"[1e{low:+.0f}, 1e{high:+.0f})",
                'count': count,
                'bias': float(np.mean(signed[mask])),
                'sigma':d_sigma,
                'within_1sigma': float(np.mean(errors[mask] < global_sigma) * 100.0),
                'within_2sigma': float(np.mean(errors[mask] < 2 * global_sigma) * 100.0),
            }
        else:
            row = {
                'pc_interval': f"[1e{low:+.0f}, 1e{high:+.0f})",
                'count': 0,
                'bias': None,
                'sigma': None,
                'within_1sigma': None,
                'within_2sigma': None,
            }
        rows.append(row)
    return rows


def print_global_summary(metrics, n_samples):
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation on ALL {n_samples} validation samples")
    logger.info(f"{'='*60}")
    logger.info(f" Mean bias (μ): {metrics['mean_bias']:+.4f} orders of magnitude")
    logger.info(f" 1σ: {metrics['sigma']:.4f} orders of magnitude")
    logger.info(f" 2σ: {2*metrics['sigma']:.4f} orders of magnitude")
    logger.info(f" Within 1σ: {metrics['within_1sigma']:.1f}%  (ideal 68.3%)")
    logger.info(f" Within 2σ: {metrics['within_2sigma']:.1f}%  (ideal 95.4%)")
    logger.info(f" Log10-MAE: {metrics['log10_mae']:.4f} orders of magnitude")
    logger.info(f" Log10-Median: {metrics['log10_median']:.4f} orders of magnitude")


def print_breakdown(breakdown_rows):
    logger.info(f"\n{'─'*75}")
    logger.info(f"{'Pc Range':<18} {'Count':>6} {'Bias(μ)':>9} {'1σ':>8} {'In 1σ':>8} {'In 2σ':>8}")
    logger.info(f"{'─'*75}")
    for row in breakdown_rows:
        logger.info(
            f"{row['pc_interval']:<18} {row['count']:>6d} "
            f"{format_breakdown_value(row['bias']):>9} "
            f"{format_breakdown_value(row['sigma']):>8} "
            f"{format_breakdown_value(row['within_1sigma'], '%'):>8} "
            f"{format_breakdown_value(row['within_2sigma'], '%'):>8}"
        )



def plot_eval_results(log_preds, log_gts, metrics, breakdown_rows, timestamp='', paths=Paths()):
    log10_errors = np.abs(log_preds - log_gts)
    log10_signed = log_preds - log_gts
    sigma = metrics['sigma']
    mean_bias = metrics['mean_bias']
    scatter_fontsize = 14
    title_fontsize = 16
    legend_fontsize = 11
    tick_fontsize = 12

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 2.2])
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Scatter: pred vs gt
    lims = [-8, 0]
    scatter = ax.scatter(log_gts, log_preds, c=log10_errors, cmap='RdYlGn_r',
                         alpha=0.6, s=12, vmin=0, vmax=3)
    ax.plot(lims, lims, 'r--', linewidth=1,   label='Perfect')
    ax.plot(lims, [l + sigma for l in lims], 'b:', linewidth=0.8, alpha=0.5,
            label=f'±1σ ({sigma:.2f})')
    ax.plot(lims, [l - sigma for l in lims], 'b:', linewidth=0.8, alpha=0.5)
    ax.plot(lims, [l + 2*sigma for l in lims], 'g:', linewidth=0.8, alpha=0.3,
            label=f'±2σ ({2*sigma:.2f})')
    ax.plot(lims, [l - 2*sigma for l in lims], 'g:', linewidth=0.8, alpha=0.3)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Ground Truth log10(Pc)', fontsize=scatter_fontsize)
    ax.set_ylabel('Predicted log10(Pc)', fontsize=scatter_fontsize)
    ax.set_title(f'Prediction vs GT (1σ={sigma:.3f} orders)', fontsize=title_fontsize)
    ax.tick_params(axis='both', labelsize=tick_fontsize)
    ax.legend(fontsize=legend_fontsize)
    ax.grid(True, alpha=0.3)
    colorbar = plt.colorbar(scatter, ax=ax)
    colorbar.set_label('log10 error', fontsize=scatter_fontsize)
    colorbar.ax.tick_params(labelsize=tick_fontsize)

    # Histogram: signed error distribution
    ax2.hist(log10_signed, bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=sigma, color='b', linestyle='--', alpha=0.7, label=f'±1σ ({sigma:.3f})')
    ax2.axvline(x=-sigma, color='b', linestyle='--', alpha=0.7)
    ax2.axvline(x=2*sigma, color='g', linestyle='--', alpha=0.5, label=f'±2σ ({2*sigma:.3f})')
    ax2.axvline(x=-2*sigma, color='g', linestyle='--', alpha=0.5)
    ax2.axvline(x=mean_bias, color='orange', linestyle='-',  linewidth=2,
                label=f'Bias={mean_bias:+.3f}')
    ax2.set_xlabel('Signed Log10 Error (orders of magnitude)', fontsize=scatter_fontsize)
    ax2.set_ylabel('Count', fontsize=scatter_fontsize)
    ax2.set_title('Error Distribution (Signed)', fontsize=title_fontsize)
    ax2.tick_params(axis='both', labelsize=tick_fontsize)
    ax2.legend(fontsize=legend_fontsize)
    ax2.grid(True, alpha=0.3)

    # Table: per-decade breakdown
    table_ax = fig.add_subplot(gs[1, :])
    table_ax.axis('off')
    table_ax.set_title('Evaluation Set Group Performance Breakdown', fontsize=title_fontsize, pad=12)
    table_data = [
        [
            row['pc_interval'],
            str(row['count']),
            format_breakdown_value(row['bias']),
            format_breakdown_value(row['sigma']),
            format_breakdown_value(row['within_1sigma'], '%'),
            format_breakdown_value(row['within_2sigma'], '%'),
        ]
        for row in breakdown_rows
    ]
    table = table_ax.table(
        cellText=table_data,
        colLabels=['Pc interval', 'Count', 'Bias', '1σ', 'Within 1σ', 'Within 2σ'],
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#d9e6f2')
        elif r % 2 == 1:
            cell.set_facecolor('#f7f7f7')

    plt.tight_layout()
    plt.savefig(paths.figures / f'prediction_scatter_{timestamp}.png', dpi=200)
    plt.close()
    logger.info('Evaluation plots saved to %s', paths.figures)


def evaluate_best_model(model, val_loader, val_labels, device='cuda',
                        timestamp='', paths=Paths(), read_only=False):
    model = load_best_model(model, device, timestamp=timestamp, paths=paths)
    log_preds, log_gts = run_inference(model, val_loader, device)
    return save_evaluation(log_preds, log_gts, timestamp, paths, read_only)


def save_evaluation(log_preds, log_gts, timestamp, paths=Paths(), read_only=False):
    metrics = compute_global_metrics(log_preds, log_gts)
    metrics['beats_baseline'] = metrics['log10_mae'] < 0.2947 and metrics['sigma'] < 0.4409
    config_path = paths.models / f'config_{timestamp}.json'
    if config_path.exists():
        parent = read_config(config_path).get('fine_tuning', {}).get('parent')
        if parent:
            with np.load(paths.models / f'predictions_{parent}.npz') as reference:
                if not np.array_equal(log_gts, reference['targets']):
                    raise ValueError('Fine-tuning evaluation targets differ from parent')
                ref = compute_global_metrics(reference['predictions'], reference['targets'])
            metrics['focus_reference'] = parent
            metrics['beats_focus_reference'] = (
                metrics['band_bias'] is not None and ref['band_bias'] is not None and
                abs(metrics['band_bias']) < abs(ref['band_bias']) and
                metrics['sigma'] < ref['sigma'] and metrics['log10_mae'] <= ref['log10_mae'])
    if read_only:
        return metrics
    paths.create_outputs()
    with open(paths.logs / f'metrics_{timestamp}.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez(paths.models / f'predictions_{timestamp}.npz', predictions=log_preds, targets=log_gts)
    breakdown_rows = compute_breakdown(log_preds, log_gts, metrics['sigma'])

    print_global_summary(metrics, len(log_gts))
    print_breakdown(breakdown_rows)

    plot_eval_results(log_preds, log_gts, metrics, breakdown_rows, timestamp=timestamp, paths=paths)
    return metrics


def evaluate_saved_run(timestamp, device=None, *, paths=Paths(), read_only=True):
    """Reload the saved scaler, split, tree model and neural model; no fitting."""
    from torch.utils.data import DataLoader
    from train.data_utils import engineer_features, validated_run_data
    from train.dataset import HybridDataset
    from train.models import HybridPcModel, XGBoostUncertaintyBranch

    torch.set_num_threads(4)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = paths.saved_config(timestamp)
    raw, labels, saved = validated_run_data(cfg, paths, timestamp)
    indices = saved['val_indices']
    unc_dim = int(saved['unc_dim'])
    features = ((engineer_features(raw[indices], unc_dim) - saved['mean']) / saved['std']).astype(np.float32)
    labels = labels[indices]
    labels = np.clip(np.log10(np.maximum(labels, 1e-10)),
                     cfg['training']['log_target_min'], cfg['training']['log_target_max'])
    geo, unc = features[:, :, :-unc_dim], features[:, 0, -unc_dim:]
    if cfg['model'].get('head_type') == 'hist':
        import joblib
        from threadpoolctl import threadpool_limits
        from train.models import GeoTCNEncoder
        mc = cfg['model']
        encoder = GeoTCNEncoder(geo.shape[-1], mc['num_channels'], mc['kernel_size'], mc['dropout'])
        encoder.load_state_dict(torch.load(paths.models / f'encoder_{timestamp}.pth', map_location='cpu', weights_only=True))
        encoder.to(device).eval()
        with torch.no_grad():
            encoded = np.concatenate([encoder(torch.from_numpy(geo[i:i+256]).to(device)).cpu().numpy()
                                      for i in range(0, len(geo), 256)])
        head = joblib.load(paths.models / f'hist_head_{timestamp}.joblib')
        with threadpool_limits(limits=4):
            predictions = head.predict(np.c_[encoded, unc])
        return save_evaluation(predictions, labels.astype(np.float32), timestamp, paths, read_only)
    branch = XGBoostUncertaintyBranch(**cfg['xgboost'])
    branch.model.load_model(paths.models / f'xgb_{timestamp}.json')
    leaves, pred = branch.transform(unc)
    dataset = HybridDataset(geo, leaves, pred, labels, seq_length=cfg['data']['seq_length'])
    loader = DataLoader(dataset, batch_size=cfg['training']['batch_size'])
    mc, ec = cfg['model'], cfg['xgb_leaf_embed']
    model = HybridPcModel(geo_dim=geo.shape[2], n_trees=leaves.shape[1],
        max_leaves=ec['max_leaves'], tcn_channels=mc['num_channels'],
        tcn_kernel=mc['kernel_size'], tcn_dropout=mc['dropout'],
        leaf_embed_dim=ec['embed_dim'], unc_out_dim=ec['out_dim'],
        head_dims=cfg['regression_head']['dims'], fusion=mc.get('fusion', 'film'))
    return evaluate_best_model(model, loader, labels, device, timestamp, paths, read_only)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate a saved run without retraining')
    parser.add_argument('--timestamp', required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--config', default='config.json', help='Output directories for locating a run')
    parser.add_argument('--read-only', action='store_true',
                        help='Print metrics only, without a log summary. Replay never overwrites artifacts.')
    args = parser.parse_args()
    result = evaluate_saved_run(args.timestamp, args.device, paths=Paths.from_config(read_config(args.config)))
    if not args.read_only:
        logger.info('Read-only replay %s, MAE %.6f, sigma %.6f',
                    args.timestamp, result['log10_mae'], result['sigma'])
    print(json.dumps(result, indent=2))
