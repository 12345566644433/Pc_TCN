"""Run all baselines via python -m baseline_models.baseline_runner."""
import argparse
from logger import logger, setup_file_handler
from train.paths import Paths, read_config, run_id
from baseline_models.baseline_xgboost import train_xgboost
from baseline_models.baseline_mlp import train_mlp
from baseline_models.baseline_lstm import train_lstm
from baseline_models.baseline_evaluate import plot_eval_results, compute_global_metrics


def run_all_baselines(cfg_path='config.json'):
    paths = Paths.from_config(read_config(cfg_path))
    paths.create_outputs()
    timestamp = run_id()
    setup_file_handler(f'baselines_{timestamp}', paths.logs)
    results = {}
    for name, train in [('XGBoost', train_xgboost), ('MLP', train_mlp), ('LSTM', train_lstm)]:
        result = train(cfg_path, timestamp=timestamp)
        metrics = compute_global_metrics(result['preds'], result['gts'])
        plot_eval_results(result['preds'], result['gts'], metrics, name, timestamp, paths)
        results[name] = result

    logger.info("\n")
    logger.info("=" * 70)
    logger.info("BASELINE COMPARISON")
    logger.info("=" * 70)
    header = f"{'Model':<12} {'Log10-MAE ↓':>12} {'1σ ↓':>12} {'Mean Bias':>12} {'In 1σ %':>10} {'In 2σ %':>10}"
    logger.info(header)
    logger.info("-" * 70)
    for name in ['XGBoost', 'MLP', 'LSTM']:
        m = results[name]
        logger.info(
            f"{name:<12} {m['log10_mae']:>12.4f} {m['sigma']:>12.4f} "
            f"{m['mean_bias']:>+12.4f} {m['within_1sigma']:>9.1f}% "
            f"{m['within_2sigma']:>9.1f}%"
        )
    logger.info("=" * 70)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.json')
    run_all_baselines(parser.parse_args().config)
