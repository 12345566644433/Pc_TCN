import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from baseline_models.baseline_lstm import LSTMRegressor
from baseline_models.baseline_runner import run_all_baselines
from experiments.tune_fusion import run as fine_tune
from logger import logger, setup_file_handler
from train.artifacts import load_dataset, publish_dataset, sha256
from train.data_utils import load_hybrid_data, validated_run_data
from train.evaluate import evaluate_saved_run, save_evaluation
from train.paths import Paths, read_config


class HistoricalReplayTests(unittest.TestCase):
    @unittest.skipUnless(Path('params/features_corrected.npy').is_file(), 'Local historical artifacts required')
    def test_recommended_checkpoint(self):
        run = '20260906_223019_film_control_s42'
        tracked = [Path(name) for name in (
            f'params/predictions_{run}.npz', f'logs/metrics_{run}.json',
            f'figures/prediction_scatter_{run}.png')]
        before = {path: sha256(path) for path in tracked}
        metrics = evaluate_saved_run(run, 'cpu')
        self.assertAlmostEqual(metrics['log10_mae'], 0.289843, delta=1e-5)
        self.assertAlmostEqual(metrics['sigma'], 0.433175, delta=1e-5)
        self.assertEqual(before, {path: sha256(path) for path in tracked})


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = read_config()
        self.cfg['paths'] = {key: str(self.root / key) for key in self.cfg['paths']}
        self.paths = Paths.from_config(self.cfg)
        self.cfg['data'].update(version='sample', seq_length=5)
        self.cfg['baseline'] = dict(num_epochs=1, n_estimators=3, device='cpu')
        self.x = np.random.default_rng(12).normal(size=(20, 5, 44))
        self.x[:, :, 16:] = self.x[:, :1, 16:]
        self.y = np.geomspace(1e-7, 1, len(self.x))
        self.units = read_config(sorted(Path('data').glob('*.json'))[0])[:len(self.x)]
        for unit, label in zip(self.units, self.y):
            unit['pc_gt'] = label
        self.bundle = self.publish('sample')

    def publish(self, version):
        return publish_dataset(self.cfg, version, self.x, self.y, self.units, source='fixture')

    def test_roundtrip_and_no_overwrite(self):
        x, y = load_dataset(self.cfg)
        np.testing.assert_array_equal(x, self.x)
        np.testing.assert_array_equal(y, self.y)
        with self.assertRaises(FileExistsError):
            self.publish('sample')
        with self.assertRaises(FileExistsError):
            self.publish('historical-corrected')
        with self.assertRaises(ValueError):
            self.publish('../escape')

    def test_reject_shuffled_labels(self):
        np.save(self.bundle / 'labels.npy', self.y[::-1])
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            load_hybrid_data(self.cfg)
        self.refresh_digest('labels.npy')
        with self.assertRaisesRegex(ValueError, 'Label order'):
            load_dataset(self.cfg)

    def test_wrong_version_or_dim(self):
        self.cfg['data']['unc_dim'] = 14
        with self.assertRaisesRegex(ValueError, 'static'):
            load_dataset(self.cfg)
        self.cfg['data']['unc_dim'] = 26
        self.cfg['data']['version'] = 'other'
        self.bundle.rename(self.paths.datasets / 'other')
        with self.assertRaisesRegex(ValueError, 'version'):
            load_dataset(self.cfg)

    def test_reject_wrong_length_even_with_updated_checksum(self):
        np.save(self.bundle / 'labels.npy', self.y[:-1])
        self.refresh_digest('labels.npy')
        with self.assertRaisesRegex(ValueError, 'counts'):
            load_dataset(self.cfg)

    def refresh_digest(self, name):
        path = self.bundle / 'manifest.json'
        meta = read_config(path)
        meta['sha256'][name] = sha256(self.bundle / name)
        path.write_text(json.dumps(meta))

    def test_reject_replaced_features_before_training_replay_and_tuning(self):
        self.paths.create_outputs()
        load_dataset(self.cfg)
        (self.paths.models / 'config_bad.json').write_text(json.dumps(self.cfg))
        np.save(self.bundle / 'features.npy', self.x[::-1])
        for run in (lambda: load_hybrid_data(self.cfg),
                    lambda: evaluate_saved_run('bad', 'cpu', paths=self.paths),
                    lambda: fine_tune('bad', ['film_control'], paths=self.paths)):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                run()

    def test_reject_reordered_identities(self):
        path = self.bundle / 'identities.json'
        path.write_text(json.dumps(read_config(path)[::-1]))
        self.refresh_digest(path.name)
        with self.assertRaisesRegex(ValueError, 'identity order'):
            load_dataset(self.cfg)

    def test_manifest_and_schema(self):
        load_dataset(self.cfg)
        path = self.bundle / 'manifest.json'
        meta = read_config(path)
        meta['columns'].reverse()
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'manifest'):
            load_dataset(self.cfg)
        del self.cfg['data']['manifest_sha256']
        with self.assertRaisesRegex(ValueError, 'schema'):
            load_dataset(self.cfg)

    def test_invalid_values_cannot_be_published(self):
        self.y[0] = 1.1
        with self.assertRaisesRegex(ValueError, 'labels'):
            self.publish('bad')
        self.y[0] = self.units[0]['pc_gt']
        self.x[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.publish('bad')
        self.assertFalse((self.paths.datasets / 'bad').exists())

    def test_interrupted_publication(self):
        before = {p: sha256(p) for p in self.bundle.iterdir()}
        with patch('train.artifacts._read_bundle', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.publish('interrupted')
        self.assertEqual(list(self.paths.datasets.iterdir()), [self.bundle])
        self.assertEqual(before, {p: sha256(p) for p in self.bundle.iterdir()})
        self.publish('interrupted')

    def test_scaler_order_check(self):
        self.paths.create_outputs()
        scaler = self.paths.models / 'scaler_sample.npz'
        load_hybrid_data(self.cfg, scaler)
        _, _, saved = validated_run_data(self.cfg, self.paths, 'sample')
        saved['val_indices'] = saved['val_indices'][::-1]
        np.savez(scaler, **saved)
        with self.assertRaisesRegex(ValueError, 'val_indices'):
            validated_run_data(self.cfg, self.paths, 'sample')

    def test_read_only_no_outputs(self):
        before = set(self.root.rglob('*'))
        save_evaluation(self.y, self.y, 'sample', self.paths, read_only=True)
        self.assertEqual(before, set(self.root.rglob('*')))

    def test_bidirectional_final_states(self):
        model = LSTMRegressor(3, hidden_dim=4).eval()
        x = torch.randn(2, 5, 3)
        out, _ = model.lstm(x)
        expected = model.head(torch.cat([out[:, -1, :4], out[:, 0, 4:]], dim=1))
        torch.testing.assert_close(model(x), expected)

    def test_three_baselines_and_log_isolation(self):
        torch.set_num_threads(2)
        config = self.root / 'config.json'
        config.write_text(json.dumps(self.cfg))
        try:
            setup_file_handler('first', self.paths.logs)
            results = run_all_baselines(config)
            self.assertEqual(set(results), {'XGBoost', 'MLP', 'LSTM'})
            for result in results.values():
                self.assertEqual(result['preds'].shape, (4,))
                self.assertTrue(np.isfinite(result['preds']).all())
                model = Path(result['model_path'])
                self.assertGreater(model.stat().st_size, 0)
                self.assertIn('manifest_sha256', read_config(model.with_suffix('.json'))['data'])
            self.assertEqual(len(list(self.paths.figures.glob('*.png'))), 3)
            self.assertEqual((self.paths.logs / 'Pc_TCN_first.log').stat().st_size, 0)
        finally:
            for handler in list(logger.handlers):
                if isinstance(handler, logging.FileHandler):
                    logger.removeHandler(handler)
                    handler.close()
