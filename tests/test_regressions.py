import json
from datetime import datetime
from pathlib import Path
import unittest

import numpy as np
from sgp4.api import jday
import torch
from torch.utils.data import DataLoader, TensorDataset

from feature_generator import Feature_Generator
from train.data_utils import engineer_features
from train.trainer import _train_one_epoch, selection_score
from train.models import HybridPcModel, ResidualGate
from experiments.tune_fusion import metrics, rank


class RegressionTests(unittest.TestCase):
    def test_frozen_encoder_cache_matches_full_inference(self):
        torch.set_num_threads(2)
        for fusion in ('film', 'gate'):
            model = HybridPcModel(36, 2, 8, tcn_channels=(8, 16),
                leaf_embed_dim=2, unc_out_dim=8, head_dims=(8,), fusion=fusion).eval()
            geo, leaf, pred = torch.randn(3, 85, 36), torch.zeros(3, 2, dtype=torch.long), torch.randn(3, 1)
            with torch.no_grad():
                cached = model.forward_encoded(model.geo_encoder(geo), leaf, pred)
                torch.testing.assert_close(model(geo, leaf, pred), cached)

    def test_gate_is_identity_at_initialization_and_bounded(self):
        gate = ResidualGate(5, 8)
        features, cond = torch.randn(4, 8), torch.randn(4, 5)
        torch.testing.assert_close(gate(features, cond), features)
        torch.nn.init.normal_(gate.value.weight, std=10)
        self.assertLessEqual(float((gate(features, cond) - features).abs().max().detach()), 1)

    def test_band_objective_and_mae_guard(self):
        result = metrics(np.array([-3.8, -3.2, -2.]), np.array([-4., -3.5, -3.]))
        self.assertEqual(result['band_count'], 2)  # -3 is excluded, -4 included
        baseline = dict(sigma=.44, band_bias=-.53, log10_mae=.29)
        self.assertEqual(rank(dict(sigma=.43, band_bias=-.3, log10_mae=.28), baseline)[0], 0)
        self.assertEqual(rank(dict(sigma=.43, band_bias=-.3, log10_mae=.30), baseline)[0], 1)
        self.assertEqual(rank(dict(sigma=.43, band_bias=.6, log10_mae=.28), baseline)[0], 1)

    def test_epoch_and_fractional_tca(self):
        row = json.loads(next(Path('data').glob('*.json')).read_text())[0]
        tca = datetime.strptime(row['TCA'], '%Y-%m-%d %H:%M:%S.%f')
        gen = Feature_Generator(*row['sat_1'], *row['sat_2'], tca)
        self.assertLess(abs((tca - gen.sat1_epoch).days), 365)
        positions, velocities, times = gen.generate_tca_centered_data()
        self.assertEqual(len(times), 85)
        self.assertEqual(times[-1], tca)
        jd, fr = jday(tca.year, tca.month, tca.day, tca.hour, tca.minute,
                      tca.second + tca.microsecond / 1e6)
        _, expected, _ = gen.sat1.sgp4(jd, fr)
        np.testing.assert_allclose(positions[-1][0], expected, rtol=0, atol=1e-9)

    def test_static_features_stay_together(self):
        raw = np.arange(2 * 85 * 44).reshape(2, 85, 44).astype(float)
        result = engineer_features(raw)
        self.assertEqual(result.shape, (2, 85, 62))
        np.testing.assert_array_equal(result[:, :, -26:], raw[:, :, 18:])
        np.testing.assert_array_equal(result[:, 1:, 18:36], np.diff(raw[:, :, :18], axis=1))

    def test_both_metrics_required(self):
        self.assertLess(selection_score(.29, .43), 1)
        self.assertGreater(selection_score(.28, .45), 1)
        self.assertGreater(selection_score(.30, .40), 1)

    def test_weights_are_per_sample(self):
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(1))

            def forward(self, geo, leaves, pred):
                return geo + self.bias

        model = Dummy()
        loader = DataLoader(TensorDataset(torch.tensor([[1.], [3.]]),
            torch.zeros(2, 1), torch.zeros(2, 1), torch.zeros(2, 1),
            torch.tensor([1., 2.])), batch_size=2)
        loss = _train_one_epoch(model, loader, torch.nn.MSELoss(reduction='none'),
                               torch.optim.SGD(model.parameters(), lr=0), 'cpu')
        self.assertAlmostEqual(loss, 9.5)


if __name__ == '__main__':
    unittest.main()
