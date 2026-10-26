from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.core import SCALE
from carbonglobe.fullcg_data import Moments, expanded_partition, normalized_block, site_blocks
from carbonglobe.fullcg_lgb import MappedSequence


class ExpandedDataTests(unittest.TestCase):
    def test_expansion_keeps_every_permitted_site_and_excludes_both_checks(self):
        split = expanded_partition(12, np.array([0, 3, 6]), np.array([2, 7]), np.array([4, 11]))
        np.testing.assert_array_equal(split['train'], [0, 1, 3, 5, 6, 8, 9, 10])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(12))
        with self.assertRaises(ValueError):
            expanded_partition(12, np.array([0, 3]), np.array([2]), np.array([2, 4]))
        with self.assertRaises(ValueError):
            expanded_partition(12, np.array([0, 0]), np.array([2]), np.array([4]))

    def test_streamed_training_moments_equal_population_statistics(self):
        values = np.random.default_rng(7).normal(100, 3, (97, 4, 7))
        moments = Moments(7)
        for start in range(0, len(values), 13):
            moments.add(values[start:start + 13])
        mean, std = moments.arrays()
        np.testing.assert_allclose(mean, values.mean((0, 1)), rtol=1e-7)
        np.testing.assert_allclose(std, values.std((0, 1)), rtol=1e-7)

    def test_each_epoch_covers_every_site_and_age_exactly_once(self):
        blocks = list(site_blocks(29, 8, 42, 3))
        again = list(site_blocks(29, 8, 42, 3))
        for a, b in zip(blocks, again):
            np.testing.assert_array_equal(a, b)
            self.assertLessEqual(len(a), 8)
        trajectories = np.concatenate([(b[:, None] * 15 + np.arange(15)).ravel() for b in blocks])
        np.testing.assert_array_equal(np.sort(trajectories), np.arange(29 * 15))
        self.assertFalse(np.array_equal(np.concatenate(blocks), np.concatenate(list(site_blocks(29, 8, 42, 4)))))

    def test_streamed_block_aligns_global_forcing_local_targets_and_scaling(self):
        x = np.zeros((7, 40, 12, 136), dtype='float32')
        for i in range(7):
            x[i] = i
        y = np.arange(3 * 15 * 41 * 7, dtype='float32').reshape(3, 15, 41, 7)
        data = {'x': x, 'y': y, 'ids': np.array([5, 1, 6])}
        stats = {'x_mean': np.ones(136), 'x_std': np.ones(136) * 2,
                 'y_mean': np.zeros(7), 'y_std': np.ones(7)}
        result = normalized_block(data, np.array([2, 0]), stats)
        np.testing.assert_allclose(result['climate'][:, 0, 0, 0], [2.5, 2.])
        expected = y[[2, 0]]
        np.testing.assert_allclose(result['initial'], expected[:, :, 0].reshape(-1, 7))
        np.testing.assert_allclose(result['base'], expected[:, :, 0, :2].reshape(-1, 2) / SCALE, rtol=1e-7)
        np.testing.assert_allclose(result['truth'], expected[:, :, 1:, :2].reshape(-1, 40, 2) / SCALE, rtol=1e-7)

    def test_lightgbm_range_reads_match_dense_training_without_full_materialization(self):
        import lightgbm as lgb
        rng = np.random.default_rng(18)
        x = rng.normal(size=(300, 8)).astype('float32')
        y = x[:, 0] * 2 - x[:, 2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npy'
            np.save(path, x)
            seq = MappedSequence(path, batch_size=37)
            self.assertIsInstance(seq.array, np.memmap)
            self.assertFalse(seq.array.flags.writeable)
            params = dict(objective='regression_l2', verbosity=-1, num_threads=1,
                          seed=9, deterministic=True, force_col_wise=True, min_data_in_leaf=5)
            streamed = lgb.train(params, lgb.Dataset(seq, label=y), num_boost_round=8)
            dense = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=8)
            np.testing.assert_allclose(streamed.predict(x), dense.predict(x), rtol=1e-10, atol=1e-10)
            self.assertLessEqual(seq.largest_range, 37)
            seq.close()


if __name__ == '__main__':
    unittest.main()
