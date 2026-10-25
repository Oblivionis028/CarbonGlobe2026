from pathlib import Path
import csv
import sys
import tempfile
import unittest
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carbonglobe.core import AGES, SCALE, check_splits, metric
from carbonglobe.data import build_split, climate_summary, combine_features, zip_memmap
from carbonglobe.submission import validate_file
from carbonglobe.models import transform

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"


@contextmanager
def test_directory():
    TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as temporary:
        # Validate the concrete path before TemporaryDirectory recursively cleans it.
        path = Path(temporary).resolve()
        if not path.is_relative_to(TEST_TEMP_ROOT.resolve()):
            raise ValueError("Temporary directory escaped test workspace")
        yield path


class WorkflowTests(unittest.TestCase):
    def test_input_clipping_does_not_mutate_source(self):
        original = np.array([[0, 100, -100]], dtype=np.float32)
        limited = transform(original, np.zeros(3), np.ones(3), clip=8)
        np.testing.assert_array_equal(limited, [[0, 8, -8]])
        np.testing.assert_array_equal(original, [[0, 100, -100]])
        np.testing.assert_array_equal(transform(original, np.zeros(3), np.ones(3)), original)

    def test_competition_metric_not_rmse(self):
        truth = np.array([[10.90645, 3.39567], [0, 0]]) / SCALE
        self.assertEqual(metric(truth, truth)["score"], 0)
        pred = truth + np.array([2, 0])
        self.assertEqual(metric(pred, truth)["score"], 2)

    def test_split_rejects_shared_sites_duplicates_and_bad_bounds(self):
        check_splits(np.array([1, 3]), np.array([0, 2]), 4)
        for train, val in [([1, 1], [2]), ([1], [1]), ([4], [0]), ([-1], [0])]:
            with self.assertRaises(ValueError):
                check_splits(np.array(train), np.array(val), 4)

    def test_seasonality_and_trend_features(self):
        year = np.arange(40, dtype=np.float32)[None, :, None, None]
        month = np.arange(12, dtype=np.float32)[None, None, :, None]
        data = np.broadcast_to(year + month, (2, 40, 12, 136)).copy()
        summary = climate_summary(data)
        np.testing.assert_allclose(summary[:, :136], 25)
        np.testing.assert_allclose(summary[:, 136:272], 35)
        np.testing.assert_allclose(summary[:, 272:], np.std(np.arange(12)), rtol=1e-6)

    def test_site_age_and_year_alignment(self):
        with test_directory() as temporary:
            root = Path(temporary)
            (root / "data_global").mkdir()
            x = np.zeros((4, 40, 12, 136), dtype=np.float32)
            for site in range(4):
                x[site] = site
            np.save(root / "data_global/glob_X_fea.npy", x)
            for j, age in enumerate(AGES):
                y = np.zeros((4, 41, 12, 7), dtype=np.float32)
                for site in range(4):
                    for year in range(41):
                        y[site, year, :, :] = 1000 * site + 10 * j + year
                np.save(root / f"data_global/glob_Y{age:03d}.npy", y)
            data = build_split(root, np.array([3, 1]), 1)
            np.testing.assert_array_equal(data["site"], np.repeat([3, 1], 15))
            np.testing.assert_array_equal(data["age"], np.tile(AGES, 2))
            self.assertEqual(float(data["features"][0, 408]), 3000)
            self.assertEqual(float(data["features"][15, 408]), 1000)
            np.testing.assert_allclose(data["target"][14] * SCALE, [3180, 3180], rtol=1e-6)
            np.testing.assert_allclose(data["base"][14] * SCALE, [3140, 3140], rtol=1e-6)

    def test_readonly_npz_mapping(self):
        with test_directory() as temporary:
            path = Path(temporary) / "test.npz"
            data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            np.savez(path, data=data)
            mapped = zip_memmap(path, "data.npy")
            np.testing.assert_array_equal(mapped, data)
            self.assertFalse(mapped.flags.writeable)
            del mapped
            compressed = Path(temporary) / "compressed.npz"
            np.savez_compressed(compressed, data=data)
            with self.assertRaises(ValueError):
                zip_memmap(compressed, "data.npy")

    def test_submission_rejects_bad_order_nan_and_missing_rows(self):
        with test_directory() as temporary:
            root = Path(temporary)
            sample = root / "sample.csv"
            sample.write_text("id,height,agb\nssp126_0_1,0,0\nssp585_0_1,0,0\n", encoding="utf-8")
            output = root / "out.csv"
            output.write_text("id,height,agb\nssp126_0_1,0.1,1\nssp585_0_1,-0.1,2\n", encoding="utf-8")
            self.assertTrue(validate_file(output, sample, 2)["schema_valid"])
            for text in ["id,height,agb\nssp585_0_1,0,0\nssp126_0_1,0,0\n",
                         "id,height,agb\nssp126_0_1,nan,0\nssp585_0_1,0,0\n",
                         "id,height,agb\nssp126_0_1,0,0\n"]:
                output.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_file(output, sample, 2)


if __name__ == "__main__":
    unittest.main()
