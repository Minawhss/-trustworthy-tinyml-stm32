import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.paderborn import CURRENT_CHANNELS, audit, index_recordings, read_signals
from src.prepare import prepare_fold, window_signal
from src.protocol import CLASSES, LABELS, MANIFEST, generate_manifest, read_manifest, validate_manifest
from src.reporting import bearing_macro_f1, expected_calibration_error, save_fold, score_fold, summarize

DEV = "N15_M07_F10"
HELDOUT = "N09_M07_F10"
CONFIG = {
    "development_conditions": [DEV], "heldout_condition": HELDOUT,
    "window_samples": 4, "stride_samples": 4, "sample_rate_hz": 3,
    "repetitions_per_condition": 1, "channel": "vibration_1",
}


class ManifestTests(unittest.TestCase):
    def test_bearing_disjointness_and_exactly_once_test(self):
        manifest = read_manifest()
        tested = [bearing for fold in manifest.values() for bearing in fold["test"]]
        self.assertEqual(sorted(tested), sorted(LABELS))
        self.assertEqual(sorted(len(fold["train"]) for fold in manifest.values()), [10, 10, 11, 11, 11])
        manifest["fold_1"]["train"].append(manifest["fold_1"]["test"][0])
        with self.assertRaisesRegex(ValueError, "exactly one role"):
            validate_manifest(manifest)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable")
    def test_matches_seeded_sklearn_generator(self):
        self.assertEqual(read_manifest(), generate_manifest())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "raw"
        self.root.mkdir()
        self.values = {}
        for number, bearing in enumerate(LABELS):
            for condition, shift in ((DEV, 0), (HELDOUT, 1000)):
                path = self.root / f"{condition}_{bearing}_1.mat"
                path.touch()
                # The trailing sample could distort statistics if the incomplete window leaked in.
                self.values[path] = np.array([*np.arange(8) + number * 10 + shift,
                                              7000, 8000, 9000, 10000], dtype=np.float32)

    def mocked_signals(self, path, names, sample_rate):
        return {name: self.values[path] for name in names}

    def test_inventory_rejects_duplicates_and_missing(self):
        first = self.root / f"{DEV}_K001_1.mat"
        extra_dir = self.root / "extra"
        extra_dir.mkdir()
        duplicate = extra_dir / first.name
        duplicate.touch()
        with self.assertRaisesRegex(ValueError, "Duplicate recording identity"):
            index_recordings(self.root, ["K001"], [DEV], 1)
        duplicate.unlink()
        first.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            index_recordings(self.root, ["K001"], [DEV], 1)

    def test_audit_rejects_identical_vibration_across_bearings(self):
        self.values[self.root / f"{DEV}_K001_1.mat"] = self.values[self.root / f"{DEV}_K002_1.mat"]
        with patch("src.paderborn.read_signals", side_effect=self.mocked_signals):
            with self.assertRaisesRegex(ValueError, "Identical vibration across bearings"):
                audit(self.root, CONFIG, check_current=True)

    def test_fold_uses_train_only_and_preserves_test_metadata(self):
        manifest = read_manifest()["fold_1"]
        output = self.root.parent / "fold_1"
        with patch("src.prepare.read_signals", side_effect=self.mocked_signals) as loader:
            split_info = prepare_fold(self.root, output, "fold_1", MANIFEST, CONFIG)
        report = json.loads((output / "preprocessing.json").read_text())
        train = np.concatenate([self.values[self.root / f"{DEV}_{b}_1.mat"] for b in manifest["train"]])
        self.assertAlmostEqual(report["normalization"]["mean"], float(train.astype("f8").mean()))
        self.assertAlmostEqual(report["normalization"]["std"], float(train.astype("f8").std()))
        self.assertEqual(split_info["train"]["shape"], [len(manifest["train"]) * 3, 4, 1])
        self.assertEqual(split_info["calib"]["shape"], [9, 4, 1])
        self.assertEqual(split_info["test"]["shape"], [len(manifest["test"]) * 6, 4, 1])
        for call in loader.call_args_list:
            path = call.args[0]
            if path.name.startswith(HELDOUT):
                self.assertIn(path.stem.split("_")[3], manifest["test"])
        test = np.load(output / "X_test.npy", mmap_mode="r")
        with np.load(output / "test_metadata.npz") as metadata:
            self.assertEqual(set(metadata["bearing_id"]), set(manifest["test"]))
            self.assertEqual(set(metadata["condition"]), {DEV, HELDOUT})
        record = report["splits"]["test"]["recordings"][0]
        raw = self.values[self.root / record["source"]][:4].astype("f8")
        stat = report["normalization"]
        np.testing.assert_array_equal(test[0, :, 0], ((raw - stat["mean"]) / stat["std"]).astype("f4"))
        self.assertIn("BEARING_TRAIN_STD", (output / "bearing_preprocess.h").read_text())

    def test_segmentation_drops_incomplete_tails(self):
        np.testing.assert_array_equal(window_signal(np.arange(10), 4, 4), np.arange(8).reshape(2, 4))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy unavailable")
    def test_decodes_named_matlab_channels_and_rejects_corruption(self):
        from scipy.io import savemat

        path = self.root / f"{DEV}_K001_1.mat"
        fixture = np.empty((1, 3), dtype=[("Name", "O"), ("Data", "O")])
        names = (*CURRENT_CHANNELS, "vibration_1")
        for i, name in enumerate(names):
            fixture[0, i] = (name, np.arange(12, dtype=np.float64) + i * 100)
        savemat(path, {path.stem: {"Y": fixture}})
        signals = read_signals(path, names, 3)
        np.testing.assert_array_equal(signals["vibration_1"], np.arange(12) + 200)
        path.write_bytes(b"invalid MAT")
        with self.assertRaisesRegex(ValueError, path.name):
            read_signals(path, names, 3)


class ReportingTests(unittest.TestCase):
    def test_ece_boundary_and_macro_f1(self):
        values = np.array([[1.0, 0., 0.], [0.2, 0.6, 0.2]])
        self.assertAlmostEqual(expected_calibration_error(np.array([0, 0]), values, 10), 0.3)
        self.assertAlmostEqual(bearing_macro_f1(np.array([0, 0]), np.array([0, 1])), 1 / 3)

    def test_score_all_folds_and_rerun_idempotently(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "per_bearing_results.csv"
            for fold, roles in enumerate(read_manifest().values(), 1):
                bearings = roles["test"]
                y = [CLASSES.index(LABELS[bearing]) for bearing in bearings]
                probabilities = np.eye(len(CLASSES))[y]
                np.savez(root / "metadata.npz", y=y, bearing_id=bearings, condition=[DEV] * len(y))
                np.savez(root / "predictions.npz", fp32=probabilities, int8_raw=probabilities,
                         int8_cal=probabilities)
                rows = score_fold(fold, root / "metadata.npz", root / "predictions.npz", DEV)
                save_fold(output, rows)
                save_fold(output, rows)
            summary = summarize(output)
            self.assertEqual(summary["bearings"], 17)
            self.assertEqual(summary["metrics"]["accuracy"]["mean"], 1)
            self.assertEqual(summary["metrics"]["macro_f1"]["sample_std"], 0)
            self.assertEqual(summary["metrics"]["ece_int8_cal"]["worst_bearings"], sorted(LABELS))


if __name__ == "__main__":
    unittest.main()
