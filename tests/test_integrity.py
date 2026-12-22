import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import models

from benchmark import (
    build_aligned_samples,
    classification_counts,
    make_preprocess,
    read_synset_index,
    summarize_latencies,
    validate_labels,
    validate_split_isolation,
)


class SplitIntegrityTests(unittest.TestCase):
    def test_same_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            Image.new("RGB", (2, 2), "red").save(image)
            with self.assertRaisesRegex(ValueError, "Split overlap"):
                validate_split_isolation([image], [image])

    def test_duplicate_content_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.new("RGB", (2, 2), "red").save(first)
            first.rename(second)
            first.write_bytes(second.read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate SHA-256=1"):
                validate_split_isolation([first], [second])

    def test_disjoint_splits_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.new("RGB", (2, 2), "red").save(first)
            Image.new("RGB", (2, 2), "blue").save(second)
            eval_hashes, calib_hashes = validate_split_isolation([first], [second])
            self.assertFalse(eval_hashes & calib_hashes)

    def test_class_mapping_and_reproducible_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "val"
            root.mkdir()
            categories = ["tench", "English springer"]
            mapping = {"0": {"synset": "n1", "label": "tench"},
                       "217": {"synset": "n2", "label": "English springer"}}
            mapping_path = Path(tmp) / "index.json"
            mapping_path.write_text(json.dumps(mapping))
            for folder in ("n1", "n2"):
                (root / folder).mkdir()
                Image.new("RGB", (4, 4), "red").save(root / folder / "one.png")
                Image.new("RGB", (4, 4), "blue").save(root / folder / "two.png")
            class_categories = ["unused"] * 218
            class_categories[0] = "tench"
            class_categories[217] = "English springer"
            self.assertEqual(read_synset_index(mapping_path, class_categories),
                             {"n1": 0, "n2": 217})
            left, _ = build_aligned_samples(root, class_categories,
                                             mapping_path, 4, 42)
            right, _ = build_aligned_samples(root, class_categories,
                                              mapping_path, 4, 42)
            self.assertEqual(left, right)
            self.assertEqual({label for _, label in left}, {0, 217})

    def test_wrong_class_name_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"0": ["n1", "wrong"]}))
            with self.assertRaisesRegex(ValueError, "Class-index mismatch"):
                read_synset_index(path, ["tench"])


class EvaluationIntegrityTests(unittest.TestCase):
    def test_label_range_and_dimensions(self):
        self.assertTrue(np.array_equal(validate_labels(np.array([0, 1]), 2, 2), [0, 1]))
        for labels, count in ((np.array([-1]), 1), (np.array([2]), 1), (np.array([[0, 1]]), 2)):
            with self.assertRaises(ValueError):
                validate_labels(labels, count, 2)

    def test_top1_top5_counts(self):
        logits = np.array([[0.1, 0.9, 0.0, -1.0, -2.0],
                           [0.9, 0.1, 0.0, -1.0, -2.0]])
        top1, top5 = classification_counts(logits, np.array([1, 3]))
        self.assertEqual(top1, 1)
        self.assertEqual(top5, 2)

    def test_invalid_logits_rejected(self):
        with self.assertRaises(ValueError):
            classification_counts(np.array([[np.nan, 0.0]]), np.array([0]))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            classification_counts(np.array([0.0, 1.0]), np.array([1]))

    def test_pretrained_weight_transform_is_stable_nchw_float(self):
        image = Image.new("RGB", (256, 192), (220, 35, 70))
        for weights in (models.MobileNet_V3_Small_Weights.DEFAULT,
                        models.ResNet18_Weights.DEFAULT):
            transform = make_preprocess(weights)
            first = transform(image)
            second = transform(image)
            self.assertEqual(tuple(first.shape), (3, 224, 224))
            self.assertEqual(str(first.dtype), "torch.float32")
            self.assertTrue(first.is_contiguous())
            self.assertTrue(np.array_equal(first.numpy(), second.numpy()))

    def test_latency_aggregation_retains_repeat_variability(self):
        summary = summarize_latencies([[1.0, 3.0], [2.0, 4.0]])
        self.assertEqual(summary["p50_ms"], 2.5)
        self.assertEqual(summary["repeat_mean_ms"], [2.0, 3.0])
        self.assertEqual(summary["throughput_img_s"], 400.0)
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            summarize_latencies([[1.0, float("nan")]])


if __name__ == "__main__":
    unittest.main()
