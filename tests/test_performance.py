"""Regression tests using synthetic inputs, without pretrained weights."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from few_shot_face_classification import embed, main, similarity


class PerformanceTests(unittest.TestCase):
    def test_crop_limit_and_order(self):
        detector = Mock()
        detector.detect.side_effect = [(np.arange(2), None), (None, None), (np.arange(2, 10), None)]

        def extract(image, boxes, save_path):
            self.assertLessEqual(len(boxes), 3)
            return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 1, 1, 1)

        detector.extract.side_effect = extract
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1, 1, bias=False))
        torch.nn.init.ones_(model[1].weight)
        with patch.object(embed, 'load_single'), patch.object(embed, 'resolve_face_batch_size', return_value=3):
            paths, vectors, boxes = embed.embed_batch_with_boxes(
                ['a', 'b', 'c'], mtcnn=detector, vggface2=model,
            )
        self.assertEqual(paths, ['a'] * 2 + ['c'] * 8)
        np.testing.assert_array_equal(np.ravel(vectors), np.arange(10))
        np.testing.assert_array_equal(boxes, np.arange(10))

    def test_thresholds_match_exhaustive_search(self):
        rng = np.random.default_rng(15)
        refs = similarity._l2_normalize(rng.random((1300, 32)).astype(np.float32))
        groups = {'a': refs[:550], 'b': refs[550:551], 'c': refs[551:1200]}
        negatives = refs[1200:]
        thresholds = similarity._class_thresholds(groups, negatives, .08)
        for key, group in groups.items():
            others = np.vstack([v for k, v in groups.items() if k != key] + [negatives])
            minimum = similarity._normalized_euclidean_distances(group, others).min()
            cap = similarity._class_thresholds({key: group}, None, .08)[key]
            self.assertAlmostEqual(thresholds[key], min(cap, max(0, minimum - .08)), places=5)

    def test_cached_validation_moves_only_invalid_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / 'labels'
            labels.mkdir()
            good, empty, multi = [labels / name for name in ('good.jpg', 'empty.jpg', 'multi.jpg')]
            for path in (good, empty, multi):
                path.touch()
            cached = ([good, multi, multi], [1, 2, 3])
            with patch.object(main, 'load_or_build_embeddings_cache', return_value=cached), \
                    patch.object(main, 'get_networks', side_effect=AssertionError):
                main.detect_and_export(root / 'raw', labels, root / 'out')
            self.assertTrue(good.exists())
            self.assertEqual({p.name for p in (root / 'error_data').iterdir()}, {empty.name, multi.name})
