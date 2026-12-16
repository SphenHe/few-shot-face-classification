import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from few_shot_face_classification import FaceMatcher, similarity


class MatcherTests(unittest.TestCase):
    def test_repeated_queries_share_thresholds_and_preserve_order(self):
        paths = [Path(f'{name}_{i}.jpg') for name, count in
                 [('Z', 1), ('A', 5), ('B', 2), ('none', 1)] for i in range(count)]
        vectors = np.eye(4, dtype=np.float32)
        references = [vectors[i] for i in [0, 1, 1, 1, 1, 1, 2, 2, 3]]
        queries = list(vectors) * 20 + [vectors[0] + vectors[1]]
        with patch.object(similarity, '_class_thresholds', wraps=similarity._class_thresholds) as thresholds:
            matcher = FaceMatcher(paths, references)
            self.assertEqual(matcher.match(queries), ['Z', 'A', 'B', None] * 20 + [None])
            self.assertEqual(matcher.match([vectors[0]], thr=-1), [None])
            self.assertEqual(matcher.match([]), [])
            thresholds.assert_called_once()

    def test_empty_and_negative_only(self):
        query = [np.ones(3)]
        self.assertEqual(FaceMatcher([], []).match(query), [None])
        self.assertEqual(FaceMatcher([Path('none_1.png')], query).match(query), [None])
