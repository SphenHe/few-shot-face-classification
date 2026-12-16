import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from few_shot_face_classification import cache, load_embeddings_cache
from few_shot_face_classification.similarity import get_classes


class PortableCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.labels = Path(tmp.name) / 'labeled'
        self.file = Path(tmp.name) / 'gallery.pkl'
        self.data = {'paths': [r'C:\labels\Ada_1.jpg', 'none_1.jpg'],
                     'embeddings': [np.array([1., 0.]), np.array([0., 1.])]}
        self.file.write_bytes(pickle.dumps(self.data))

    def load(self):
        return cache.load_or_build_embeddings_cache(self.labels, cache_file=self.file)

    def test_missing_and_empty_folder(self):
        original = self.file.read_bytes()
        with patch.object(cache, 'embed_folder', side_effect=AssertionError), \
                patch.object(cache, 'embed_paths', side_effect=AssertionError):
            for loader in (self.load, lambda: load_embeddings_cache(self.file), self.load):
                paths, vectors = loader()
                self.assertEqual(get_classes(vectors, paths, vectors), ['Ada', None])
                self.labels.mkdir(exist_ok=True)
        self.assertEqual(self.file.read_bytes(), original)

    def test_bad_cache_is_not_replaced(self):
        for content in (b'broken', pickle.dumps({'paths': [], 'embeddings': [1]})):
            self.file.write_bytes(content)
            with self.assertRaises((ValueError, pickle.UnpicklingError)):
                self.load()
            self.assertEqual(self.file.read_bytes(), content)

    def test_local_updates_still_incremental(self):
        self.labels.mkdir()
        a, b = (self.labels / name for name in ('Ada_1.jpg', 'Bob_1.jpg'))
        a.touch()
        cache.save_embeddings_cache(self.file, self.labels, [a], [1])
        b.touch()
        with patch.object(cache, 'embed_paths', return_value=([b], [2])) as embed:
            self.assertEqual(self.load(), ([a, b], [1, 2]))
            self.assertEqual(embed.call_args[0][0], [b])
