"""Few-Shot Face Classification package."""
from few_shot_face_classification.cache import build_embeddings_cache, load_embeddings_cache
from few_shot_face_classification.similarity import FaceMatcher


def __getattr__(name):
    # Vector-only clients need neither PyTorch nor detector/model initialization.
    if name in {'add_none', 'detect_and_export', 'recognise', 'validate_labels'}:
        from . import main
        return getattr(main, name)
    if name in {'count_people', 'count_people_in_folder'}:
        from . import people_count
        return getattr(people_count, name)
    raise AttributeError(name)

__all__ = [
    "FaceMatcher",
    "add_none",
    "build_embeddings_cache",
    "load_embeddings_cache",
    "count_people",
    "count_people_in_folder",
    "detect_and_export",
    "recognise",
    "validate_labels",
]
