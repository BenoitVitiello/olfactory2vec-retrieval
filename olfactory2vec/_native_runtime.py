"""Keep the optional LightGBM native runtime out of mixed-model serving."""

import pickle
from pathlib import Path


class InferenceUnpickler(pickle.Unpickler):
    """Load trusted project artifacts while rejecting native tree runtimes.

    This is an incompatibility guard, not a security sandbox for pickle files.
    """

    def find_class(self, module, name):
        if module.startswith("lightgbm") or module == "olfactory2vec.experiments.graded_ranker":
            raise RuntimeError(
                "This artifact contains a native LightGBM estimator. "
                "Run scripts/export_numpy_rankers.py and select its verified "
                "portable model before mixed tree/neural inference."
            )
        return super().find_class(module, name)


def load_inference_pickle(path):
    with Path(path).open("rb") as handle:
        return InferenceUnpickler(handle).load()
