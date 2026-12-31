"""Exercise mixed serving without loading the incompatible native tree runtime."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                                reason="The mixed runtime check requires PyTorch")


def run_python(code, tmp_path):
    environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MPLCONFIGDIR=str(tmp_path))
    return subprocess.run([sys.executable, "-X", "faulthandler", "-c", code],
                          cwd=Path(__file__).resolve().parents[1], env=environment,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("module", ["olfactory2vec.serving", "olfactory2vec.experiments.final_confirmation"])
def test_entry_points_keep_native_lightgbm_unloaded(module, tmp_path):
    result = run_python(f"import os; print(os.getpid(), flush=True); import {module}; import torch; import sys; assert 'lightgbm' not in sys.modules; torch.set_num_threads(2); layer=torch.nn.Linear(256,512); torch.nn.init.zeros_(layer.weight); assert layer(torch.ones(512,256)).shape==(512,512)", tmp_path)
    assert result.returncode == 0, result.stderr


def test_native_artifact_is_rejected_before_importing_lightgbm(tmp_path):
    from io import BytesIO
    from olfactory2vec._native_runtime import InferenceUnpickler

    with pytest.raises(RuntimeError, match="export_numpy_rankers.py"):
        InferenceUnpickler(BytesIO(b"clightgbm.sklearn\nLGBMRanker\n.")).load()
