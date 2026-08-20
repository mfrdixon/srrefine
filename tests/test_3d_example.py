# ruff: noqa: I001
import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "examples" / "poisson_3d.py"
SPEC = importlib.util.spec_from_file_location("poisson_3d", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_3d_operator_is_symmetric_positive_on_columns():
    incumbent, candidates, _, _ = MODULE.trial_columns(5)
    columns = np.column_stack((incumbent, candidates[:, :3]))
    action = MODULE.numpy_action(columns, 5)
    gram = columns.T @ action
    assert np.allclose(gram, gram.T, atol=1e-10)
    assert np.linalg.eigvalsh(gram)[0] > 0
