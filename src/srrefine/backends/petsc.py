"""Optional PETSc vector bridge.

This module intentionally imports petsc4py lazily. It translates distributed
PETSc vectors to local NumPy arrays for the alpha reference implementation.
Production distributed Gram reductions are a planned backend.
"""

from __future__ import annotations

import numpy as np


def local_array(vector) -> np.ndarray:
    """Copy the locally owned entries of a PETSc Vec."""
    try:
        from petsc4py import PETSc  # noqa: F401
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("install srrefine[petsc] to use PETSc bridges") from exc
    return np.asarray(vector.getArray(readonly=True), dtype=float).copy()


def apply_columns(operator, vectors) -> np.ndarray:
    """Apply a PETSc Mat to a sequence of Vec objects and stack local outputs."""
    columns = []
    for vector in vectors:
        output = operator.createVecLeft()
        operator.mult(vector, output)
        columns.append(local_array(output))
    return np.column_stack(columns)

