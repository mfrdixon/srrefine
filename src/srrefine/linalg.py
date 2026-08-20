"""Small dense quotient--Schur operations used by all backends."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def orthonormal_span(x: Array, relative_tolerance: float = 1e-10) -> tuple[Array, Array]:
    """Return an orthonormal range basis and retained singular values."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.size == 0 or x.shape[1] == 0:
        return np.empty((x.shape[0], 0)), np.empty(0)
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    if singular.size == 0 or singular[0] == 0:
        return np.empty((x.shape[0], 0)), np.empty(0)
    keep = singular > relative_tolerance * singular[0]
    return u[:, keep], singular[keep]


def quotient_block(
    image: Array,
    incumbent_basis: Array,
    relative_tolerance: float,
) -> tuple[Array, Array, Array]:
    """Remove incumbent content and exact numerical null directions."""
    image = np.asarray(image, dtype=float)
    if image.ndim == 1:
        image = image[:, None]
    remainder = image.copy()
    if incumbent_basis.shape[1]:
        for _ in range(2):
            remainder -= incumbent_basis @ (incumbent_basis.T @ remainder)
    basis, singular = orthonormal_span(remainder, relative_tolerance)
    gram = remainder.T @ remainder
    return basis, singular, gram


def projection_gain(basis: Array, residual: Array) -> float:
    """Exact decrease in squared residual from an orthonormal innovation."""
    if basis.shape[1] == 0:
        return 0.0
    coordinates = basis.T @ residual
    return float(coordinates @ coordinates)

