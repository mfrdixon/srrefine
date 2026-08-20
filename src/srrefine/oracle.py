"""Exact small-pool validation of the mixed-refinement oracle bound."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from .linalg import orthonormal_span, projection_gain

Array = NDArray[np.float64]


@dataclass(frozen=True)
class OracleAudit:
    k: int
    greedy_gain: float
    oracle_gain: float
    observed_ratio: float
    restricted_lower: float
    one_block_upper: float
    gamma: float
    theoretical_ratio: float
    greedy_subset: tuple[int, ...]
    oracle_subset: tuple[int, ...]


def _gain(images: list[Array], residual: Array, subset: tuple[int, ...]) -> float:
    basis, _ = orthonormal_span(np.column_stack([images[i] for i in subset]))
    return projection_gain(basis, residual)


def exact_oracle_audit(images: list[Array], residual: Array, k: int) -> OracleAudit:
    """Enumerate a small fixed pool and compare exact greedy with its oracle."""
    if not 1 <= k <= len(images):
        raise ValueError("k must lie between one and the pool size")
    normalized = []
    for image in images:
        block = np.asarray(image, dtype=float)
        if block.ndim == 1:
            block = block[:, None]
        basis, _ = orthonormal_span(block)
        normalized.append(basis)

    oracle_subset = max(combinations(range(len(images)), k), key=lambda s: _gain(normalized, residual, s))
    oracle_gain = _gain(normalized, residual, oracle_subset)
    selected: tuple[int, ...] = ()
    for _ in range(k):
        selected = max(
            (selected + (j,) for j in range(len(images)) if j not in selected),
            key=lambda s: _gain(normalized, residual, s),
        )
    greedy_gain = _gain(normalized, residual, selected)

    atoms = [column[:, None] for block in normalized for column in block.T]
    lower = np.inf
    for size in range(1, min(2 * k, len(atoms)) + 1):
        for subset in combinations(range(len(atoms)), size):
            gram = np.column_stack([atoms[i] for i in subset])
            eig = np.linalg.eigvalsh(gram.T @ gram)[0]
            lower = min(lower, float(eig))
    upper = max(float(np.linalg.norm(atom) ** 2) for atom in atoms)
    gamma = max(0.0, lower / upper)
    return OracleAudit(
        k=k,
        greedy_gain=greedy_gain,
        oracle_gain=oracle_gain,
        observed_ratio=greedy_gain / oracle_gain if oracle_gain else 1.0,
        restricted_lower=lower,
        one_block_upper=upper,
        gamma=gamma,
        theoretical_ratio=1.0 - np.exp(-gamma),
        greedy_subset=selected,
        oracle_subset=oracle_subset,
    )

