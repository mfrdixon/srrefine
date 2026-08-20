"""Firedrake adapter helpers (alpha).

The adapter uses Firedrake only for vector ownership. Construction of the
test-space whitening remains problem-specific and is therefore supplied as a
callback rather than hidden behind an unsafe default.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ..core import CandidateBlock


def function_columns(functions: Iterable[object]) -> np.ndarray:
    """Stack local coefficient arrays from Firedrake Functions."""
    columns = []
    for function in functions:
        try:
            columns.append(np.asarray(function.dat.data_ro, dtype=float).copy())
        except AttributeError as exc:  # pragma: no cover - requires Firedrake
            raise TypeError("expected Firedrake Function objects") from exc
    return np.column_stack(columns)


def candidate_block(
    name: str,
    kind: str,
    functions: Iterable[object],
    whitened_image: Callable[[np.ndarray], np.ndarray],
) -> CandidateBlock:
    """Create a core candidate from background-space Firedrake functions."""
    trial = function_columns(functions)
    return CandidateBlock(name=name, kind=kind, trial=trial, image=whitened_image(trial))

