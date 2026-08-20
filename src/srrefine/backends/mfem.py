"""MFEM-facing array contract (alpha).

The production adapter belongs in C++ so it can preserve partial assembly and
device memory. This Python helper documents and validates the expected block
operator actions without claiming a complete pyMFEM integration.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core import CandidateBlock


def candidate_from_operator(
    name: str,
    kind: str,
    trial_columns: np.ndarray,
    apply_whitened_operator: Callable[[np.ndarray], np.ndarray],
) -> CandidateBlock:
    trial = np.asarray(trial_columns, dtype=float)
    return CandidateBlock(name, apply_whitened_operator(trial), kind=kind, trial=trial)

