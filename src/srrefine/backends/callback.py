"""A small adapter for existing variational codes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core import CandidateBlock, RefinementResult, SchurRieszRefiner

Array = NDArray[np.float64]


@dataclass
class CallbackVariationalProblem:
    """Connect a solver through callbacks without depending on its package.

    ``whitened_image`` must return the common test-geometry representation
    ``R_Y^{-1/2} B columns``. The target callback returns ``R_Y^{-1/2} F``.
    """

    target: Callable[[], Array]
    incumbent_columns: Callable[[], Array]
    candidate_columns: Callable[[], Iterable[tuple[str, str, Array]]]
    whitened_image: Callable[[Array], Array]

    def refine(self, controller: SchurRieszRefiner) -> RefinementResult:
        incumbent = np.asarray(self.incumbent_columns(), dtype=float)
        incumbent_image = self.whitened_image(incumbent)
        candidates = [
            CandidateBlock(name, self.whitened_image(columns), kind=kind, trial=columns)
            for name, kind, columns in self.candidate_columns()
        ]
        return controller.refine(self.target(), incumbent_image, candidates)
