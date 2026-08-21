"""Backend-independent Schur--Riesz refinement controller.

The controller operates in a Euclidean representation of the test-space residual
geometry. A PDE backend is responsible for supplying ``target = R_Y^{-1/2}F``
and candidate images ``R_Y^{-1/2} B C`` (or an equivalent whitening).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .linalg import orthonormal_span, projection_gain, quotient_block

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CandidateBlock:
    """A refinement block represented by its trial-to-test image."""

    name: str
    image: Array
    kind: str = "user"
    trial: Array | None = None
    gain_error_bound: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RefinementConfig:
    residual_tolerance: float = 1e-8
    maximum_steps: int = 20
    bulk_fraction: float = 0.5
    coverage_floor: float = 0.0
    minimum_certified_gain: float = 0.0
    minimum_riesz_value: float = 1e-10
    quotient_tolerance: float = 1e-10
    maximum_batch_size: int | None = None


@dataclass(frozen=True)
class CandidateDiagnostic:
    name: str
    kind: str
    innovation_rank: int
    lower_riesz: float
    upper_riesz: float
    exact_gain: float
    certified_gain: float
    accepted: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class StepDiagnostic:
    step: int
    residual_squared_before: float
    residual_squared_after: float
    pool_gain: float
    coverage: float
    retained_fraction: float
    predicted_residual_ratio: float
    actual_residual_ratio: float
    selected: tuple[str, ...]
    candidates: tuple[CandidateDiagnostic, ...]


@dataclass(frozen=True)
class RefinementResult:
    status: str
    image_basis: Array
    residual: Array
    selected: tuple[CandidateBlock, ...]
    steps: tuple[StepDiagnostic, ...]

    @property
    def residual_norm(self) -> float:
        return float(np.linalg.norm(self.residual))


@dataclass
class _Audited:
    candidate: CandidateBlock
    basis: Array
    lower_riesz: float
    upper_riesz: float
    exact_gain: float
    certified_gain: float
    accepted: bool
    reason: str | None


class SchurRieszRefiner:
    """Select stable h/p/operator blocks using quotient variational gain."""

    def __init__(self, config: RefinementConfig | None = None):
        self.config = config or RefinementConfig()

    def _audit(self, candidate: CandidateBlock, q: Array, residual: Array) -> _Audited:
        basis, singular, _ = quotient_block(
            candidate.image, q, self.config.quotient_tolerance
        )
        if singular.size == 0:
            return _Audited(candidate, basis, 0.0, 0.0, 0.0, 0.0, False, "redundant")
        lower = float(singular[-1] ** 2)
        upper = float(singular[0] ** 2)
        exact = projection_gain(basis, residual)
        certified = exact - max(0.0, candidate.gain_error_bound)
        if lower < self.config.minimum_riesz_value:
            return _Audited(candidate, basis, lower, upper, exact, certified, False, "unstable")
        if certified <= self.config.minimum_certified_gain:
            return _Audited(candidate, basis, lower, upper, exact, certified, False, "no_gain")
        return _Audited(candidate, basis, lower, upper, exact, certified, True, None)

    @staticmethod
    def _public(audit: _Audited, accepted: bool = False) -> CandidateDiagnostic:
        return CandidateDiagnostic(
            name=audit.candidate.name,
            kind=audit.candidate.kind,
            innovation_rank=audit.basis.shape[1],
            lower_riesz=audit.lower_riesz,
            upper_riesz=audit.upper_riesz,
            exact_gain=audit.exact_gain,
            certified_gain=audit.certified_gain,
            accepted=accepted,
            rejection_reason=audit.reason,
        )

    def refine(
        self,
        target: Array,
        incumbent_image: Array,
        candidates: Iterable[CandidateBlock],
    ) -> RefinementResult:
        target = np.asarray(target, dtype=float).reshape(-1)
        q, _ = orthonormal_span(np.asarray(incumbent_image, dtype=float), self.config.quotient_tolerance)
        residual = target - q @ (q.T @ target)
        remaining = list(candidates)
        chosen: list[CandidateBlock] = []
        reports: list[StepDiagnostic] = []

        for step in range(self.config.maximum_steps):
            before = float(residual @ residual)
            if before <= self.config.residual_tolerance**2:
                return RefinementResult("tolerance", q, residual, tuple(chosen), tuple(reports))

            audits = [self._audit(candidate, q, residual) for candidate in remaining]
            admissible = [audit for audit in audits if audit.accepted]
            if not admissible:
                return RefinementResult("no_gain", q, residual, tuple(chosen), tuple(reports))

            pool_basis, _ = orthonormal_span(
                np.column_stack([audit.basis for audit in admissible]),
                self.config.quotient_tolerance,
            )
            pool_gain = projection_gain(pool_basis, residual)
            coverage = pool_gain / before if before else 0.0
            if coverage < self.config.coverage_floor:
                return RefinementResult("no_coverage", q, residual, tuple(chosen), tuple(reports))

            batch: list[_Audited] = []
            batch_basis = np.empty((target.size, 0))
            batch_gain = 0.0
            available = admissible.copy()
            target_gain = self.config.bulk_fraction * pool_gain
            while available and batch_gain + 1e-15 < target_gain:
                best: tuple[float, _Audited, Array] | None = None
                joint = np.column_stack((q, batch_basis))
                for audit in available:
                    basis, singular, _ = quotient_block(
                        audit.candidate.image, joint, self.config.quotient_tolerance
                    )
                    if singular.size == 0:
                        continue
                    marginal = projection_gain(basis, residual)
                    score = marginal - max(0.0, audit.candidate.gain_error_bound)
                    if best is None or score > best[0]:
                        best = (score, audit, basis)
                if best is None or best[0] <= self.config.minimum_certified_gain:
                    break
                _, audit, basis = best
                batch.append(audit)
                batch_basis = np.column_stack((batch_basis, basis))
                batch_basis, _ = orthonormal_span(batch_basis, self.config.quotient_tolerance)
                batch_gain = projection_gain(batch_basis, residual)
                available.remove(audit)
                if self.config.maximum_batch_size and len(batch) >= self.config.maximum_batch_size:
                    break

            if not batch:
                return RefinementResult("no_gain", q, residual, tuple(chosen), tuple(reports))

            residual_new = residual - batch_basis @ (batch_basis.T @ residual)
            after = float(residual_new @ residual_new)
            retained = batch_gain / pool_gain if pool_gain else 0.0
            ratio = after / before if before else 0.0
            selected_ids = {id(item.candidate) for item in batch}
            reports.append(
                StepDiagnostic(
                    step=step,
                    residual_squared_before=before,
                    residual_squared_after=after,
                    pool_gain=pool_gain,
                    coverage=coverage,
                    retained_fraction=retained,
                    predicted_residual_ratio=1.0 - coverage * retained,
                    actual_residual_ratio=ratio,
                    selected=tuple(item.candidate.name for item in batch),
                    candidates=tuple(
                        self._public(audit, id(audit.candidate) in selected_ids) for audit in audits
                    ),
                )
            )
            q = np.column_stack((q, batch_basis))
            q, _ = orthonormal_span(q, self.config.quotient_tolerance)
            residual = residual_new
            for audit in batch:
                chosen.append(audit.candidate)
                remaining.remove(audit.candidate)

        return RefinementResult("budget", q, residual, tuple(chosen), tuple(reports))
