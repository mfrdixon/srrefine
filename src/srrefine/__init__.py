"""Certified Schur--Riesz refinement."""

from .core import (
    CandidateBlock,
    RefinementConfig,
    RefinementResult,
    SchurRieszRefiner,
    StepDiagnostic,
)
from .oracle import OracleAudit, exact_oracle_audit

__all__ = [
    "CandidateBlock",
    "OracleAudit",
    "RefinementConfig",
    "RefinementResult",
    "SchurRieszRefiner",
    "StepDiagnostic",
    "exact_oracle_audit",
]

__version__ = "0.1.0"

