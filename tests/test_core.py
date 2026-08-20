import numpy as np

from srrefine import CandidateBlock, RefinementConfig, SchurRieszRefiner


def test_redundant_candidate_is_rejected():
    result = SchurRieszRefiner().refine(
        np.array([1.0, 1.0]),
        np.array([[1.0], [0.0]]),
        [CandidateBlock("duplicate", np.array([2.0, 0.0]))],
    )
    assert result.status == "no_gain"
    assert result.selected == ()


def test_exact_fallback_preserves_incumbent():
    incumbent = np.array([[1.0], [0.0]])
    result = SchurRieszRefiner().refine(
        np.array([1.0, 0.0]), incumbent, [CandidateBlock("unused", np.array([0.0, 1.0]))]
    )
    assert result.status == "tolerance"
    assert np.allclose(abs(result.image_basis.T @ incumbent), [[1.0]])


def test_bulk_contraction_identity():
    config = RefinementConfig(maximum_steps=1, bulk_fraction=0.5)
    result = SchurRieszRefiner(config).refine(
        np.array([0.0, 2.0, 1.0]),
        np.array([[1.0], [0.0], [0.0]]),
        [
            CandidateBlock("p", np.array([0.0, 1.0, 0.0]), kind="p"),
            CandidateBlock("operator", np.array([0.0, 0.0, 1.0]), kind="operator"),
        ],
    )
    step = result.steps[0]
    assert np.isclose(step.predicted_residual_ratio, step.actual_residual_ratio)
    assert step.selected == ("p",)


def test_stability_gate_rejects_small_scaled_direction():
    config = RefinementConfig(minimum_riesz_value=1e-4)
    result = SchurRieszRefiner(config).refine(
        np.array([0.0, 1.0]),
        np.array([[1.0], [0.0]]),
        [CandidateBlock("small", np.array([0.0, 1e-4]))],
    )
    assert result.status == "no_gain"


def test_coverage_failure_is_diagnosed():
    config = RefinementConfig(coverage_floor=0.9)
    result = SchurRieszRefiner(config).refine(
        np.array([0.0, 1.0, 1.0]),
        np.array([[1.0], [0.0], [0.0]]),
        [CandidateBlock("partial", np.array([0.0, 1.0, 0.0]))],
    )
    assert result.status == "no_coverage"
