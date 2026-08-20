import numpy as np

from srrefine import exact_oracle_audit


def test_exact_oracle_audit_is_nonvacuous():
    images = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    audit = exact_oracle_audit(images, np.array([1.0, 0.5, 0.2]), k=2)
    assert np.isclose(audit.observed_ratio, 1.0)
    assert audit.theoretical_ratio > 0
    assert audit.greedy_gain >= audit.theoretical_ratio * audit.oracle_gain

