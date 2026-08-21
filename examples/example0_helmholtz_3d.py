#!/usr/bin/env python3
"""Example 0: independent adjoint-Petrov selection for 3D Helmholtz.

The operator and training loads generate a reduced response space.  A first
adjoint sketch selects between that space and a matched spectral incumbent; a
statistically independent sketch fits reduced coefficients.  Full solutions
are used only for the final audit.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def problem(n: int, k0: float):
    h = 1.0 / (n + 1)
    grid = np.linspace(h, 1.0 - h, n)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    one = np.ones(n)
    lap1 = sparse.diags((-one, 2 * one, -one), (-1, 0, 1), shape=(n, n)) / h**2
    eye = sparse.eye(n, format="csc")
    minus_lap = (
        sparse.kron(sparse.kron(lap1, eye), eye)
        + sparse.kron(sparse.kron(eye, lap1), eye)
        + sparse.kron(sparse.kron(eye, eye), lap1)
    )
    refractive_index = (
        1.0
        + 0.38 * np.exp(-((x-.62)**2/.035 + (y-.45)**2/.055 + (z-.53)**2/.045))
        + 0.14 * np.sin(3*np.pi*x)**2
        + 0.10 * (z > .64)
    )
    diagonal = -(k0 * refractive_index.ravel())**2 + 1j*.03*k0**2
    return x, y, z, (minus_lap.astype(complex) + sparse.diags(diagonal)).tocsc()


def loads(x, y, z, count: int, k0: float, rng: np.random.Generator):
    values = []
    for _ in range(count):
        center = rng.uniform(.18, .82, 3)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        width = rng.uniform(.010, .025)
        envelope = np.exp(-sum((q-c)**2 for q, c in zip((x, y, z), center))/width)
        phase = np.exp(1j*k0*sum(d*q for d, q in zip(direction, (x, y, z))))
        values.append((envelope*phase).ravel())
    return np.column_stack(values)


def spectral_pool(x, y, z, k0: float, maximum: int = 64):
    indices = sorted(
        (abs(np.pi**2*(p*p+q*q+r*r)-k0**2), p, q, r)
        for p in range(1, 10) for q in range(1, 10) for r in range(1, 10)
    )[:maximum]
    return np.column_stack([
        (np.sin(p*np.pi*x)*np.sin(q*np.pi*y)*np.sin(r*np.pi*z)).ravel()
        for _, p, q, r in indices
    ])


def orthogonalize(values, tolerance=1e-11):
    q, singular, _ = np.linalg.svd(values, full_matrices=False)
    return q[:, singular > tolerance*singular[0]]


def adjoint_sketch(lu, unknowns: int, rank: int, seed: int):
    rng = np.random.default_rng(seed)
    probes = (rng.normal(size=(unknowns, rank)) +
              1j*rng.normal(size=(unknowns, rank))) / np.sqrt(2*rank)
    return lu.solve(probes, trans="H")


def reduced_fit(operator, space, loads_, tests):
    image = operator @ space
    coefficients = np.linalg.lstsq(
        tests.conj().T @ image, tests.conj().T @ loads_, rcond=1e-11
    )[0]
    residual = tests.conj().T @ (loads_ - image @ coefficients)
    scale = np.linalg.norm(tests.conj().T @ loads_, axis=0)
    return coefficients, float(np.mean(np.linalg.norm(residual, axis=0)/scale))


def audit(operator, lu, space, loads_, tests):
    coefficients, _ = reduced_fit(operator, space, loads_, tests)
    exact = lu.solve(loads_)
    errors = np.linalg.norm(exact-space@coefficients, axis=0)/np.linalg.norm(exact, axis=0)
    return float(np.mean(errors)), float(np.max(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--quick", action="store_true", help="Use one seed and two dimensions.")
    args = parser.parse_args()
    k0 = 17.0
    dimensions = (8, 24) if args.quick else (8, 12, 16, 24)
    seeds = (17,) if args.quick else (17, 29, 41)
    x, y, z, operator = problem(args.n, k0)
    started = time.perf_counter()
    lu = splu(operator)
    selection_tests = adjoint_sketch(lu, args.n**3, args.rank, 20260820)
    fit_tests = adjoint_sketch(lu, args.n**3, args.rank, 20260821)
    incumbent_pool = orthogonalize(spectral_pool(x, y, z, k0))
    records = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        training = loads(x, y, z, 32, k0, rng)
        marking = loads(x, y, z, 16, k0, rng)
        testing = loads(x, y, z, 24, k0, rng)
        automatic_pool = orthogonalize(lu.solve(training))
        for dimension in dimensions:
            spaces = {
                "spectral-polynomial": incumbent_pool[:, :dimension],
                "operator-adapted": automatic_pool[:, :dimension],
            }
            marking_scores = {
                name: reduced_fit(operator, space, marking, selection_tests)[1]
                for name, space in spaces.items()
            }
            selected = min(marking_scores, key=marking_scores.get)
            audits = {
                name: audit(operator, lu, space, testing, fit_tests)
                for name, space in spaces.items()
            }
            records.append({
                "seed": seed, "dimension": dimension, "selected": selected,
                "spectral_error": audits["spectral-polynomial"][0],
                "operator_error": audits["operator-adapted"][0],
                "operator_worst_error": audits["operator-adapted"][1],
            })
    print(json.dumps({
        "unknowns": args.n**3, "sketch_rank": args.rank,
        "seconds": time.perf_counter()-started, "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
