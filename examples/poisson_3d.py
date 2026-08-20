#!/usr/bin/env python3
"""Three-dimensional structured Poisson mechanism test.

The example builds h-like local tents, polynomial modes, and operator-aligned
sine modes on an n^3 Dirichlet grid. Operator actions can run on CPU or CUDA.
Only the small Gram embedding is passed to the backend-independent controller.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from srrefine import CandidateBlock, RefinementConfig, SchurRieszRefiner, exact_oracle_audit


def coordinates(n: int):
    x = np.arange(1, n + 1, dtype=float) / (n + 1)
    return np.meshgrid(x, x, x, indexing="ij")


def trial_columns(n: int):
    x, y, z = coordinates(n)
    envelope = x * (1 - x) * y * (1 - y) * z * (1 - z)
    columns = []
    names = []
    kinds = []

    # Coarse incumbent.
    incumbent = np.column_stack(
        [
            (envelope * np.sin(i * np.pi * x) * np.sin(j * np.pi * y)).ravel()
            for i, j in ((1, 1), (2, 1), (1, 2))
        ]
    )

    # Local h-like tents.
    for center in ((0.25, 0.25, 0.25), (0.75, 0.25, 0.5), (0.25, 0.75, 0.5),
                   (0.75, 0.75, 0.75), (0.5, 0.5, 0.25), (0.5, 0.5, 0.75)):
        radius = 0.28
        value = np.maximum(
            0.0,
            1.0 - (abs(x - center[0]) + abs(y - center[1]) + abs(z - center[2])) / radius,
        )
        columns.append((envelope * value).ravel())
        names.append(f"h:{center}")
        kinds.append("h")

    # Global polynomial enrichments.
    for powers in ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
        value = envelope * (2 * x - 1) ** powers[0] * (2 * y - 1) ** powers[1] * (2 * z - 1) ** powers[2]
        columns.append(value.ravel())
        names.append(f"p:{powers}")
        kinds.append("p")

    # Operator/eigenfunction modes, constructed without the target solution.
    for modes in ((1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 1), (3, 1, 1), (1, 3, 1)):
        value = np.sin(modes[0] * np.pi * x) * np.sin(modes[1] * np.pi * y) * np.sin(modes[2] * np.pi * z)
        columns.append(value.ravel())
        names.append(f"operator:{modes}")
        kinds.append("operator")
    return incumbent, np.column_stack(columns), names, kinds


def numpy_action(columns: np.ndarray, n: int) -> np.ndarray:
    values = columns.reshape(n, n, n, -1)
    padded = np.pad(values, ((1, 1), (1, 1), (1, 1), (0, 0)))
    action = 6 * values.copy()
    action -= padded[:-2, 1:-1, 1:-1]
    action -= padded[2:, 1:-1, 1:-1]
    action -= padded[1:-1, :-2, 1:-1]
    action -= padded[1:-1, 2:, 1:-1]
    action -= padded[1:-1, 1:-1, :-2]
    action -= padded[1:-1, 1:-1, 2:]
    return ((n + 1) ** 2 * action).reshape(n**3, -1)


def torch_action(columns: np.ndarray, n: int, device: str) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(columns.T.reshape(-1, 1, n, n, n), dtype=torch.float64, device=device)
    kernel = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float64, device=device)
    kernel[0, 0, 1, 1, 1] = 6
    for index in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        kernel[0, 0, index[0], index[1], index[2]] = -1
    output = functional.conv3d(tensor, kernel, padding=1) * (n + 1) ** 2
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return output.reshape(columns.shape[1], -1).T.cpu().numpy()


def small_energy_embedding(columns: np.ndarray, action: np.ndarray, load: np.ndarray):
    gram = (columns.T @ action + action.T @ columns) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    keep = eigenvalues > 1e-11 * eigenvalues[-1]
    image = np.sqrt(eigenvalues[keep])[:, None] * eigenvectors[:, keep].T
    rhs = columns.T @ load
    target = np.linalg.lstsq(image.T, rhs, rcond=1e-11)[0]
    return image, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    incumbent, candidates, names, kinds = trial_columns(args.n)
    all_columns = np.column_stack((incumbent, candidates))
    x, y, z = coordinates(args.n)
    load = (
        np.exp(-((x - 0.68) ** 2 + (y - 0.31) ** 2 + (z - 0.56) ** 2) / 0.025)
        + 0.35 * np.sin(np.pi * x) * np.sin(2 * np.pi * y) * np.sin(2 * np.pi * z)
    ).ravel()

    started = time.perf_counter()
    if args.device == "cuda":
        action = torch_action(all_columns, args.n, "cuda")
    else:
        action = numpy_action(all_columns, args.n)
    operator_seconds = time.perf_counter() - started
    image, target = small_energy_embedding(all_columns, action, load)
    incumbent_image = image[:, : incumbent.shape[1]]
    candidate_images = image[:, incumbent.shape[1] :]
    blocks = [
        CandidateBlock(name, candidate_images[:, j], kind=kind, trial=candidates[:, j])
        for j, (name, kind) in enumerate(zip(names, kinds))
    ]
    result = SchurRieszRefiner(
        RefinementConfig(maximum_steps=6, bulk_fraction=0.5, minimum_riesz_value=1e-12)
    ).refine(target, incumbent_image, blocks)
    audit = exact_oracle_audit(
        [candidate_images[:, j] for j in range(min(10, candidate_images.shape[1]))],
        target - incumbent_image @ np.linalg.lstsq(incumbent_image, target, rcond=None)[0],
        k=3,
    )
    payload = {
        "grid": args.n,
        "unknowns": args.n**3,
        "device": args.device,
        "operator_seconds": operator_seconds,
        "status": result.status,
        "selected": [candidate.name for candidate in result.selected],
        "steps": len(result.steps),
        "initial_residual": float(np.linalg.norm(target - incumbent_image @ np.linalg.lstsq(incumbent_image, target, rcond=None)[0])),
        "final_residual": result.residual_norm,
        "oracle_observed_ratio": audit.observed_ratio,
        "oracle_theoretical_ratio": audit.theoretical_ratio,
    }
    print(json.dumps(payload, indent=2 if args.json else None))


if __name__ == "__main__":
    main()

