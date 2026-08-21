# srrefine

**Certified mixed h/p/operator refinement for Firedrake, MFEM, PETSc, and
other variational solvers.**

`srrefine` is a backend-independent refinement library. It does not replace a
finite-element package: the existing solver continues to own the mesh,
variational forms, assembly, boundary conditions, linear solvers, and native
h/p refinement. `srrefine` supplies the adaptive decision layer that compares
ordinary polynomial refinements with operator-derived or nonpolynomial
functions on one variational scale.

The motivation comes from **Kolmogorov width theory**. For a declared compact
solution family and norm, its width identifies the smallest worst-case error
attainable by a fixed-dimensional linear space. When that family is generated
by a compact PDE transfer operator, its leading singular functions are
dimension-optimal and generally need not be polynomial. Babuška and Lipton
used this principle to construct nearly optimal local approximation spaces for
multiscale elliptic problems. Width theory therefore explains why
operator-adapted functions can be more economical than generic polynomial
coordinates for a restricted PDE family.

Width theory does **not**, by itself, provide an adaptive implementation for a
finite, approximate collection of h-, p-, and operator-derived candidates.
`srrefine` addresses that operational gap:

```text
width/operator theory proposes potentially efficient functions
                         |
                         v
Schur projection removes what the incumbent already represents
                         |
                         v
Riesz diagnostics reject unstable or nearly redundant directions
                         |
                         v
certified variational gain chooses useful refinements for the present problem
```

```text
existing PDE solver
        |
        | incumbent space, residual geometry, candidate images
        v
  project out represented content
        |
  test quotient--Riesz stability
        |
  measure certified variational gain
        |
  bulk-select stable innovations
        v
accepted enlarged space, or the incumbent unchanged
```

The package contains:

- a NumPy reference implementation of quotienting, Schur gain, stability
  gates, bulk coverage, and exact small-pool oracle audits;
- a callback interface for connecting any variational code;
- PETSc vector/matrix bridges, with Firedrake as the first intended plugin;
- an MFEM-facing operator interface for a later C++/GPU implementation;
- complete diagnostics showing why each proposed block was accepted or
  rejected.

The current release is an **alpha research implementation**. The NumPy core is
functional and tested. Firedrake, PETSc, and MFEM integrations are adapter
layers, not yet replacements for mature native adaptivity.

## Mathematical idea

A backend supplies a Euclidean representation of its test-space residual
geometry. With test-space Riesz map $R_Y$, variational operator $B$,
right-hand side $F$, and incumbent trial space $V$, define

$$
g=R_Y^{-1/2}F, \qquad
Z=R_Y^{-1/2}B(V), \qquad
C_q=R_Y^{-1/2}B(\mathcal C_q),
$$

where $\mathcal C_q$ is the trial-function block proposed by candidate $q$.

For every h-, p-, or structured candidate, `srrefine` computes

$$
Q_q=(I-P_Z)C_q, \qquad
D_q=Q_q^*Q_q, \qquad
\operatorname{gain}_q=
\left\|P_{\operatorname{range}(Q_q)}r\right\|_2^2,
$$

where $P_Z$ is the orthogonal projector onto the incumbent image and
$r=(I-P_Z)g$ is its unresolved residual.

Numerical null directions are removed. The retained singular values of `Q_q`
give quotient--Riesz stability diagnostics. Candidate blocks with positive
certified gain compete in a common pool; bulk selection retains a prescribed
fraction of the pool gain. If no candidate clears the gates, the incumbent is
returned unchanged.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
pytest
python examples/poisson_3d.py --n 12
python examples/example0_helmholtz_3d.py --quick
```

`example0_helmholtz_3d.py` is the locked noncoercive mechanism test from the
paper.  It uses disjoint training, marking, and audit loads together with two
independent adjoint Petrov sketches: one selects between matched spaces and the
other fits reduced coefficients.  Run without `--quick` to reproduce the
three-seed, four-dimension study on the $20^3$ grid.

```python
import numpy as np
from srrefine import CandidateBlock, RefinementConfig, SchurRieszRefiner

target = np.array([1.0, 0.5, 0.2])
incumbent = np.array([[1.0], [0.0], [0.0]])
candidates = [
    CandidateBlock("p-mode", np.array([0.0, 1.0, 0.0]), kind="p"),
    CandidateBlock("operator-mode", np.array([0.0, 0.0, 1.0]), kind="operator"),
]

result = SchurRieszRefiner(
    RefinementConfig(residual_tolerance=1e-10, bulk_fraction=0.5)
).refine(target, incumbent, candidates)

print(result.status, result.residual_norm)
for step in result.steps:
    print(step.selected, step.coverage, step.actual_residual_ratio)
```

## Integration model

### Firedrake

Firedrake is the first intended high-level integration. A Firedrake adapter
should assemble or apply `R_Y^(-1/2) B`, convert native h/p and structured
candidate functions to PETSc vectors, call the backend-independent controller,
and prolong accepted vectors into the enlarged solve. The first implementation
represents structured candidates in a rich background Firedrake space; it does
not require a new UFL element.

### MFEM

The MFEM path uses `Operator`/`BlockOperator`: the incumbent sparse or
partially assembled operator is retained and accepted refinements add small
coupling blocks. This is the preferred route for large CPU/GPU studies.

### PETSc

PETSc supplies the common low-level execution layer. `MatShell`, `PCShell`,
KSP, and block-vector actions can expose matrix-free candidate images and
small Schur blocks without constructing a dense complement.

See [`docs/integration.md`](docs/integration.md) for the adapter contract.

## Validation

The reference core passes seven unit/mechanism tests locally and inside a CUDA
container. A 3D Dirichlet Poisson test has also run on an NVIDIA T4 at
$96^3=884{,}736$ unknowns. The GPU and CPU implementations select identical
refinement paths on the matched $32^3$ test. These are software and mechanism
checks, not yet a mature Firedrake/MFEM benchmark or a GPU speed claim. See the
full [`validation record`](docs/validation.md).

## Theory and citation

The general quotient--innovation stability theory and the variational
refinement method are developed separately:

1. Matthew Dixon, *Successive Schur--Riesz Analysis for Approximation:
   Quotient Stability, Exact Enrichment, and Numerical Approximation*, 2026.
   **arXiv identifier forthcoming.**
2. Matthew Dixon, *Schur--Riesz Refinement for Variational Approximation*,
   2026. **arXiv identifier forthcoming.**

The arXiv identifiers are deliberately not guessed. Replace the two
`forthcoming` entries with permanent arXiv links once the submissions are
registered. Machine-readable citation metadata are in [`CITATION.cff`](CITATION.cff).

The width-theoretic foundations include:

- A. N. Kolmogorov, “Über die beste Annäherung von Funktionen einer gegebenen
  Funktionenklasse,” *Annals of Mathematics* 37 (1936), 107–110.
- A. Pinkus, *n-Widths in Approximation Theory*, Springer, 1985.
- I. Babuška and R. Lipton, “Optimal local approximation spaces for generalized
  finite element methods with application to multiscale problems,” *Multiscale
  Modeling & Simulation* 9 (2011), 373–406,
  [doi:10.1137/100791051](https://doi.org/10.1137/100791051).

These works motivate candidate construction and dimension efficiency. They do
not contain the Schur–Riesz selection, stability gates, fallback rule, or
mixed-refinement certificates implemented here.

The software distinguishes imported theory, classical numerical-analysis
identities, and package-specific algorithms. See
[`docs/theory-provenance.md`](docs/theory-provenance.md).

## Status and scope

What is working now:

- stable quotienting of redundant candidate blocks;
- exact residual-gain calculation;
- Riesz lower/upper diagnostics;
- bulk-coverage refinement and exact incumbent fallback;
- per-step contraction diagnostics;
- exact enumeration for controlled near-oracle audits.

Still under development:

- native mesh mutation and h/p prolongation in Firedrake;
- matrix-free distributed pool construction;
- MFEM partial-assembly and GPU kernels;
- independently certified quadrature and continuum estimators;
- application-scale 3D validation.

## License

BSD-3-Clause.
