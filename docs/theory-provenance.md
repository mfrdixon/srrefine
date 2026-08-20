# Theory provenance

`srrefine` is an implementation of a theory-driven methodology, but not every
linear-algebra operation in the package is new.

## Imported theory

- Successive quotient--Riesz stability is developed in *Successive
  Schur--Riesz Analysis for Approximation*.

## Classical ingredients

- Hilbert-space projection and Galerkin Pythagoras;
- Schur complements and singular-value quotienting;
- minimum-residual and inf--sup stability;
- Dörfler-style bulk selection;
- weak-greedy and weak-submodular approximation bounds.

## Method-specific contributions

- comparing h/p/operator blocks after removing incumbent content;
- using quotient--Riesz values as a stability gate rather than a ranking proxy;
- perturbation-safe variational-gain comparisons;
- pool-coverage diagnostics and exact incumbent fallback;
- mixed-refinement near-oracle certificates with computable numerical-error
  penalties.

The package diagnostics mirror this separation: stability, variational value,
coverage, and numerical uncertainty are reported independently.

