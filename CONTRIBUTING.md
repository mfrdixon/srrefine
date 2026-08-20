# Contributing

Contributions are welcome, especially:

- Firedrake background-space and mesh-transfer adapters;
- MFEM partial-assembly and GPU block actions;
- distributed PETSc Gram reductions;
- independently certified continuum estimators;
- reproducible coercive and noncoercive PDE examples.

Please keep three layers separate:

1. backend PDE formulation and estimators;
2. candidate generation;
3. backend-independent quotient, stability, gain, and selection logic.

Run before submitting:

```bash
pip install -e '.[test,examples]'
pytest
ruff check .
```

New diagnostics should state whether they implement a classical identity, an
imported theorem, or a method-specific certificate.

