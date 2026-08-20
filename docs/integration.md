# Backend integration contract

`srrefine` acts on a Euclidean representation of a variational residual. A
backend must provide the following operations.

| Operation | Mathematical object | Backend responsibility |
|---|---|---|
| target | `R_Y^(-1/2) F` | apply the test-space Riesz whitening |
| incumbent image | `R_Y^(-1/2) B V` | assemble or apply the trial-to-test map |
| candidate image | `R_Y^(-1/2) B C_q` | expose h/p/operator candidates |
| trial columns | `C_q` | retain data needed to enlarge the trial solve |
| estimator | continuum or residual bound | provide the PDE-specific stopping test |
| prolongation | old to enlarged space | preserve the incumbent exactly |

The core deliberately does not assume a mesh, element, PDE, or linear solver.
It assumes that all supplied images use the same test-space inner product.

## Recommended Firedrake implementation

1. Retain the standard Firedrake function space and variational forms.
2. Choose a rich background space for structured candidates.
3. Use assembled PETSc matrices or matrix-free actions to obtain candidate
   trial-to-test images.
4. Call `SchurRieszRefiner` on local or distributed small blocks.
5. Represent accepted structured functions as an auxiliary low-rank block.
6. Use PETSc `MatNest`/`MatShell` and a field-split or custom Python PC for the
   enlarged solve.
7. Delegate ordinary h/p mesh changes and transfer to Firedrake.

## Recommended MFEM implementation

1. Express accepted trial columns through an MFEM `Operator`.
2. Combine the native operator and low-rank coupling through `BlockOperator`.
3. Use partial assembly for the native high-order block.
4. Evaluate candidate images in batches on device.
5. Return only small Gram matrices to the controller.

## Distributed execution

Candidate images remain distributed. Compute only:

```text
Q*Q, Q*r, local singular-value enclosures, and selected columns.
```

Global reductions are therefore proportional to the candidate-block size,
not the number of PDE unknowns. Full candidate vectors need not be gathered.

