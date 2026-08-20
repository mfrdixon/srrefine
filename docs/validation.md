# Validation record

## Local reference tests

- Date: 2026-08-20
- Platform: Apple Silicon macOS
- Result: 7/7 tests passed
- 3D Poisson grid: `10^3` unknowns
- Initial/final represented energy residual: `0.4924 / 0.02716`

## EC2 CUDA validation

- Account region: `us-east-1`
- Instance: `g4dn.xlarge`
- GPU: NVIDIA Tesla T4, 15 GB
- Container: `Dockerfile.cuda`
- Result: 7/7 tests passed inside the CUDA container

Matched `32^3` CPU and CUDA runs selected the identical sequence of h-, p-,
and operator-derived blocks. Final represented residuals agreed to better than
`4e-12`:

| device | unknowns | operator action | final residual | oracle ratio |
|---|---:|---:|---:|---:|
| CPU | 32,768 | 0.0114 s | 0.1101989565 | 1.0000 |
| CUDA | 32,768 | 2.717 s | 0.1101989565 | 1.0000 |

CUDA is not faster at this size because initialization and host transfer
dominate. This is a correctness comparison, not a GPU performance claim.

The larger CUDA run used `96^3 = 884,736` unknowns:

| operator action | initial residual | final residual | oracle ratio | theorem ratio |
|---:|---:|---:|---:|---:|
| 1.874 s | 12.6968 | 0.54447 | 1.0000 | 0.5261 |

This validates the sparse 3D operator-action path and small Schur embedding.
It is not yet a full Firedrake or MFEM solve, a continuum-error certificate,
or evidence that GPU execution is generally faster.

