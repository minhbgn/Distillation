# EXP-025V3 · DE

Supervised 1.047 h. Plan `42238ea84c56d08d74a8450997ebac0c8d6d6776200fe0038e6a9db81adcc952`.

**reject**. Qualified deployments · none


## Order 1

| Arm | Wall s | vs BF16 | vs W8A16 | vs Triton | Saved GiB | Peak / reserved GiB | Fixed tok/s | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| bf16 | 192.240 | 1.00000 | 1.01946 | — | 0.0000 | 20.940 / 24.539 | 28.47 | True |
| fast | 195.981 | 0.98091 | 1.00000 | — | 1.2715 | 19.668 / 22.568 | 23.13 | True |
| sq_triton | 191.021 | 1.00638 | 1.02596 | — | 1.3104 | 19.629 / 22.666 | 23.54 | True |
| sq_cutlass | 191.565 | 1.00352 | 1.02305 | 0.99716 | 1.3104 | 19.629 / 22.666 | 23.00 | True |
| llmc_cutlass | 190.755 | 1.00778 | 1.02739 | — | 1.3104 | 19.629 / 22.666 | 23.96 | True |

## Order 2

| Arm | Wall s | vs BF16 | vs W8A16 | vs Triton | Saved GiB | Peak / reserved GiB | Fixed tok/s | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| llmc_cutlass | 190.006 | 1.01799 | 1.02713 | — | 1.3104 | 19.629 / 22.666 | 24.01 | True |
| sq_cutlass | 192.051 | 1.00715 | 1.01619 | 0.99487 | 1.3104 | 19.629 / 22.666 | 23.16 | True |
| sq_triton | 191.067 | 1.01233 | 1.02143 | — | 1.3104 | 19.629 / 22.666 | 23.39 | True |
| fast | 195.161 | 0.99110 | 1.00000 | — | 1.2715 | 19.668 / 22.568 | 23.28 | True |
| bf16 | 193.423 | 1.00000 | 1.00898 | — | 0.0000 | 20.940 / 24.539 | 27.80 | True |

## Quality

No development decision. Unscored.

Ten timing requests per arm per order. No training decision or held-out confirmation.
