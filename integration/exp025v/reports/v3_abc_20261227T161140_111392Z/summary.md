# EXP-025V3 · ABC

Supervised 0.824 h. Plan `a2d8befdfa75074b1d49ff8e9fe0be5b746f66f8613ce6f25593f7da21d9198e`.

**reject**. Qualified deployments · none

512-row group × 28, order 1 · bf16 12.270 ms · cutlass 18.257 ms · cutlass_dot 11.971 ms · fast 35.304 ms · native 16.310 ms · triton 15.577 ms · triton_dot 17.317 ms
512-row group × 28, order 2 · bf16 12.270 ms · cutlass 18.252 ms · cutlass_dot 11.922 ms · fast 35.304 ms · native 16.357 ms · triton 12.698 ms · triton_dot 9.286 ms

## Order 1

| Arm | Wall s | vs BF16 | vs W8A16 | vs Triton | Saved GiB | Peak / reserved GiB | Fixed tok/s | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| bf16 | 195.086 | 1.00000 | 1.03464 | — | 0.0000 | 20.940 / 23.758 | 24.81 | True |
| fast | 201.843 | 0.96652 | 1.00000 | — | 1.2715 | 19.668 / 23.057 | 21.16 | True |
| rtn_triton | 197.940 | 0.98558 | 1.01972 | — | 1.3104 | 19.629 / 23.232 | 20.06 | True |
| rtn_cutlass | 196.835 | 0.99111 | 1.02544 | 1.00561 | 1.3104 | 19.629 / 23.232 | 18.72 | True |

## Order 2

| Arm | Wall s | vs BF16 | vs W8A16 | vs Triton | Saved GiB | Peak / reserved GiB | Fixed tok/s | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| rtn_cutlass | 197.464 | 0.99057 | 1.01885 | 0.99924 | 1.3104 | 19.629 / 23.232 | 18.85 | True |
| rtn_triton | 197.314 | 0.99132 | 1.01962 | — | 1.3104 | 19.629 / 23.232 | 20.35 | True |
| fast | 201.186 | 0.97224 | 1.00000 | — | 1.2715 | 19.668 / 23.057 | 21.12 | True |
| bf16 | 195.601 | 1.00000 | 1.02855 | — | 0.0000 | 20.940 / 23.758 | 25.36 | True |

## Quality

No development decision. Unscored.

Ten timing requests per arm per order. No training decision or held-out confirmation.
