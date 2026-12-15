# P1 summary: training shot x test shot

Cells are mean +/- population sd over the 5 evaluation episodes,
the same convention as the first paper. Delta rows use paired
differences at a fixed evaluation episode, which is valid because
episode sampling depends only on (dataset, k, eval seed); the 95%
interval is t(0.975,4)=2.776 on the 5 paired differences. k-vs-k
comparisons are not paired (different support draws) and use a
sample-SD Welch-Satterthwaite interval. With more than
than one training seed per arm, "pairing range" spans every
(s=1 seed, s=5 seed) pair.

## CrackForest, variant aspp_ssp

| train arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| s=1 seed0 | 73.42 ± 0.31 | 73.62 ± 0.08 | 73.67 ± 0.13 | 73.83 ± 0.06 | 73.95 ± 0.00 |
| s=1 seed1 | 73.16 ± 0.26 | 73.37 ± 0.15 | 73.44 ± 0.11 | 73.57 ± 0.05 | 73.67 ± 0.00 |
| s=1 seed2 | 73.16 ± 0.31 | 73.35 ± 0.17 | 73.35 ± 0.14 | 73.56 ± 0.04 | 73.68 ± 0.00 |
| s=5 seed0 | 72.95 ± 0.35 | 73.26 ± 0.13 | 73.14 ± 0.15 | 73.38 ± 0.07 | 73.44 ± 0.00 |
| s=5 seed1 | 72.74 ± 0.56 | 73.16 ± 0.13 | 73.03 ± 0.17 | 73.24 ± 0.06 | 73.33 ± 0.00 |
| s=5 seed2 | 72.88 ± 0.39 | 73.25 ± 0.08 | 73.24 ± 0.18 | 73.33 ± 0.07 | 73.38 ± 0.00 |

- k=1 sanity (s=1 seed0): measured 73.42, published 73.42 -> reproduces

| test k | Delta(s5-s1), seeds 0/0 | paired 95% CI | pairing means | sign stable |
|---|---|---|---|---|
| 1 | -0.68 .. -0.21 | [-0.67, -0.27] | -0.47 -0.68 -0.54 -0.21 -0.42 -0.28 -0.21 -0.42 -0.28 | yes |
| 2 | -0.46 .. -0.10 | [-0.49, -0.24] | -0.36 -0.46 -0.37 -0.12 -0.21 -0.12 -0.10 -0.19 -0.10 | yes |
| 3 | -0.64 .. -0.11 | [-0.58, -0.48] | -0.53 -0.64 -0.44 -0.30 -0.41 -0.20 -0.20 -0.31 -0.11 | yes |
| 5 | -0.59 .. -0.17 | [-0.54, -0.35] | -0.45 -0.59 -0.50 -0.19 -0.33 -0.25 -0.17 -0.32 -0.23 | yes |
| 10 | -0.62 .. -0.22 | [-0.51, -0.51] | -0.51 -0.62 -0.57 -0.22 -0.34 -0.29 -0.24 -0.35 -0.30 | yes |

- endpoint change k=10 minus k=1, s=1 seed0: 73.42 -> 73.95, diff +0.52, non-paired 95% CI [+0.09, +0.96]
- endpoint change k=10 minus k=1, s=1 seed1: 73.16 -> 73.67, diff +0.50, non-paired 95% CI [+0.13, +0.87]
- endpoint change k=10 minus k=1, s=1 seed2: 73.16 -> 73.68, diff +0.51, non-paired 95% CI [+0.08, +0.94]
- endpoint change k=10 minus k=1, s=5 seed0: 72.95 -> 73.44, diff +0.49, non-paired 95% CI [-0.00, +0.97]
- endpoint change k=10 minus k=1, s=5 seed1: 72.74 -> 73.33, diff +0.58, non-paired 95% CI [-0.20, +1.36]
- endpoint change k=10 minus k=1, s=5 seed2: 72.88 -> 73.38, diff +0.49, non-paired 95% CI [-0.05, +1.03]

## DeepCrack, variant aspp_ssp

| train arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| s=1 seed0 | 84.75 ± 0.36 | 85.30 ± 0.30 | 85.42 ± 0.15 | 85.58 ± 0.13 | 85.59 ± 0.07 |
| s=1 seed1 | 85.27 ± 0.20 | 85.62 ± 0.23 | 85.68 ± 0.09 | 85.78 ± 0.11 | 85.78 ± 0.04 |
| s=1 seed2 | 85.21 ± 0.28 | 85.69 ± 0.25 | 85.77 ± 0.11 | 85.90 ± 0.12 | 85.88 ± 0.05 |
| s=5 seed0 | 85.10 ± 0.31 | 85.75 ± 0.24 | 85.89 ± 0.16 | 86.04 ± 0.14 | 86.04 ± 0.07 |
| s=5 seed1 | 85.00 ± 0.42 | 85.75 ± 0.29 | 85.84 ± 0.19 | 86.04 ± 0.17 | 86.11 ± 0.07 |
| s=5 seed2 | 84.46 ± 0.41 | 85.21 ± 0.43 | 85.39 ± 0.22 | 85.69 ± 0.18 | 85.73 ± 0.10 |

- k=1 sanity (s=1 seed0): measured 84.75, published 84.75 -> reproduces

| test k | Delta(s5-s1), seeds 0/0 | paired 95% CI | pairing means | sign stable |
|---|---|---|---|---|
| 1 | -0.81 .. +0.36 | [+0.23, +0.48] | +0.36 +0.26 -0.29 -0.17 -0.27 -0.81 -0.11 -0.21 -0.75 | no |
| 2 | -0.47 .. +0.46 | [+0.34, +0.58] | +0.46 +0.45 -0.08 +0.13 +0.13 -0.41 +0.07 +0.06 -0.47 | no |
| 3 | -0.37 .. +0.47 | [+0.44, +0.51] | +0.47 +0.42 -0.03 +0.21 +0.16 -0.29 +0.13 +0.08 -0.37 | no |
| 5 | -0.21 .. +0.46 | [+0.40, +0.52] | +0.46 +0.46 +0.11 +0.26 +0.26 -0.09 +0.14 +0.14 -0.21 | no |
| 10 | -0.15 .. +0.51 | [+0.42, +0.48] | +0.45 +0.51 +0.14 +0.27 +0.33 -0.04 +0.16 +0.22 -0.15 | no |

- endpoint change k=10 minus k=1, s=1 seed0: 84.75 -> 85.59, diff +0.85, non-paired 95% CI [+0.36, +1.34]
- endpoint change k=10 minus k=1, s=1 seed1: 85.27 -> 85.78, diff +0.51, non-paired 95% CI [+0.23, +0.79]
- endpoint change k=10 minus k=1, s=1 seed2: 85.21 -> 85.88, diff +0.67, non-paired 95% CI [+0.28, +1.06]
- endpoint change k=10 minus k=1, s=5 seed0: 85.10 -> 86.04, diff +0.94, non-paired 95% CI [+0.51, +1.37]
- endpoint change k=10 minus k=1, s=5 seed1: 85.00 -> 86.11, diff +1.10, non-paired 95% CI [+0.53, +1.68]
- endpoint change k=10 minus k=1, s=5 seed2: 84.46 -> 85.73, diff +1.27, non-paired 95% CI [+0.71, +1.84]

## DeepCrack, variant decomp_aspp_pfm_ssp

| train arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| s=1 seed0 | 84.24 ± 0.23 | 84.52 ± 0.29 | 84.68 ± 0.15 | 84.76 ± 0.15 | 84.79 ± 0.07 |

- k=1 sanity (s=1 seed0): measured 84.24, published 84.24 -> reproduces

- endpoint change k=10 minus k=1, s=1 seed0: 84.24 -> 84.79, diff +0.56, non-paired 95% CI [+0.24, +0.88]

## DeepCrack, variant ssp

| train arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| s=1 seed0 | 81.30 ± 0.42 | 81.98 ± 0.31 | 82.12 ± 0.10 | 82.28 ± 0.13 | 82.26 ± 0.04 |
| s=5 seed0 | 80.44 ± 0.44 | 81.66 ± 0.31 | 81.90 ± 0.15 | 82.28 ± 0.18 | 82.42 ± 0.09 |

- k=1 sanity (s=1 seed0): measured 81.30, published 81.46 -> DEVIATES

| test k | Delta(s5-s1), seeds 0/0 | paired 95% CI | pairing means | sign stable |
|---|---|---|---|---|
| 1 | -0.86 | [-1.03, -0.69] | -0.86 | yes |
| 2 | -0.32 | [-0.40, -0.25] | -0.32 | yes |
| 3 | -0.22 | [-0.43, -0.01] | -0.22 | yes |
| 5 | -0.00 | [-0.08, +0.07] | -0.00 | yes |
| 10 | +0.16 | [+0.08, +0.23] | +0.16 | yes |

- endpoint change k=10 minus k=1, s=1 seed0: 81.30 -> 82.26, diff +0.96, non-paired 95% CI [+0.38, +1.54]
- endpoint change k=10 minus k=1, s=5 seed0: 80.44 -> 82.42, diff +1.98, non-paired 95% CI [+1.38, +2.58]

## LCSD, variant aspp_ssp

| train arm | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| s=1 seed0 | 56.40 ± 0.90 | 56.16 ± 1.09 | 56.36 ± 0.78 | 56.29 ± 0.39 | 55.99 ± 0.15 |
| s=1 seed1 | 59.82 ± 0.72 | 59.36 ± 0.89 | 59.31 ± 0.71 | 59.20 ± 0.36 | 58.80 ± 0.18 |
| s=1 seed2 | 58.68 ± 0.72 | 58.17 ± 1.00 | 58.39 ± 0.70 | 58.34 ± 0.36 | 57.95 ± 0.14 |
| s=5 seed0 | 58.18 ± 0.83 | 57.83 ± 1.08 | 58.00 ± 0.71 | 57.90 ± 0.36 | 57.51 ± 0.16 |
| s=5 seed1 | 57.68 ± 0.73 | 57.70 ± 1.16 | 58.01 ± 0.88 | 58.02 ± 0.37 | 57.73 ± 0.23 |
| s=5 seed2 | 57.05 ± 0.70 | 56.63 ± 1.02 | 56.56 ± 0.74 | 56.39 ± 0.28 | 56.19 ± 0.19 |

- k=1 sanity (s=1 seed0): measured 56.40, published 56.40 -> reproduces

| test k | Delta(s5-s1), seeds 0/0 | paired 95% CI | pairing means | sign stable |
|---|---|---|---|---|
| 1 | -2.78 .. +1.78 | [+1.50, +2.06] | +1.78 +1.28 +0.65 -1.64 -2.15 -2.78 -0.50 -1.00 -1.63 | no |
| 2 | -2.73 .. +1.67 | [+1.50, +1.83] | +1.67 +1.54 +0.47 -1.53 -1.66 -2.73 -0.34 -0.47 -1.54 | no |
| 3 | -2.75 .. +1.65 | [+1.48, +1.79] | +1.63 +1.65 +0.20 -1.32 -1.30 -2.75 -0.40 -0.38 -1.84 | no |
| 5 | -2.80 .. +1.73 | [+1.50, +1.71] | +1.61 +1.73 +0.10 -1.30 -1.18 -2.80 -0.45 -0.32 -1.95 | no |
| 10 | -2.61 .. +1.73 | [+1.39, +1.65] | +1.52 +1.73 +0.20 -1.29 -1.07 -2.61 -0.44 -0.23 -1.76 | no |

- endpoint change k=10 minus k=1, s=1 seed0: 56.40 -> 55.99, diff -0.41, non-paired 95% CI [-1.65, +0.83]
- endpoint change k=10 minus k=1, s=1 seed1: 59.82 -> 58.80, diff -1.02, non-paired 95% CI [-2.02, -0.03]
- endpoint change k=10 minus k=1, s=1 seed2: 58.68 -> 57.95, diff -0.72, non-paired 95% CI [-1.71, +0.26]
- endpoint change k=10 minus k=1, s=5 seed0: 58.18 -> 57.51, diff -0.67, non-paired 95% CI [-1.80, +0.47]
- endpoint change k=10 minus k=1, s=5 seed1: 57.68 -> 57.73, diff +0.05, non-paired 95% CI [-0.95, +1.04]
- endpoint change k=10 minus k=1, s=5 seed2: 57.05 -> 56.19, diff -0.86, non-paired 95% CI [-1.82, +0.11]

## Sources

- CrackForest variant=aspp_ssp s=1 seed=0 k=1: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 k=2: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 k=3: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 k=5: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 k=10: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=1 k=1: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 k=2: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 k=3: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 k=5: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 k=10: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=2 k=1: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 k=2: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 k=3: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 k=5: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 k=10: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=5 seed=0 k=1: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 k=2: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 k=3: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 k=5: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 k=10: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=1 k=1: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 k=2: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 k=3: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 k=5: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 k=10: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=2 k=1: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 k=2: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 k=3: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 k=5: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 k=10: paper2/results/p1/SV_CrackForest_H_s5_seed2
- DeepCrack variant=aspp_ssp s=1 seed=0 k=1: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 k=2: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 k=3: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 k=5: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 k=10: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=1 k=1: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 k=2: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 k=3: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 k=5: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 k=10: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=2 k=1: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 k=2: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 k=3: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 k=5: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 k=10: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=5 seed=0 k=1: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 k=2: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 k=3: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 k=5: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 k=10: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=1 k=1: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 k=2: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 k=3: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 k=5: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 k=10: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=2 k=1: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 k=2: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 k=3: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 k=5: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 k=10: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 k=1: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 k=2: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 k=3: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 k=5: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 k=10: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=ssp s=1 seed=0 k=1: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 k=2: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 k=3: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 k=5: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 k=10: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=5 seed=0 k=1: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 k=2: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 k=3: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 k=5: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 k=10: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- LCSD variant=aspp_ssp s=1 seed=0 k=1: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 k=2: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 k=3: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 k=5: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 k=10: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=1 k=1: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 k=2: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 k=3: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 k=5: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 k=10: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=2 k=1: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 k=2: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 k=3: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 k=5: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 k=10: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=5 seed=0 k=1: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 k=2: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 k=3: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 k=5: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 k=10: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=1 k=1: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 k=2: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 k=3: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 k=5: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 k=10: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=2 k=1: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 k=2: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 k=3: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 k=5: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 k=10: paper2/results/p1/SV_LCSD_H_s5_seed2
