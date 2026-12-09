# Seed-variance comparison: training shot s x test shot k

Delta = s=5 minus s=1 at the same test k. Columns s1/s5 list the
individual training seeds. Delta range = min..max over all
(s=1 seed, s=5 seed) pairings; no pairing is treated as matched.
Sections are split by variant because two variants of the same
dataset share the same (shot, seed) key, and by draw count because
the LCSD 20-draw extension re-measures some cells of the 5-draw
grid.

## CrackForest, variant aspp_ssp, 5 support draws

| k | s1.seed0 | s1.seed1 | s1.seed2 | s5.seed0 | s5.seed1 | s5.seed2 | s1 mean | s1 sd | s5 mean | s5 sd | Delta(mean) | Delta range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 73.42 | 73.16 | 73.16 | 72.95 | 72.74 | 72.88 | 73.25 | 0.122 | 72.86 | 0.088 | -0.39 | -0.68 .. -0.21 |
| 2 | 73.62 | 73.37 | 73.35 | 73.26 | 73.16 | 73.25 | 73.45 | 0.121 | 73.22 | 0.044 | -0.23 | -0.46 .. -0.10 |
| 3 | 73.67 | 73.44 | 73.35 | 73.14 | 73.03 | 73.24 | 73.49 | 0.137 | 73.14 | 0.083 | -0.35 | -0.64 .. -0.11 |
| 5 | 73.83 | 73.57 | 73.56 | 73.38 | 73.24 | 73.33 | 73.65 | 0.125 | 73.32 | 0.058 | -0.34 | -0.59 .. -0.17 |
| 10 | 73.95 | 73.67 | 73.68 | 73.44 | 73.33 | 73.38 | 73.76 | 0.130 | 73.38 | 0.046 | -0.38 | -0.62 .. -0.22 |

## DeepCrack, variant aspp_ssp, 5 support draws

| k | s1.seed0 | s1.seed1 | s1.seed2 | s5.seed0 | s5.seed1 | s5.seed2 | s1 mean | s1 sd | s5 mean | s5 sd | Delta(mean) | Delta range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 84.75 | 85.27 | 85.21 | 85.10 | 85.00 | 84.46 | 85.08 | 0.234 | 84.86 | 0.283 | -0.22 | -0.81 .. +0.36 |
| 2 | 85.30 | 85.62 | 85.69 | 85.75 | 85.75 | 85.21 | 85.54 | 0.171 | 85.57 | 0.254 | +0.04 | -0.47 .. +0.46 |
| 3 | 85.42 | 85.68 | 85.77 | 85.89 | 85.84 | 85.39 | 85.62 | 0.147 | 85.71 | 0.225 | +0.09 | -0.37 .. +0.47 |
| 5 | 85.58 | 85.78 | 85.90 | 86.04 | 86.04 | 85.69 | 85.75 | 0.132 | 85.92 | 0.164 | +0.17 | -0.21 .. +0.46 |
| 10 | 85.59 | 85.78 | 85.88 | 86.04 | 86.11 | 85.73 | 85.75 | 0.119 | 85.96 | 0.163 | +0.21 | -0.15 .. +0.51 |

## DeepCrack, variant ssp, 5 support draws

| k | s1.seed0 | s5.seed0 | s1 mean | s1 sd | s5 mean | s5 sd | Delta(mean) | Delta range |
|---|---|---|---|---|---|---|---|---|
| 1 | 81.30 | 80.44 | 81.30 | n/a | 80.44 | n/a | -0.86 | -0.86 .. -0.86 |
| 2 | 81.98 | 81.66 | 81.98 | n/a | 81.66 | n/a | -0.32 | -0.32 .. -0.32 |
| 3 | 82.12 | 81.90 | 82.12 | n/a | 81.90 | n/a | -0.22 | -0.22 .. -0.22 |
| 5 | 82.28 | 82.28 | 82.28 | n/a | 82.28 | n/a | -0.00 | -0.00 .. -0.00 |
| 10 | 82.26 | 82.42 | 82.26 | n/a | 82.42 | n/a | +0.16 | +0.16 .. +0.16 |

## LCSD, variant aspp_ssp, 5 support draws

| k | s1.seed0 | s1.seed1 | s1.seed2 | s5.seed0 | s5.seed1 | s5.seed2 | s1 mean | s1 sd | s5 mean | s5 sd | Delta(mean) | Delta range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 56.40 | 59.82 | 58.68 | 58.18 | 57.68 | 57.05 | 58.30 | 1.423 | 57.64 | 0.464 | -0.66 | -2.78 .. +1.78 |
| 2 | 56.16 | 59.36 | 58.17 | 57.83 | 57.70 | 56.63 | 57.90 | 1.320 | 57.39 | 0.537 | -0.51 | -2.73 .. +1.67 |
| 3 | 56.36 | 59.31 | 58.39 | 58.00 | 58.01 | 56.56 | 58.02 | 1.233 | 57.52 | 0.682 | -0.50 | -2.75 .. +1.65 |
| 5 | 56.29 | 59.20 | 58.34 | 57.90 | 58.02 | 56.39 | 57.94 | 1.221 | 57.44 | 0.740 | -0.51 | -2.80 .. +1.73 |
| 10 | 55.99 | 58.80 | 57.95 | 57.51 | 57.73 | 56.19 | 57.58 | 1.175 | 57.14 | 0.679 | -0.44 | -2.61 .. +1.73 |

## LCSD, variant aspp_ssp, 20 support draws

| k | s1.seed0 | s5.seed0 | s1 mean | s1 sd | s5 mean | s5 sd | Delta(mean) | Delta range |
|---|---|---|---|---|---|---|---|---|
| 1 | 57.13 | 58.90 | 57.13 | n/a | 58.90 | n/a | +1.77 | +1.77 .. +1.77 |
| 5 | 56.32 | 57.89 | 56.32 | n/a | 57.89 | n/a | +1.57 | +1.57 .. +1.57 |
| 10 | 56.12 | 57.62 | 56.12 | n/a | 57.62 | n/a | +1.50 | +1.50 .. +1.50 |

Sources:

- CrackForest variant=aspp_ssp s=1 seed=0 draws=5 k=1: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 draws=5 k=2: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 draws=5 k=3: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 draws=5 k=5: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=0 draws=5 k=10: paper2/results/p0/CrackForest/H_shot1
- CrackForest variant=aspp_ssp s=1 seed=1 draws=5 k=1: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 draws=5 k=2: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 draws=5 k=3: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 draws=5 k=5: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=1 draws=5 k=10: paper2/results/p1/SV_CrackForest_H_s1_seed1
- CrackForest variant=aspp_ssp s=1 seed=2 draws=5 k=1: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 draws=5 k=2: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 draws=5 k=3: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 draws=5 k=5: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=1 seed=2 draws=5 k=10: paper2/results/p1/SV_CrackForest_H_s1_seed2
- CrackForest variant=aspp_ssp s=5 seed=0 draws=5 k=1: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 draws=5 k=2: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 draws=5 k=3: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 draws=5 k=5: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=0 draws=5 k=10: paper2/results/p1/P1_CrackForest_H_s5_seed0
- CrackForest variant=aspp_ssp s=5 seed=1 draws=5 k=1: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 draws=5 k=2: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 draws=5 k=3: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 draws=5 k=5: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=1 draws=5 k=10: paper2/results/p1/SV_CrackForest_H_s5_seed1
- CrackForest variant=aspp_ssp s=5 seed=2 draws=5 k=1: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 draws=5 k=2: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 draws=5 k=3: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 draws=5 k=5: paper2/results/p1/SV_CrackForest_H_s5_seed2
- CrackForest variant=aspp_ssp s=5 seed=2 draws=5 k=10: paper2/results/p1/SV_CrackForest_H_s5_seed2
- DeepCrack variant=aspp_ssp s=1 seed=0 draws=5 k=1: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 draws=5 k=2: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 draws=5 k=3: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 draws=5 k=5: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=0 draws=5 k=10: paper2/results/p0/DeepCrack/H_shot1
- DeepCrack variant=aspp_ssp s=1 seed=1 draws=5 k=1: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 draws=5 k=2: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 draws=5 k=3: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 draws=5 k=5: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=1 draws=5 k=10: paper2/results/p1/SV_DeepCrack_H_s1_seed1
- DeepCrack variant=aspp_ssp s=1 seed=2 draws=5 k=1: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 draws=5 k=2: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 draws=5 k=3: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 draws=5 k=5: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=1 seed=2 draws=5 k=10: paper2/results/p1/SV_DeepCrack_H_s1_seed2
- DeepCrack variant=aspp_ssp s=5 seed=0 draws=5 k=1: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 draws=5 k=2: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 draws=5 k=3: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 draws=5 k=5: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=0 draws=5 k=10: paper2/results/p0/DeepCrack/H_shot5
- DeepCrack variant=aspp_ssp s=5 seed=1 draws=5 k=1: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 draws=5 k=2: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 draws=5 k=3: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 draws=5 k=5: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=1 draws=5 k=10: paper2/results/p1/SV_DeepCrack_H_s5_seed1
- DeepCrack variant=aspp_ssp s=5 seed=2 draws=5 k=1: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 draws=5 k=2: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 draws=5 k=3: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 draws=5 k=5: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=aspp_ssp s=5 seed=2 draws=5 k=10: paper2/results/p1/SV_DeepCrack_H_s5_seed2
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 draws=5 k=1: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 draws=5 k=2: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 draws=5 k=3: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 draws=5 k=5: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=decomp_aspp_pfm_ssp s=1 seed=0 draws=5 k=10: paper2/results/p1/EVAL_DeepCrack_D_s1
- DeepCrack variant=ssp s=1 seed=0 draws=5 k=1: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 draws=5 k=2: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 draws=5 k=3: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 draws=5 k=5: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=1 seed=0 draws=5 k=10: paper2/results/p1/EVAL_DeepCrack_A_s1
- DeepCrack variant=ssp s=5 seed=0 draws=5 k=1: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 draws=5 k=2: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 draws=5 k=3: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 draws=5 k=5: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- DeepCrack variant=ssp s=5 seed=0 draws=5 k=10: paper2/results/p1/P1_DeepCrack_A_s5_seed0
- LCSD variant=aspp_ssp s=1 seed=0 draws=5 k=1: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 draws=5 k=2: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 draws=5 k=3: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 draws=5 k=5: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 draws=5 k=10: paper2/results/p1/EVAL_LCSD_H_s1
- LCSD variant=aspp_ssp s=1 seed=0 draws=20 k=1: paper2/results/p1/EVAL_LCSD_H_s1_ep20
- LCSD variant=aspp_ssp s=1 seed=0 draws=20 k=5: paper2/results/p1/EVAL_LCSD_H_s1_ep20
- LCSD variant=aspp_ssp s=1 seed=0 draws=20 k=10: paper2/results/p1/EVAL_LCSD_H_s1_ep20
- LCSD variant=aspp_ssp s=1 seed=1 draws=5 k=1: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 draws=5 k=2: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 draws=5 k=3: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 draws=5 k=5: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=1 draws=5 k=10: paper2/results/p1/SV_LCSD_H_s1_seed1
- LCSD variant=aspp_ssp s=1 seed=2 draws=5 k=1: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 draws=5 k=2: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 draws=5 k=3: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 draws=5 k=5: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=1 seed=2 draws=5 k=10: paper2/results/p1/SV_LCSD_H_s1_seed2
- LCSD variant=aspp_ssp s=5 seed=0 draws=5 k=1: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 draws=5 k=2: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 draws=5 k=3: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 draws=5 k=5: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 draws=5 k=10: paper2/results/p1/P1_LCSD_H_s5_seed0
- LCSD variant=aspp_ssp s=5 seed=0 draws=20 k=1: paper2/results/p1/P1_LCSD_H_s5_seed0_ep20
- LCSD variant=aspp_ssp s=5 seed=0 draws=20 k=5: paper2/results/p1/P1_LCSD_H_s5_seed0_ep20
- LCSD variant=aspp_ssp s=5 seed=0 draws=20 k=10: paper2/results/p1/P1_LCSD_H_s5_seed0_ep20
- LCSD variant=aspp_ssp s=5 seed=1 draws=5 k=1: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 draws=5 k=2: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 draws=5 k=3: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 draws=5 k=5: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=1 draws=5 k=10: paper2/results/p1/SV_LCSD_H_s5_seed1
- LCSD variant=aspp_ssp s=5 seed=2 draws=5 k=1: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 draws=5 k=2: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 draws=5 k=3: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 draws=5 k=5: paper2/results/p1/SV_LCSD_H_s5_seed2
- LCSD variant=aspp_ssp s=5 seed=2 draws=5 k=10: paper2/results/p1/SV_LCSD_H_s5_seed2
