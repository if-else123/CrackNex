# P0-A sweep (H 1-shot 6k weight, zero retraining)

| dataset | k | mIoU | std | n | жд vs k=1 | жд/std | first-support==k=1 |
|---|---|---|---|---|---|---|---|
| DeepCrack | 1 | 84.75 | 0.36 | 5 | +0.00 | 0.00 | - |
| DeepCrack | 2 | 85.30 | 0.30 | 5 | +0.55 | 1.85 | 0.02 |
| DeepCrack | 3 | 85.42 | 0.15 | 5 | +0.67 | 4.59 | 0.02 |
| DeepCrack | 5 | 85.58 | 0.13 | 5 | +0.83 | 6.46 | 0.02 |
| DeepCrack | 10 | 85.59 | 0.07 | 5 | +0.85 | 12.81 | 0.02 |
| CrackForest | 1 | 73.42 | 0.31 | 5 | +0.00 | 0.00 | - |
| CrackForest | 2 | 73.62 | 0.08 | 5 | +0.20 | 2.49 | 0.25 |
| CrackForest | 3 | 73.67 | 0.13 | 5 | +0.25 | 1.91 | 0.18 |
| CrackForest | 5 | 73.83 | 0.06 | 5 | +0.41 | 7.24 | 0.15 |
| CrackForest | 10 | 73.95 | 0.00 | 5 | +0.52 | - | 0.20 |
