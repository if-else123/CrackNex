# CrackNex ablation results

- git: cee0d74
- 9 weights evaluated

| Dataset | Tag | Weight | mIoU (mean ¡À std) |
|---|---|---|---|
| CrackForest | decomp_aspp_pfm | resnet50_1shot_69.41.pth | 69.51 ¡À 0.33 |
| CrackForest | decomp_aspp_pfm_ssp | resnet50_1shot_62.78.pth | 62.77 ¡À 0.32 |
| CrackForest | decomp_pfm_ssp | resnet50_1shot_63.68.pth | 63.45 ¡À 0.54 |
| CrackForest | decomp_ssp | resnet50_1shot_60.94.pth | 60.57 ¡À 0.27 |
| CrackForest | ssp | resnet50_1shot_64.28.pth | 64.07 ¡À 0.16 |
| DeepCrack | decomp_aspp_pfm | resnet50_1shot_80.66.pth | 80.77 ¡À 0.36 |
| DeepCrack | decomp_pfm_ssp | resnet50_1shot_79.86.pth | 79.94 ¡À 0.22 |
| DeepCrack | decomp_ssp | resnet50_1shot_79.54.pth | 79.38 ¡À 0.38 |
| DeepCrack | ssp | resnet50_1shot_80.15.pth | 80.11 ¡À 0.19 |
