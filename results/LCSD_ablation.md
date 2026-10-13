# CrackNex ablation results

- git: a3dbd0d
- 5 weights evaluated

| Dataset | Tag | Weight | mIoU (mean ¡À std) |
|---|---|---|---|
| LCSD | A_prime | resnet50_1shot_baseline_final.pth | 63.76 ¡À 1.09 |
| LCSD | aspp_ssp | resnet50_1shot_aspp_ssp_final.pth | 56.40 ¡À 0.90 |
| LCSD | decomp_aspp_pfm | resnet50_1shot_decomp_aspp_pfm_final.pth | 59.34 ¡À 1.61 |
| LCSD | decomp_aspp_pfm_ssp | resnet50_1shot_decomp_aspp_pfm_ssp_final.pth | 61.40 ¡À 0.86 |
| LCSD | ssp | resnet50_1shot_ssp_final.pth | 64.91 ¡À 1.20 |
