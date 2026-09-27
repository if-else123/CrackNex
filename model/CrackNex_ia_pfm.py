"""IA-PFM variant of CrackNex.

New module (does NOT modify CrackNex_ablation.py).

Motivation
----------
PFM's `weights_FP` is `[B, 1024, 1, 1]` and is broadcast to every pixel.
So the same fusion ratio applies uniformly across the whole query image,
even when illumination varies spatially. IA-PFM learns a spatial map from
the raw query RGB (which still carries illumination — `hiseq_q` has
illumination *removed* by ImageOps.equalize, so conditioning PFM on
`hiseq_q` would mean conditioning on what was already taken out) and
modulates the PFM-fused query features per pixel.

Gate: Conv(3→32, stride=4) → BN → ReLU → Conv(32→64, stride=2) → BN →
ReLU → Conv(64→1024, 1) → Sigmoid. Two strided convs take a
256×256 query to a 32×32 gate map (same resolution as `feature_q`),
so no interpolation is needed at apply time.

Application: `feature_q * (1 + gate)`, matching the `(1 + weights_FP)`
convention already used inside PFM.

Variant naming
--------------
Variant G = use_decomp=True, use_aspp=True, use_pfm=True, use_ssp=True,
ia_pfm=True. All other flags identical to variant D, so G vs D isolates
the IA gate's contribution.

Design choice
-------------
Clean subclass with an explicit `forward` override. The base `forward`
is kept intact. When `ia_pfm=False`, this class delegates *entirely* to
`super().forward()` so the two code paths cannot silently drift.
"""
import model.CrackNex_ablation as base_ablation

import torch
import torch.nn.functional as F
from torch import nn


class IAFusionGate(nn.Module):
    """Predict a per-pixel, per-channel gate from the raw query RGB.

    Input:  [B, 3, H, W]  (img_q, still has illumination)
    Output: [B, C, H', W']  where (H', W') is provided at call time.

    The two strided convs downsample a 256-crop query by 8x (to 32x32).
    The output is then interpolated to match feature_q's actual spatial
    size, because `aspp_block` (when use_aspp=True) upsampled feature_q
    from 32x32 up to 64x64 (the low-level reference-feature resolution).
    IA-PFM is defined as a refinement of the full D path (ASPP on), so
    without this interpolation the gate would be 2x too coarse.
    """

    def __init__(self, out_channels=1024):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=4, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, img_q, target_hw=None):
        g = self.conv(img_q)
        if target_hw is not None and g.shape[-2:] != tuple(target_hw):
            g = F.interpolate(g, size=tuple(target_hw),
                              mode='bilinear', align_corners=True)
        return g


class CrackNex_IA_PFM(base_ablation.CrackNex):
    def __init__(self, backbone, use_decomp=True, use_aspp=True,
                 use_pfm=True, use_ssp=True, ia_pfm=True):
        super().__init__(backbone, use_decomp=use_decomp,
                         use_aspp=use_aspp, use_pfm=use_pfm,
                         use_ssp=use_ssp)
        self.ia_pfm = ia_pfm
        # Gate only exists when PFM is on and (for safety) decomp is on,
        # because IA-PFM is defined as a refinement of the full PFM path.
        if ia_pfm and use_pfm and use_decomp:
            self.ia_gate = IAFusionGate(out_channels=1024)
        else:
            self.ia_gate = None

    def forward(self, img_s_list, hiseq_s_list, mask_s_list,
                img_q, hiseq_q, mask_q):
        # Zero-drift path: when IA-PFM is off, this is bit-identical to
        # the base model (same modules, same code path, same numerics).
        if self.ia_gate is None:
            return super().forward(
                img_s_list, hiseq_s_list, mask_s_list,
                img_q, hiseq_q, mask_q,
            )

        h, w = img_q.shape[-2:]

        # ---- DecompNet on query (only if use_decomp) ----
        if self.use_decomp:
            reflectance_q = self.DecompNet(img_q)

        # ---- Support branch (identical to base) ----
        feature_s_list = []
        feature_s_ref_list = []
        for k in range(len(img_s_list)):
            with torch.no_grad():
                if self.use_decomp:
                    reflectance_s = self.DecompNet(img_s_list[k])
                    s_0_ref = self.ref_layer0(reflectance_s)
                    s_0_ref = self.ref_layer1(s_0_ref)
                    s_0_lowlevel = s_0_ref

                s_0 = self.rgb_layer0(img_s_list[k])
                s_0_hiseq = self.rgb_layer0(hiseq_s_list[k])
                s_0 = self.rgb_layer1(s_0)
                s_0_hiseq = self.rgb_layer1(s_0_hiseq)

            s_0 = self.rgb_layer2(torch.cat([s_0, s_0_hiseq], dim=1))
            s_0 = self.rgb_layer3(s_0)

            if self.use_decomp:
                s_0_ref = self.ref_layer2(s_0_ref)
                s_0_ref = self.ref_layer3(s_0_ref)

            if self.use_aspp:
                s_0 = self.aspp_block(s_0, s_0_lowlevel)

            feature_s_list.append(s_0)
            if self.use_decomp:
                feature_s_ref_list.append(s_0_ref)
            del s_0, s_0_hiseq
            if self.use_decomp:
                del s_0_ref, s_0_lowlevel

        # ---- Query branch (identical to base) ----
        with torch.no_grad():
            q_0 = self.rgb_layer0(img_q)
            q_0_hiseq = self.rgb_layer0(hiseq_q)
            q_0 = self.rgb_layer1(q_0)
            q_0_hiseq = self.rgb_layer1(q_0_hiseq)

            if self.use_decomp:
                q_0_ref = self.ref_layer0(reflectance_q)
                q_0_ref = self.ref_layer1(q_0_ref)
                q_0_lowlevel = q_0_ref

        q_0 = self.rgb_layer2(torch.cat([q_0, q_0_hiseq], dim=1))
        feature_q = self.rgb_layer3(q_0)

        if self.use_aspp:
            feature_q = self.aspp_block(feature_q, q_0_lowlevel)

        # ---- Per-sample masked pooling (identical to base) ----
        feature_fg_list = []
        feature_bg_list = []
        feature_ref_fg_list = []
        feature_ref_bg_list = []

        supp_out_ls = []
        supp_out_ref_ls = []
        for k in range(len(img_s_list)):
            feature_fg = self.masked_average_pooling(
                feature_s_list[k], (mask_s_list[k] == 1).float())[None, :]
            feature_bg = self.masked_average_pooling(
                feature_s_list[k], (mask_s_list[k] == 0).float())[None, :]
            feature_fg_list.append(feature_fg)
            feature_bg_list.append(feature_bg)

            if self.use_decomp:
                feature_ref_fg = self.masked_average_pooling(
                    feature_s_ref_list[k],
                    (mask_s_list[k] == 1).float())[None, :]
                feature_ref_bg = self.masked_average_pooling(
                    feature_s_ref_list[k],
                    (mask_s_list[k] == 0).float())[None, :]
                feature_ref_fg_list.append(feature_ref_fg)
                feature_ref_bg_list.append(feature_ref_bg)

            if self.training:
                supp_similarity_fg = F.cosine_similarity(
                    feature_s_list[k],
                    feature_fg.squeeze(0)[..., None, None], dim=1)
                supp_similarity_bg = F.cosine_similarity(
                    feature_s_list[k],
                    feature_bg.squeeze(0)[..., None, None], dim=1)
                supp_out = torch.cat(
                    (supp_similarity_bg[:, None, ...],
                     supp_similarity_fg[:, None, ...]), dim=1) * 10.0
                supp_out = F.interpolate(
                    supp_out, size=(h, w),
                    mode="bilinear", align_corners=True)
                supp_out_ls.append(supp_out)

                if self.use_decomp:
                    supp_similarity_ref_fg = F.cosine_similarity(
                        feature_s_ref_list[k],
                        feature_ref_fg.squeeze(0)[..., None, None], dim=1)
                    supp_similarity_ref_bg = F.cosine_similarity(
                        feature_s_ref_list[k],
                        feature_ref_bg.squeeze(0)[..., None, None], dim=1)
                    supp_out_ref = torch.cat(
                        (supp_similarity_ref_bg[:, None, ...],
                         supp_similarity_ref_fg[:, None, ...]),
                        dim=1) * 10.0
                    supp_out_ref = F.interpolate(
                        supp_out_ref, size=(h, w),
                        mode="bilinear", align_corners=True)
                    supp_out_ref_ls.append(supp_out_ref)

        # ---- Prototype averaging (identical to base) ----
        FP = torch.mean(torch.cat(feature_fg_list, dim=0), dim=0
                        ).unsqueeze(-1).unsqueeze(-1)
        BP = torch.mean(torch.cat(feature_bg_list, dim=0), dim=0
                        ).unsqueeze(-1).unsqueeze(-1)

        if self.use_decomp:
            ref_FP = torch.mean(torch.cat(feature_ref_fg_list, dim=0), dim=0
                                ).unsqueeze(-1).unsqueeze(-1)
            ref_BP = torch.mean(torch.cat(feature_ref_bg_list, dim=0), dim=0
                                ).unsqueeze(-1).unsqueeze(-1)

        # ---- Prototype fusion (identical to base PFM) ----
        if self.use_pfm and self.use_decomp:
            cate_FP = torch.cat((FP, ref_FP), dim=1)
            cate_BP = torch.cat((BP, ref_BP), dim=1)
            normalized_FP = self.z_score_norm(cate_FP)
            normalized_BP = self.z_score_norm(cate_BP)
            weights_FP = self.proj_weight_FP(normalized_FP)
            weights_BP = self.proj_weight_BP(normalized_BP)
            FP = torch.mul((1 + weights_FP), FP)
            feature_q = torch.mul((1 + weights_FP), feature_q)
            BP = torch.mul((1 + weights_BP), BP)
        elif self.use_decomp:
            FP = (FP + ref_FP) / 2.0
            BP = (BP + ref_BP) / 2.0

        # ---- IA-PFM insertion: modulate feature_q with a spatial gate ----
        # `img_q` still carries illumination (hiseq_q has it removed via
        # ImageOps.equalize), so the gate learns per-pixel illumination
        # correction instead of learning a global one. Applied as
        # `feature_q * (1 + gate)` to match the PFM (1 + w) convention.
        # feature_q has been upsampled by aspp_block from 32x32 to 64x64
        # (the low-level resolution), so the gate is interpolated to match.
        gate = self.ia_gate(img_q, target_hw=feature_q.shape[-2:])
        feature_q = feature_q * (1 + gate)

        # ---- Similarity + SSP (identical to base) ----
        out_0 = self.similarity_func(feature_q, FP, BP)

        if self.use_ssp:
            out_1, out_2 = self.SSP_module(feature_q, out_0, FP, BP)
        else:
            out_1 = out_0
            out_2 = out_0

        out_0 = F.interpolate(out_0, size=(h, w),
                              mode="bilinear", align_corners=True)
        out_1 = F.interpolate(out_1, size=(h, w),
                              mode="bilinear", align_corners=True)
        out_2 = F.interpolate(out_2, size=(h, w),
                              mode="bilinear", align_corners=True)

        out_ls = [out_2, out_1]

        if self.training:
            fg_q = self.masked_average_pooling(
                feature_q, (mask_q == 1).float())[None, :].squeeze(0)
            bg_q = self.masked_average_pooling(
                feature_q, (mask_q == 0).float())[None, :].squeeze(0)

            self_similarity_fg = F.cosine_similarity(
                feature_q, fg_q[..., None, None], dim=1)
            self_similarity_bg = F.cosine_similarity(
                feature_q, bg_q[..., None, None], dim=1)
            self_out = torch.cat(
                (self_similarity_bg[:, None, ...],
                 self_similarity_fg[:, None, ...]), dim=1) * 10.0
            self_out = F.interpolate(
                self_out, size=(h, w),
                mode="bilinear", align_corners=True)
            supp_out = torch.cat(supp_out_ls, 0)

            out_ls.append(self_out)
            out_ls.append(supp_out)

            if self.use_decomp and len(supp_out_ref_ls) > 0:
                supp_out_ref = torch.cat(supp_out_ref_ls, 0)
                out_ls.append(supp_out_ref)

        return out_ls
