"""Diagnose IA-PFM gate behavior on G trained weights.

Load G (decomp_aspp_pfm_ssp_ia) checkpoints, run forward on the val set,
dump per-channel gate statistics (mean, std, min, max, per-pixel std).

Three outcomes → three different follow-ups:
  1. gate ≈ const ≈ 0 → cosine invariance killed the gradient → mechanism dead
  2. gate has spatial structure but narrow channel range → wrong magnitude,
     try injecting earlier
  3. gate has structure AND magnitude → mechanism working, −0.09pp is real
"""
import os
import sys
import torch
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader
from dataset.fewshot import FewShot
from model.CrackNex_ia_pfm import CrackNex_IA_PFM
from util.utils import set_seed

torch.backends.cudnn.deterministic = True
torch.manual_seed(0)


def dump_gate_stats(ds_name, weight_path, data_root, num_samples=50):
    print(f'\n=== {ds_name} ===')
    print(f'weight: {weight_path}')

    # Load model
    model = CrackNex_IA_PFM(
        'resnet50',
        use_decomp=True,
        use_aspp=True,
        use_pfm=True,
        use_ssp=True,
        ia_pfm=True,
    )
    state = torch.load(weight_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state)
    model.cuda().eval()

    val_eps = {'LCSD': 41, 'llCrackSeg9k': 1486, 'DeepCrack': 108, 'CrackForest': 24}[ds_name]
    testset = FewShot(data_root, None, 'val', 1, val_eps, n_class=1, eval_resize=256)
    loader = DataLoader(testset, batch_size=1, shuffle=False,
                        pin_memory=True, num_workers=0, drop_last=False)

    gate_means = []
    gate_stds = []
    gate_mins = []
    gate_maxs = []
    per_channel_spatial_var = []
    per_channel_range = []

    for idx, batch in enumerate(loader):
        if idx >= num_samples:
            break
        (img_s_list, hiseq_s_list, mask_s_list,
         img_q, hiseq_q, mask_q, cls, _, id_q) = batch
        img_q = img_q.cuda()
        with torch.no_grad():
            gate = model.ia_gate(img_q, target_hw=None)
        B, C, H, W = gate.shape
        # per-sample per-channel mean/std (across H,W)
        ch_mean = gate.mean(dim=(2, 3))  # [B, C]
        ch_std = gate.std(dim=(2, 3))
        # per-image min/max across all channels and spatial dims
        ch_min = gate.flatten(1).amin(dim=1)  # [B]
        ch_max = gate.flatten(1).amax(dim=1)
        # per-channel spatial variance, averaged over channels and batch
        ch_spatial_var = gate.var(dim=(2, 3)).mean().item()
        # per-channel range (max - min across H,W per channel), then mean over channels and batch
        ch_range = (gate.amax(dim=(2, 3)) - gate.amin(dim=(2, 3))).mean().item()

        gate_means.append(ch_mean[0].cpu().numpy())
        gate_stds.append(ch_std[0].cpu().numpy())
        gate_mins.append(ch_min[0].item())
        gate_maxs.append(ch_max[0].item())
        per_channel_spatial_var.append(ch_spatial_var)
        per_channel_range.append(ch_range)

    gate_means = np.stack(gate_means)  # [N, C]
    gate_stds = np.stack(gate_stds)

    print(f'sampled {len(gate_means)} query images, gate shape [B, {gate_means.shape[1]}, {H}, {W}]')
    print(f'  overall gate mean:       {gate_means.mean():.6f}')
    print(f'  overall gate std:        {gate_means.std():.6f}')
    print(f'  overall gate min:        {gate_means.min():.6f}')
    print(f'  overall gate max:        {gate_means.max():.6f}')
    print(f'  per-channel std of mean: {gate_stds.mean():.6f}  (how much each channel varies across pixels)')
    print(f'  across-channel mean std: {gate_means.std(axis=0).mean():.6f}  (how much channel i differs across images)')
    print(f'  per-channel spatial var: {np.mean(per_channel_spatial_var):.8f}')
    print(f'  per-channel spatial rng: {np.mean(per_channel_range):.6f}')
    print(f'  per-image gate min:      mean={np.mean(gate_mins):.4f}')
    print(f'  per-image gate max:      mean={np.mean(gate_maxs):.4f}')

    # Per-channel summary (top-5 by range, bottom-5 by range)
    ch_means_across_images = gate_means.mean(axis=0)
    ch_stds_across_images = gate_means.std(axis=0)
    ch_ranges = np.array(per_channel_range)
    print(f'\n  channel mean across images: mean={ch_means_across_images.mean():.6f}, std={ch_stds_across_images.mean():.6f}')
    print(f'  per-channel spatial range  (mean over images): {ch_ranges.mean():.6f}')

    return {
        'gate_mean_overall': float(gate_means.mean()),
        'gate_std_overall': float(gate_means.std()),
        'per_channel_std_mean': float(gate_stds.mean()),
        'per_channel_spatial_var': float(np.mean(per_channel_spatial_var)),
        'per_channel_spatial_range': float(ch_ranges.mean()),
        'num_samples': len(gate_means),
    }


def main():
    print('=' * 70)
    print('IA-PFM gate diagnostic on G trained weights')
    print('=' * 70)

    results = {}
    for ds_name, weight in [
        ('DeepCrack', 'outdir/ablation_6k/DeepCrack/decomp_aspp_pfm_ssp_ia/seed0/resnet50_1shot_decomp_aspp_pfm_ssp_ia_final.pth'),
        ('CrackForest', 'outdir/ablation_6k/CrackForest/decomp_aspp_pfm_ssp_ia/seed0/resnet50_1shot_decomp_aspp_pfm_ssp_ia_final.pth'),
    ]:
        if not os.path.exists(weight):
            print(f'MISSING weight: {weight}')
            continue
        results[ds_name] = dump_gate_stats(
            ds_name, weight, f'./Datasets_CrackNex/{ds_name}', num_samples=50,
        )

    print('\n=== Diagnostic verdict ===')
    for ds, r in results.items():
        if r['gate_std_overall'] < 1e-3 and r['per_channel_spatial_range'] < 1e-3:
            print('  %s: DEAD — gate ~ 0 constant. Cosine killed the gradient.' % ds)
        elif r['per_channel_spatial_range'] < 0.02:
            print('  %s: NARROW — gate has structure but small magnitude. Wrong injection point?' % ds)
        else:
            print('  %s: ACTIVE — gate has structure AND magnitude. -0.09pp is a real "no gain".' % ds)

    print('\nFull stats:')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
