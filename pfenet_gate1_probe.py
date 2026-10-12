"""PFENet Gate 1: does it fit on this 4 GB card at our crop, and does it take our
shapes at all?

Training-free by design -- this builds the architecture, runs one real
forward+backward+SGD step on dummy tensors, and reports peak memory. It produces
no accuracy number and must not be quoted as a baseline result.

Why the input size is 257 and not 256: model/PFENet.py:180 asserts
(H-1) % 8 == 0, which 256 fails. The probe *measures* that instead of trusting
my reading of the line, then runs at 257 (the nearest legal size).

Why pretrained=False here: their model/resnet.py:203 reads
./initmodel/resnet50_v2.pth, which we do not have, and memory footprint does not
depend on weight values. A real run needs the cached torchvision ResNet-50
symlinked to that path (keys verified separately, not assumed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm2d, CrossEntropyLoss


def load_pfenet(root):
    """Import their PFENet without letting our own model/ package shadow theirs."""
    for mod in [m for m in sys.modules if m == 'model' or m.startswith('model.')]:
        del sys.modules[mod]
    sys.path.insert(0, root)
    cwd = os.getcwd()
    os.chdir(root)                     # their code opens './initmodel/...' relatively
    try:
        from model.PFENet import PFENet
    finally:
        os.chdir(cwd)
    path = getattr(sys.modules['model'], '__path__', ['?'])
    if root not in os.path.abspath(str(path[0])):
        raise RuntimeError('package collision: model resolves to %s' % (path,))
    return PFENet, os.path.abspath(str(path[0]))


def build(PFENet, shot):
    """Frozen-backbone configuration, copied from their own train.py:100-112
    (layer0..layer4 all get requires_grad=False and the optimizer only receives
    the fusion/decoder heads). Their feature extractions additionally run under
    torch.no_grad(). Probing the unfrozen variant would overstate the memory."""
    model = PFENet(layers=50, classes=2, zoom_factor=8,
                   criterion=CrossEntropyLoss(ignore_index=255),
                   BatchNorm=BatchNorm2d, pretrained=False, sync_bn=False,
                   shot=shot, ppm_scales=[60, 30, 15, 8], vgg=False).cuda()
    for name in ('layer0', 'layer1', 'layer2', 'layer3', 'layer4'):
        for p in getattr(model, name).parameters():
            p.requires_grad = False
    return model


def dummy(size, batch, shot, device='cuda'):
    x = torch.randn(batch, 3, size, size, device=device)
    s_x = torch.randn(batch, shot, 3, size, size, device=device)
    s_y = torch.zeros(batch, shot, size, size, device=device)
    # a crack-like stroke so the masked GAP has a nonzero support area
    s_y[:, :, size // 3: size // 3 + 3, :] = 1
    y = torch.zeros(batch, size, size, dtype=torch.long, device=device)
    y[:, size // 3: size // 3 + 3, :] = 1
    y[:, :4, :] = 255                      # ignore band, as in CrackNex masks
    return x, s_x, s_y, y


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def probe(PFENet, size, batch, shot):
    model = build(PFENet, shot)
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=0.001, momentum=0.9, weight_decay=5e-4)
    x, s_x, s_y, y = dummy(size, batch, shot)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 2 ** 30
    t0 = time.time()
    _, main_loss, aux_loss = model(x, s_x, s_y, y)
    (main_loss + 0.2 * aux_loss).backward()
    opt.step()
    torch.cuda.synchronize()
    first_iter = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_res = torch.cuda.max_memory_reserved() / 2 ** 30

    # timing is noisy on the first call (cuDNN autotune), so time 3 more
    times = []
    for _ in range(3):
        t1 = time.time()
        _, ml, al = model(x, s_x, s_y, y)
        (ml + 0.2 * al).backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        times.append(time.time() - t1)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model, opt
    torch.cuda.empty_cache()
    return dict(size=size, batch=batch, shot=shot,
                params_trainable_M=round(trainable / 1e6, 2),
                weights_MiB=round(base * 1024, 1),
                peak_allocated_GiB=round(peak_alloc, 3),
                peak_reserved_GiB=round(peak_res, 3),
                first_iter_s=round(first_iter, 3),
                steady_iter_s=round(sum(times) / len(times), 3))


def main():
    p = argparse.ArgumentParser(description='PFENet memory/shape gate')
    p.add_argument('--pfenet-root', type=str,
                   default='../../02-期刊/baselines_src/PFENet')
    p.add_argument('--out', type=str,
                   default='outdir/baselines/_pfenet_gate1.json')
    p.add_argument('--sizes', type=str, default='256,257',
                   help='sizes to attempt; illegal ones are recorded as errors, '
                        'not silently skipped')
    p.add_argument('--batches', type=str, default='1,4')
    p.add_argument('--shot', type=int, default=1)
    args = p.parse_args()

    root = os.path.abspath(args.pfenet_root)
    PFENet, resolves = load_pfenet(root)
    print('imported PFENet from %s' % resolves)

    report = {'git': git_hash(), 'command': ' '.join(sys.argv),
              'pfenet_root': root, 'model_pkg': resolves,
              'backbone': 'ResNet-50 layer0-4 frozen, copied from their '
                          'train.py:100-112; only the fusion/decoder heads are '
                          'trainable (params_trainable_M reports that set)',
              'weights': 'pretrained=False (random init): footprint is '
                        'weight-value independent, and their loader wants '
                        './initmodel/resnet50_v2.pth which we do not have',
              'gpu': torch.cuda.get_device_name(0),
              'gpu_total_GiB': round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2),
              'note': 'shape/memory gate only -- no accuracy number is produced '
                      'or implied here',
              'probes': [], 'errors': []}

    for size in [int(s) for s in args.sizes.split(',')]:
        for batch in [int(s) for s in args.batches.split(',')]:
            try:
                r = probe(PFENet, size, batch, args.shot)
                report['probes'].append(r)
                print(json.dumps(r))
            except Exception as e:
                # AssertionError carries an empty message, so str(e).splitlines()
                # is [] -- index it safely or one illegal size kills the whole run.
                msg = (str(e).strip() or type(e).__name__).splitlines()[0][:200]
                err = 'size=%d batch=%d -> %s' % (size, batch, msg)
                report['errors'].append(err)
                print('FAIL ' + err)
                torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print('\nwrote %s' % args.out)


if __name__ == '__main__':
    main()
