"""OSLSM (Shaban et al., BMVC 2017) re-implemented in PyTorch.

Spec read off two sources on 2026-10-12, not from memory:
  * `baselines_src/OSLSM/os_semantic_segmentation/deploy_1shot.prototxt` (Caffe graph)
  * `baselines_src/OSLSM-Shaban-2017.pdf` sections 4 / 4.1 / 4.2 / 4.3

Role naming (easy to get backwards, the prototxt uses it consistently):
  first_*  = SUPPORT  (224x224, multiplied by its own label = paper's "Masking")
  second_* = QUERY    (FCN-32s branch, the image we have to segment)

Conditioning branch g_eta: masked support -> VGG16 -> fc8 (1000-d ImageNet
scores) -> fixed weight-hashing -> {w in R^4096, b in R}.  Segmentation branch
phi_zeta: query -> VGG16 conv1-5 -> fc6/fc7 as convolutions -> per-pixel
logistic regression  sigma(w^T F^mn + b)  -> bilinear upsample.

Both VGG16 bodies stay frozen (ImageNet init). The original paper fine-tunes
them, but at lr 1e-10 with a 0.1 multiplier on eta (section 4.3), and on this
GPU two trainable VGG16s need 3.09 GiB of weight+grad+momentum state alone
(measured, see v1.9 section 4), which leaves no room for activations on a
4 GB card. So this file reproduces the *mechanism* (a classifier produced by
one forward pass, zero per-class training) and the frozen-backbone deviation
is recorded in the results JSON rather than hidden.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import vgg16


def _hash_matrix(in_dim, out_dim, seed, density=0.1):
    """Fixed random projection a la Ranzato & Catanzaro, stored as a dense
    {-1, +1} matrix with ~density nonzero, scaled so that ||W x|| ~ ||x||.

    The authors' hashing weights ship only inside their caffemodel (README
    link is a personal Georgia Tech SharePoint); we cannot obtain them, so the
    matrix is regenerated here from `seed`. Recorded in the output JSON.
    """
    rng = np.random.RandomState(seed)
    mask = rng.rand(in_dim, out_dim) < density
    signs = np.where(rng.rand(in_dim, out_dim) < 0.5, -1.0, 1.0) * mask
    scale = 1.0 / np.sqrt(max(1, density * in_dim))
    return torch.from_numpy(signs * scale).float()


class ConditioningBranch(nn.Module):
    """masked support image -> 1000-d scores -> hashing -> (w, b)."""

    def __init__(self, pretrained=True, hash_seed=0, feature_dim=4096, n_classes=1000):
        super().__init__()
        body = vgg16(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = body.features
        self.avgpool = body.avgpool
        # classifier[0]=fc6, [3]=fc7, [6]=fc8; drop the dropouts (no-op in eval)
        self.fc6 = body.classifier[0]
        self.fc7 = body.classifier[3]
        self.fc8 = body.classifier[6]
        self.register_buffer('W', _hash_matrix(n_classes, feature_dim, hash_seed))
        self.register_buffer('b', _hash_matrix(n_classes, 1, hash_seed + 1))
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        h = self.avgpool(self.features(x)).flatten(1)
        scores = self.fc8(F.relu(self.fc7(F.relu(self.fc6(h)))))
        wb = scores @ torch.cat([self.W, self.b], dim=1)   # (B, 4097)
        return wb[:, :-1], wb[:, -1]


class SegmentationBranch(nn.Module):
    """FCN-32s (VGG16 + fc6/fc7 as convolutions), no prediction layer."""

    def __init__(self, pretrained=True, feature_dim=4096):
        super().__init__()
        body = vgg16(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = body.features
        self.fc6 = nn.Conv2d(512, feature_dim, kernel_size=7, padding=3)
        self.fc7 = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
        src = body.classifier.state_dict()
        self.fc6.weight.data.copy_(src['0.weight'].view(feature_dim, 512, 7, 7))
        self.fc6.bias.data.copy_(src['0.bias'])
        self.fc7.weight.data.copy_(src['3.weight'].view(feature_dim, feature_dim, 1, 1))
        self.fc7.bias.data.copy_(src['3.bias'])
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        p5 = self.features(x)
        return self.fc7(F.relu(self.fc6(p5)))


class OSLSM(nn.Module):
    HEAD = ('hash', 'ridge')

    def __init__(self, pretrained=True, hash_seed=0, support_size=224,
                 head='hash', ridge_lambda=0.1):
        super().__init__()
        if head not in self.HEAD:
            raise ValueError('head must be one of %s' % (self.HEAD,))
        self.cond = ConditioningBranch(pretrained, hash_seed)
        self.seg = SegmentationBranch(pretrained)
        self.support_size = support_size
        self.head = head
        self.ridge_lambda = ridge_lambda
        self.meta = {'hash_seed': hash_seed, 'pretrained': pretrained,
                     'support_size': support_size, 'head': head,
                     'ridge_lambda': ridge_lambda,
                     'frozen_backbones': True}

    def _mask_support(self, img, mask):
        """Paper 4.1: multiply the support image by its own label."""
        keep = (mask == 1).float()[:, None]
        s = img * keep
        n, c, h, w = s.shape
        if h != self.support_size or w != self.support_size:
            s = F.interpolate(s, (self.support_size, self.support_size),
                              mode='bilinear', align_corners=False)
        return s

    def _ridge_head(self, feats, mask):
        """Closed-form ridge (least-squares) fit on the query-resolution features
        of the *masked* support, targets = the support's own crack pixels.
        Our substitute for the unobtainable hashing weights: OSLSM learns
        {w, b} from the support too, just through a meta-trained hashing layer
        instead of a per-episode solve. X includes a bias column.
        NB: this is an L2 solve on 0/1 targets, not the paper's logistic
        classifier, and with 49 samples against 4097 unknowns the lambda term
        dominates -- both are reasons to measure this head, not assume it."""
        b, c, fh, fw = feats.shape
        n = fh * fw
        x = feats.permute(0, 2, 3, 1).reshape(b, n, c)
        x = torch.cat([x, torch.ones(b, n, 1, device=x.device)], dim=2)   # (B,N,C+1)
        # binarize BEFORE downsampling: raw crack masks carry 255 in the ignore
        # band, and without this the solve would regress those pixels to 255.
        y_bin = (mask == 1).float()[:, None]
        y = F.interpolate(y_bin, (fh, fw), mode='nearest')[:, 0]
        y = y.reshape(b, n, 1)
        lam = self.ridge_lambda
        eye = torch.eye(c + 1, device=x.device)[None]
        sol = torch.linalg.solve(x.transpose(1, 2) @ x + lam * n * eye,
                                 x.transpose(1, 2) @ y)                    # (B,C+1,1)
        return sol[:, :-1, 0], sol[:, -1, 0]

    @torch.no_grad()
    def forward(self, img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q):
        """CrackNex calling convention so the existing FewShot eval loop can
        drive this model unchanged. Returns [logits] with 2 channels
        (background, crack); the illumination branch (hiseq_*) is ignored,
        which is the point of the comparison."""
        feats_q = self.seg(img_q)

        scores = None
        for img_s, mask_s in zip(img_s_list, mask_s_list):
            if self.head == 'ridge':
                w, bias = self._ridge_head(self.seg(self._mask_support(img_s, mask_s)), mask_s)
            else:
                w, bias = self.cond(self._mask_support(img_s, mask_s))
            s = (feats_q * w[:, :, None, None]).sum(1, keepdim=True) + bias[:, None, None, None]
            s = torch.sigmoid(s)
            scores = s if scores is None else scores + s
        scores = scores / len(img_s_list)

        up = F.interpolate(scores, img_q.shape[-2:], mode='bilinear', align_corners=False)
        crack = up.clamp(1e-6, 1 - 1e-6)
        logits = torch.cat([torch.log1p(-crack), torch.log(crack)], dim=1)
        return [logits]
