from dataset.transform import crop, hflip, normalize
from dataset.fewshot import center_crop_pil

import numpy as np
import os
from PIL import Image
import random
import torch
from torch.utils.data import Dataset


class CrackSupervised(Dataset):
    """Fully-supervised image/mask pairs.

    Deliberately mirrors FewShot's preprocessing so that any mIoU difference is
    attributable to the model, not to the pipeline:

      train : random crop to `size` + random hflip + ImageNet normalisation
      val   : deterministic center-crop / center-pad to `eval_resize`, same
              mask binarisation rule (crack class -> 1, other valid labels -> 0,
              255 kept as ignore), same normalisation constants.

    `filter_valid` reproduces FewShot._filter_ids (drop images without the crack
    class, and images whose only crack objects are smaller than 2*32*32 pixels).
    Turned on for val so the evaluation set is the same set of images the
    few-shot grid reports on; left off for train so the supervised models see
    every labelled image.
    """

    def __init__(self, root, size, mode, crack_class=1, eval_resize=None,
                 filter_valid=False):
        super(CrackSupervised, self).__init__()
        self.size = size
        self.mode = mode
        self.cls = crack_class
        self.eval_resize = eval_resize
        self.img_path = os.path.join(root, 'JPEGImages')
        self.mask_path = os.path.join(root, 'SegmentationClass')
        self.id_path = os.path.join(root, 'ImageSets')

        with open(os.path.join(self.id_path, '%s.txt' % mode), 'r') as f:
            self.ids = f.read().splitlines()

        if filter_valid:
            self.ids = [i for i in self.ids if self._has_valid_crack(i)]

    def _read(self, id_):
        img = Image.open(os.path.join(self.img_path, id_ + '.jpg')).convert('RGB')
        mask = Image.fromarray(np.array(Image.open(os.path.join(self.mask_path, id_ + '.png'))))
        return img, mask

    def _has_valid_crack(self, id_):
        mask = np.array(self._read(id_)[1])
        if self.cls not in np.unique(mask):
            return False
        return np.sum(mask == self.cls) >= 2 * 32 * 32

    def _binarise(self, mask):
        # Same rule as FewShot.__getitem__ lines 133-134, applied after
        # normalize() has turned the PIL mask into a long tensor.
        mask[mask != self.cls] = 0
        return mask

    def __getitem__(self, item):
        if self.mode == 'train':
            id_ = random.choice(self.ids)
        else:
            id_ = self.ids[item]

        img, mask = self._read(id_)

        if self.mode == 'train':
            img, mask = crop(img, mask, self.size)
            img, mask = hflip(img, mask)
        elif self.eval_resize is not None:
            img, mask = center_crop_pil(img, mask, self.eval_resize)

        img, _, mask = normalize(img, mask)
        mask = self._binarise(mask)
        return img, mask, id_

    def __len__(self):
        if self.mode == 'train':
            return self.size_iters if hasattr(self, 'size_iters') else len(self.ids)
        return len(self.ids)

    def set_iters(self, n):
        """Episodic-length control for the train split (mirrors FewShot's
        `episode` argument so both pipelines can be iterated the same number
        of times per snapshot)."""
        self.size_iters = n
