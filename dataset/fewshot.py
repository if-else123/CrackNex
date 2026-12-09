from dataset.transform import crop, hflip, normalize

from collections import defaultdict
import numpy as np
import os
from PIL import Image, ImageOps
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def center_crop_pil(img, mask, size):
    """Deterministic center crop, used only at eval time.

    Pad to at least `size` on the small axis (fill 0 for image, fill 255 for
    mask so crop never sees class=0 as background), then center-crop to size×size.
    Avoids the random.randint in `crop()` so identical (img, seed) → identical crop.
    """
    w, h = img.size
    padw = size - w if w < size else 0
    padh = size - h if h < size else 0
    if padw > 0 or padh > 0:
        left = padw // 2
        top = padh // 2
        img = ImageOps.expand(img, border=(left, top, padw - left, padh - top), fill=0)
        mask = ImageOps.expand(mask, border=(left, top, padw - left, padh - top), fill=255)
    w, h = img.size
    x = (w - size) // 2
    y = (h - size) // 2
    return img.crop((x, y, x + size, y + size)), mask.crop((x, y, x + size, y + size))


class FewShot(Dataset):
	"""
	FewShot generates support-query pairs in an episodic manner,
	intended for meta-training and meta-testing paradigm.
	"""

	def __init__(self, root, size, mode, shot, episode, n_class=2, fold=0,
	             eval_resize=None, eval_pad_value=255, apply_filter=True):
		super(FewShot, self).__init__()
		self.size = size
		self.mode = mode
		self.fold = fold
		self.shot = shot
		self.episode = episode
		self.n_class = n_class
		self.apply_filter = apply_filter
		# Eval-side resizing: when set (positive int), both train and val inputs are
		# center-cropped (or center-padded) to this square size *before* normalization.
		# This decouples eval resolution from the train-time crop size so that
		# eval on a 4 GB GPU stays within memory even when the model was trained
		# at crop 400 and the val image is 384×544.
		# Default: None → legacy behaviour (train: random crop to self.size; val: no crop).
		self.eval_resize = eval_resize
		self.eval_pad_value = eval_pad_value

		self.img_path = os.path.join(root, 'JPEGImages')
		self.mask_path = os.path.join(root, 'SegmentationClass')
		self.id_path = os.path.join(root, 'ImageSets')

		# class 1: crack; for multi-class: class 2: additional crack type
		interval = self.n_class // 2
		if self.n_class == 1:
			self.classes = {1}
		elif self.mode == 'train':
			# base classes = all classes - novel classes
			self.classes = set(range(interval * self.fold + 1, interval * (self.fold + 1) + 1))
		else:
			# novel classes
			self.classes = set(range(1, self.n_class + 1)) - set(range(interval * self.fold + 1, interval * (self.fold + 1) + 1))

		# the image ids must be stored in 'train.txt' and 'val.txt'
		with open(os.path.join(self.id_path, '%s.txt' % mode), 'r') as f:
			self.ids = f.read().splitlines()

		if self.apply_filter:
			self._filter_ids()  # P10 unfiltered arm sets apply_filter=False
		self.cls_to_ids = self._map_cls_to_cls()

	def __getitem__(self, item):
		# the sampling strategy is based on the description in OSLSM paper

		# query id, image, mask
		if self.mode == 'train':
			id_q = random.choice(self.ids)
		else:
			id_q = self.ids[item]
		img_q = Image.open(os.path.join(self.img_path, id_q + ".jpg")).convert('RGB')
		mask_q = Image.fromarray(np.array(Image.open(os.path.join(self.mask_path, id_q + ".png"))))
		# target class
		cls = random.choice(sorted(set(np.unique(mask_q)) & self.classes))

		# support ids, images and masks
		id_s_list, img_s_list, hiseq_s_list, mask_s_list = [], [], [], []
		while True:
			id_s = random.choice(sorted(set(self.cls_to_ids[cls]) - {id_q} - set(id_s_list)))
			img_s = Image.open(os.path.join(self.img_path, id_s + ".jpg")).convert('RGB')
			mask_s = Image.fromarray(np.array(Image.open(os.path.join(self.mask_path, id_s + ".png"))))

			# small objects in support images are filtered following PFENet
			if np.sum(np.array(mask_s) == cls) < 2 * 32 * 32:
				continue

			id_s_list.append(id_s)
			img_s_list.append(img_s)
			mask_s_list.append(mask_s)
			if len(id_s_list) == self.shot:
				break

		if self.mode == 'train':
			img_q, mask_q = crop(img_q, mask_q, self.size)
			img_q, mask_q = hflip(img_q, mask_q)
			for k in range(self.shot):
				img_s_list[k], mask_s_list[k] = crop(img_s_list[k], mask_s_list[k], self.size)
				img_s_list[k], mask_s_list[k] = hflip(img_s_list[k], mask_s_list[k])

		elif self.eval_resize is not None:
			# Deterministic eval-time resize. Center-crop / center-pad both query
			# and support images to `eval_resize` × `eval_resize`. This keeps the
			# eval forward pass bounded (matters on 4 GB GPUs with DeepCrack val
			# images at 384×544) while staying reproducible across runs.
			img_q, mask_q = center_crop_pil(img_q, mask_q, self.eval_resize)
			for k in range(self.shot):
				img_s_list[k], mask_s_list[k] = center_crop_pil(img_s_list[k], mask_s_list[k], self.eval_resize)

		img_q, hiseq_q, mask_q = normalize(img_q, mask_q)

		for k in range(self.shot):
			img_s_list[k], hiseq_s, mask_s_list[k] = normalize(img_s_list[k], mask_s_list[k])
			hiseq_s_list.append(hiseq_s)

		# filter out irrelevant classes by setting them as background
		mask_q[(mask_q != cls) & (mask_q != 255)] = 0
		mask_q[mask_q == cls] = 1
		for k in range(self.shot):
			mask_s_list[k][(mask_s_list[k] != cls) & (mask_s_list[k] != 255)] = 0
			mask_s_list[k][mask_s_list[k] == cls] = 1

		return img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, id_s_list, id_q

	def __len__(self):
		if self.mode == 'train':
			return self.episode
		else:
			return len(self.ids)

	# remove images that do not contain any valid classes
	# and remove images whose valid objects are all small (according to PFENet)
	def _filter_ids(self):
		for i in range(len(self.ids) - 1, -1, -1):
			mask = Image.fromarray(np.array(Image.open(os.path.join(self.mask_path, self.ids[i] + '.png'))))
			classes = set(np.unique(mask)) & self.classes
			if not classes:
				del self.ids[i]
				continue

			# remove images whose valid objects are all small (according to PFENet)
			exist_large_objects = False
			for cls in classes:
				if np.sum(np.array(mask) == cls) >= 2 * 32 * 32:
					exist_large_objects = True
					break
			if not exist_large_objects:
				del self.ids[i]

	# map each valid class to a list of image ids
	def _map_cls_to_cls(self):
		cls_to_ids = defaultdict(list)
		for id_ in self.ids:
			mask = np.array(Image.open(os.path.join(self.mask_path, id_ + ".png")))
			valid_classes = set(np.unique(mask)) & self.classes
			for cls in valid_classes:
				cls_to_ids[cls].append(id_)
		return cls_to_ids
