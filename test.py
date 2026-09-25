from dataset.fewshot import FewShot
from model.CrackNex_matching import CrackNex
from util.utils import count_params, set_seed, mIOU

import argparse
import glob
import json
import os
import subprocess
import sys
import torch
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from PIL import Image


def parse_args():
	parser = argparse.ArgumentParser(description='Mining Latent Classes for Few-shot Segmentation')
	# basic arguments
	parser.add_argument('--data-root',
		type=str,
		required=True,
		help='root path of training dataset')
	parser.add_argument('--dataset',
		type=str,
		default='llCrackSeg9k',
		choices=['llCrackSeg9k', 'LCSD', 'DeepCrack', 'CrackForest', 'CHCrack5K'],
		help='training dataset')
	parser.add_argument('--backbone',
		type=str,
		choices=['resnet50', 'resnet101'],
		default='resnet50',
		help='backbone of semantic segmentation model')

	# few-shot training arguments
	parser.add_argument('--shot',
		type=int,
		default=1,
		help='number of support pairs')
	parser.add_argument('--seed',
		type=int,
		default=0,
		help='random seed to generate tesing samples')
	parser.add_argument('--n-class',
		type=int,
		default=None,
		help='number of crack classes (1=binary, 2=LCSD-style). Auto-inferred if not set.')
	parser.add_argument('--path',
		type=str,
		help='chekpoint path')
	parser.add_argument('--savepath',
		type=str,
		default='./logs/',
		help='results saving path')

	args = parser.parse_args()
	return args


def evaluate(model, dataloader, args, save_dir=None):
	tbar = tqdm(dataloader)

	num_classes = 3
	metric = mIOU(num_classes)
	per_seed_records = []

	for i, (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q) in enumerate(tbar):
		img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
		for k in range(len(img_s_list)):
			img_s_list[k], hiseq_s_list[k], mask_s_list[k] = img_s_list[k].cuda(), hiseq_s_list[k].cuda(), mask_s_list[k].cuda()
		cls = cls[0].item()

		with torch.no_grad():
			out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
		pred = torch.argmax(out_ls[0], dim=1)

		pred[pred == 1] = cls
		mask_q[mask_q == 1] = cls

		if save_dir is not None:
			os.makedirs(save_dir, exist_ok=True)
			result = pred.squeeze(0).cpu().numpy().copy()
			result[result == 2] = 255
			im = Image.fromarray(np.uint8(result))
			im.save(os.path.join(save_dir, os.path.splitext(os.path.basename(id_q[0]))[0] + '_pred.png'))

		metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())

		tbar.set_description("Testing mIOU: %.2f" % (metric.evaluate() * 100.0))

	return metric.evaluate() * 100.0

def main():
	args = parse_args()
	print('\n' + str(args))

	save_path = 'outdir/models/%s' % (args.dataset)
	os.makedirs(save_path, exist_ok=True)

	# Infer number of classes
	n_class_map = {
		'LCSD': 2,
		'llCrackSeg9k': 2,
		'DeepCrack': 1,
		'CrackForest': 1,
		'CHCrack5K': 1,
	}
	n_class = args.n_class if args.n_class is not None else n_class_map.get(args.dataset, 1)

	val_episodes_map = {
		'LCSD': 41,
		'llCrackSeg9k': 1486,
		'DeepCrack': 108,
		'CrackForest': 24,
		'CHCrack5K': 501,
	}
	val_episodes = val_episodes_map.get(args.dataset, 100)

	testset = FewShot(args.data_root, None, 'val',
		args.shot, val_episodes, n_class=n_class)
	testloader = DataLoader(testset, batch_size=1, shuffle=False,
		pin_memory=True, num_workers=4, drop_last=False)

	model = CrackNex(args.backbone)
	checkpoint_path = args.path

	print('Evaluating model:', checkpoint_path)

	checkpoint = torch.load(checkpoint_path, weights_only=False)
	if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
		model_state = checkpoint['model_state_dict']
		print('Loaded resume checkpoint (epoch=%d, best_mIOU=%.2f)' % (checkpoint.get('epoch', 0), checkpoint.get('previous_best', 0)))
	else:
		model_state = checkpoint
	model.load_state_dict(model_state)

	print('\nParams: %.1fM' % count_params(model))

	best_model = DataParallel(model).cuda()
	model.eval()

	# Per-seed JSON output goes under args.savepath, keyed by weight basename
	results_root = args.savepath.rstrip('/')
	os.makedirs(results_root, exist_ok=True)

	print('\nEvaluating on 5 seeds.....')
	per_seed_miou = []
	for seed in range(5):
		print('\nRun %i:' % (seed + 1))
		set_seed(args.seed + seed)

		seed_save_dir = os.path.join(results_root, 'seed%d' % seed) if seed == 0 else None
		miou = evaluate(best_model, testloader, args, save_dir=seed_save_dir)
		per_seed_miou.append(miou)

		seed_json = os.path.join(results_root, 'seed%d.json' % seed)
		with open(seed_json, 'w') as f:
			json.dump({
				'weight': checkpoint_path,
				'seed': seed,
				'miou': round(miou, 4),
			}, f, indent=2)

	total_miou = sum(per_seed_miou) / len(per_seed_miou)
	std_miou = float(np.std(per_seed_miou))

	summary = {
		'weight': checkpoint_path,
		'dataset': args.dataset,
		'backbone': args.backbone,
		'shot': args.shot,
		'seeds': list(range(5)),
		'per_seed_miou': [round(x, 4) for x in per_seed_miou],
		'mean_miou': round(total_miou, 4),
		'std_miou': round(std_miou, 4),
		'command': ' '.join(sys.argv),
	}
	summary_path = os.path.join(results_root, 'summary.json')
	with open(summary_path, 'w') as f:
		json.dump(summary, f, indent=2)
	print('Wrote %s' % summary_path)

	print('\n' + '*' * 32)
	print('Averaged mIOU on 5 seeds: %.2f ± %.2f' % (total_miou, std_miou))
	print('*' * 32 + '\n')


if __name__ == '__main__':
	main()
