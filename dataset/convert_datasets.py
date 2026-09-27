"""
Convert raw crack segmentation datasets to CrackNex-compatible format.

Target format:
  DatasetRoot/
    JPEGImages/        <id>.jpg
    SegmentationClass/ <id>.png
    ImageSets/
      train.txt        one ID per line, no extension
      val.txt          one ID per line, no extension

Mask encoding standard:
  0 = background
  1 = crack (foreground)
  255 = ignore (if applicable)
"""

import os
import random
import zipfile
from PIL import Image
import numpy as np


def convert_deepcrack(source_root, output_root, train_ratio=0.8, seed=42):
    """
    Convert DeepCrack dataset to CrackNex format.

    Source structure (after extracting DeepCrack.zip):
      source_root/dataset/DeepCrack_extracted/
        train_img/   (300 .jpg images)
        train_lab/   (300 .png masks)
        test_img/    (237 .jpg images)
        test_lab/    (237 .png masks)

    Mask encoding: 0=background, 255=crack
    """
    random.seed(seed)
    np.random.seed(seed)

    extract_dir = os.path.join(source_root, 'DeepCrack_raw', 'dataset', 'DeepCrack_extracted')
    output_dir = os.path.join(output_root, 'DeepCrack')

    # Create output directories
    for d in ['JPEGImages', 'SegmentationClass']:
        os.makedirs(os.path.join(output_dir, d), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'ImageSets'), exist_ok=True)

    # Collect all image-mask pairs
    pairs = []
    for split in ['train', 'test']:
        img_dir = os.path.join(extract_dir, split + '_img')
        lab_dir = os.path.join(extract_dir, split + '_lab')
        if not os.path.exists(img_dir) or not os.path.exists(lab_dir):
            continue
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        for img_file in img_files:
            base = os.path.splitext(img_file)[0]
            mask_file = base + '.png'
            if os.path.exists(os.path.join(lab_dir, mask_file)):
                pairs.append((
                    os.path.join(img_dir, img_file),
                    os.path.join(lab_dir, mask_file),
                    base
                ))

    print(f"DeepCrack: Found {len(pairs)} image-mask pairs")

    # Shuffle and split
    random.shuffle(pairs)
    n_total = len(pairs)
    n_train = int(n_total * train_ratio)

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    print(f"DeepCrack: Train={len(train_pairs)}, Val={len(val_pairs)}")

    # Convert function
    def convert_pair(img_path, mask_path, id_str, output_dir):
        # Copy image as jpg
        img = Image.open(img_path).convert('RGB')
        img.save(os.path.join(output_dir, 'JPEGImages', id_str + '.jpg'))

        # Process mask: 0=bg, 255=crack -> 0=bg, 1=crack
        mask = Image.open(mask_path).convert('L')
        mask_arr = np.array(mask, dtype=np.uint8)
        mask_arr[mask_arr == 255] = 1
        Image.fromarray(mask_arr).save(
            os.path.join(output_dir, 'SegmentationClass', id_str + '.png')
        )

    # Convert train set
    with open(os.path.join(output_dir, 'ImageSets', 'train.txt'), 'w') as f:
        for i, (img_p, mask_p, base) in enumerate(train_pairs):
            id_str = f"DC_{i:04d}"
            convert_pair(img_p, mask_p, id_str, output_dir)
            f.write(id_str + '\n')

    # Convert val set
    with open(os.path.join(output_dir, 'ImageSets', 'val.txt'), 'w') as f:
        for i, (img_p, mask_p, base) in enumerate(val_pairs):
            id_str = f"DC_{i + n_train:04d}"
            convert_pair(img_p, mask_p, id_str, output_dir)
            f.write(id_str + '\n')

    print(f"DeepCrack conversion complete! Output: {output_dir}")
    return output_dir


def convert_crackforest(source_root, output_root, train_ratio=0.8, seed=42):
    """
    Convert CrackForest dataset to CrackNex format.

    Source structure:
      source_root/
        images/   (118 .jpg images, 480x320)
        masks/    (118 .png masks)

    Mask encoding: 0=background, 255=crack
    """
    random.seed(seed)
    np.random.seed(seed)

    output_dir = os.path.join(output_root, 'CrackForest')

    # Create output directories
    for d in ['JPEGImages', 'SegmentationClass']:
        os.makedirs(os.path.join(output_dir, d), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'ImageSets'), exist_ok=True)

    # Collect image-mask pairs
    img_files = sorted([f for f in os.listdir(os.path.join(source_root, 'images'))
                        if f.endswith('.jpg')])
    mask_files = sorted([f for f in os.listdir(os.path.join(source_root, 'masks'))
                         if f.endswith('.png')])

    pairs = []
    for img_file, mask_file in zip(img_files, mask_files):
        pairs.append((
            os.path.join(source_root, 'images', img_file),
            os.path.join(source_root, 'masks', mask_file),
            os.path.splitext(img_file)[0]
        ))

    print(f"CrackForest: Found {len(pairs)} image-mask pairs")

    # Shuffle and split
    random.shuffle(pairs)
    n_total = len(pairs)
    n_train = int(n_total * train_ratio)

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    print(f"CrackForest: Train={len(train_pairs)}, Val={len(val_pairs)}")

    # Convert function
    def convert_pair(img_path, mask_path, id_str, output_dir):
        # Copy image as jpg
        img = Image.open(img_path).convert('RGB')
        img.save(os.path.join(output_dir, 'JPEGImages', id_str + '.jpg'))

        # Process mask: 0=bg, 255=crack -> 0=bg, 1=crack
        mask = Image.open(mask_path).convert('L')
        mask_arr = np.array(mask, dtype=np.uint8)
        mask_arr[mask_arr == 255] = 1
        Image.fromarray(mask_arr).save(
            os.path.join(output_dir, 'SegmentationClass', id_str + '.png')
        )

    # Convert train set
    with open(os.path.join(output_dir, 'ImageSets', 'train.txt'), 'w') as f:
        for i, (img_p, mask_p, base) in enumerate(train_pairs):
            id_str = f"CF_{i:03d}"
            convert_pair(img_p, mask_p, id_str, output_dir)
            f.write(id_str + '\n')

    # Convert val set
    with open(os.path.join(output_dir, 'ImageSets', 'val.txt'), 'w') as f:
        for i, (img_p, mask_p, base) in enumerate(val_pairs):
            id_str = f"CF_{i + n_train:03d}"
            convert_pair(img_p, mask_p, id_str, output_dir)
            f.write(id_str + '\n')

    print(f"CrackForest conversion complete! Output: {output_dir}")
    return output_dir


if __name__ == '__main__':
    import sys

    dataset_name = sys.argv[1] if len(sys.argv) > 1 else 'all'
    source_root = 'Datasets_CrackNex'
    output_root = 'Datasets_CrackNex'

    if dataset_name in ['all', 'deepcrack']:
        print("=" * 50)
        print("Converting DeepCrack...")
        print("=" * 50)
        convert_deepcrack(source_root, output_root)

    if dataset_name in ['all', 'crackforest']:
        print("\n" + "=" * 50)
        print("Converting CrackForest...")
        print("=" * 50)
        convert_crackforest(
            os.path.join(source_root, 'CrackForest_raw'),
            output_root
        )

    print("\n" + "=" * 50)
    print("All conversions complete!")
    print("=" * 50)
