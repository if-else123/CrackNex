python -W ignore test.py \
  --dataset LCSD --data-root ./Datasets_CrackNex/LCSD \
  --backbone resnet101 --shot 1 --path ./pretrained/LCSD_resnet101_1shot_66.10.pth

# python -W ignore test.py \
#   --dataset LCSD --data-root /Your/path/to/dataset \
#   --backbone resnet101 --shot 1 --path /Your/path/to/checkpoint
