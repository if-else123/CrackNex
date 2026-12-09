import sys
sys.argv = [
    'train.py',
    '--dataset', 'DeepCrack',
    '--data-root', './Datasets_CrackNex/DeepCrack',
    '--backbone', 'resnet50',
    '--shot', '1',
    '--episode', '3',
    '--snapshot', '200',
    '--n-class', '1',
    '--crop-size', '320',
    '--skip-eval'
]
print('argv set, importing...', flush=True)
from train import main
print('imported, calling main...', flush=True)
main()
print('done', flush=True)
