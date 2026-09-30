#!/usr/bin/env bash
# Refresh _official/model/ from test_5shot/model/ so eval_official.py and
# eval_official.sh keep using the same architecture the original authors
# trained the .pth files against.
#
# Why we copy instead of importing from test_5shot/ directly:
#   test_5shot/model/ lives at the same repo-root level as the main repo's
#   model/, so `from model.CrackNex_matching import ...` is ambiguous
#   depending on sys.path order. We mirror the official files into
#   _official/model/ so the worker process can point sys.path at _official/
#   exclusively and never touch the main repo's model/.
#
# Run this before re-running eval_official.py if you ever edit
# test_5shot/model/CrackNex_matching.py or DecompNet.py.
set -euo pipefail

cd "$(dirname "$0")"

rm -rf _official/model
mkdir -p _official/model
cp test_5shot/model/CrackNex_matching.py _official/model/
cp test_5shot/model/DecompNet.py         _official/model/
cp test_5shot/model/resnet.py            _official/model/
cp -r test_5shot/model/backbone          _official/model/
touch _official/model/__init__.py

echo "Refreshed _official/model/:"
ls _official/model/
