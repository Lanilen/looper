#!/bin/bash
# looper's venv on perseus (ROCm, the R9700s), from nothing; safe to run again. No GPU is opened.
# torch 2.15.0+rocm7.14: the build that trains on these cards (expert predictors, partitioned-moe). The rest matches
# Kallista's ~/venvs/loop (transformers 5.24.1, flash-linear-attention 0.6.0 = the Triton DeltaNet kernels).
set -euo pipefail
V=${LOOPER_VENV:-$HOME/venvs/loop}
export PIP_DISABLE_PIP_VERSION_CHECK=1
[ -x $V/bin/python ] || python3 -m venv $V
$V/bin/pip install -q -U pip
$V/bin/pip install -q torch==2.15.0+rocm7.14 --index-url https://download.pytorch.org/whl/rocm7.14
$V/bin/pip install -q transformers==5.24.1 safetensors einops flash-linear-attention==0.6.0 pyarrow
$V/bin/pip freeze > $V/freeze.txt
grep -i "^torch=\|^transformers=\|^flash-linear\|^fla-core\|^triton" $V/freeze.txt
