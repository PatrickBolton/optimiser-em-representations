#!/usr/bin/env bash
# Prepare a rented GPU machine (RunPod, official PyTorch template). Run on that machine, in the repo folder:
#     bash scripts/setup_pod.sh [hours]
# It asks RunPod to stop the machine after [hours] (default 2) in case we forget, installs the pinned
# libraries and downloads the datasets. It needs no API key: judging runs on your own computer.
set -euo pipefail
HOURS="${1:-2}"

if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  # Two spellings: the command changed between versions of runpodctl.
  nohup bash -c "sleep ${HOURS}h; runpodctl pod stop $RUNPOD_POD_ID || runpodctl stop pod $RUNPOD_POD_ID" > /tmp/auto_stop.log 2>&1 &
  echo "Safety timer started: this machine should stop itself in ${HOURS} h. Still check the website."
else
  echo "WARNING: no safety timer (runpodctl not found). Stop the machine yourself on the website."
fi

nvidia-smi --query-gpu=name,memory.total --format=csv
export PIP_BREAK_SYSTEM_PACKAGES=1  # the whole machine is temporary, so installing system-wide is fine
python -m pip install -q -r requirements.txt
python - <<'PY'
import torch, transformers, peft
assert torch.cuda.is_available(), "torch cannot see the GPU"
major, minor = map(int, torch.__version__.split(".")[:2])
assert (major, minor) >= (2, 6), f"torch {torch.__version__} is too old: choose a newer PyTorch template"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
PY
python -m src.data --data-dir data
echo "SETUP FINISHED"
