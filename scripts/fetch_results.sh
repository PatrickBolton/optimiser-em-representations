#!/usr/bin/env bash
# Copy results from a rented machine to this computer, without the large files (adapter weights and
# resume snapshots stay on the network volume). Run on your own computer, in the repo folder:
#     bash scripts/fetch_results.sh root@IP PORT [remote folder]
# Safe to run again: it copies only what is new or changed, and deletes nothing.
set -euo pipefail
HOST="$1"; PORT="$2"; REMOTE="${3:-/workspace/outputs}"
mkdir -p outputs
rsync -av --exclude '*.safetensors' --exclude 'resume/' --exclude 'resume.tmp/' \
  -e "ssh -p $PORT" "$HOST:$REMOTE/" outputs/
