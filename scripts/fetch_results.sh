#!/usr/bin/env bash
# Copy results from a rented machine to this computer. Run on your own computer, in the repo folder:
#     bash scripts/fetch_results.sh root@IP PORT [remote folder]
# Adapter weights (large) and resume snapshots are left out. To copy the adapters too, for a machine
# without a network volume, put ADAPTERS=yes in front of the command.
# Safe to run again: it copies only what is new or changed, and deletes nothing.
set -euo pipefail
HOST="$1"; PORT="$2"; REMOTE="${3:-/workspace/outputs}"
SKIP=(--exclude 'resume/' --exclude 'resume.tmp/')
if [ "${ADAPTERS:-no}" != "yes" ]; then SKIP+=(--exclude '*.safetensors'); fi
mkdir -p outputs
rsync -av --partial "${SKIP[@]}" -e "ssh -p $PORT" "$HOST:$REMOTE/" outputs/
