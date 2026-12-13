#!/bin/bash
# Build the SpireShift Linux image (docs/linux-cloud-v1.md).
#   scripts/linux/build-image.sh            # this machine's kind, CPU torch
#   scripts/linux/build-image.sh cuda       # x86 cloud GPU machine, CUDA torch
set -euo pipefail
cd "$(dirname "$0")/../.."
kind=${1:-cpu}
case "$kind" in
  cpu) index=https://download.pytorch.org/whl/cpu; tag=spireshift-linux:cpu ;;
  cuda) index=https://download.pytorch.org/whl/cu128; tag=spireshift-linux:cuda ;;
  *) echo "usage: $0 [cpu|cuda]" >&2; exit 64 ;;
esac
exec docker build --build-arg TORCH_INDEX="$index" -f docker/linux/Dockerfile -t "$tag" .
