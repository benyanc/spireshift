#!/bin/bash
# Run a command in the SpireShift Linux image with the repository and the frozen game
# archive mounted at the same absolute paths as on the Mac (docs/linux-cloud-v1.md).
#   scripts/linux/run-container.sh cpu python -m spireshift.entity_training train linux-control-v21 --processes 4
#   scripts/linux/run-container.sh cuda python -m spireshift.entity_training train main-v21 --processes 90
# The repository must live at the Mac path (a cloud machine clones it there too), and
# HOME is set to the Mac's so the archive path matches.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
kind=$1; shift
mac_home=/Users/benjamin
archive="$mac_home/Library/Application Support/SpireShift/frozen-games"
[ -d "$archive" ] || { echo "Missing frozen game archive at $archive" >&2; exit 1; }
gpus=()
[ "$kind" = cuda ] && gpus=(--gpus all)
exec docker run --rm --init "${gpus[@]}" --shm-size=8g \
  -e HOME="$mac_home" -e USER=benjamin -e PYTHONPATH="$root/src" ${SPIRESHIFT_DOCKER_ENV:-} \
  -v "$root:$root" -v "$archive:$archive:ro" -w "$root" \
  "spireshift-linux:$kind" "$@"
