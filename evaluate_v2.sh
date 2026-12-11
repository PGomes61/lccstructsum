#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./container-common.sh
mkdir -p .cache/strucsum
# Use the already validated environment, without modifying the inference image.
exec podman run "${podman_args[@]}" --pull=never \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    -v "$PWD/.cache/strucsum:/cache:rw,z" \
    -v "$PWD/evaluator_v2.py:/app/evaluator_v2.py:ro,z" \
    --entrypoint python strucsum-eval:v1.2 /app/evaluator_v2.py "$@"
