#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec podman run --rm --pull=never --userns=keep-id -v "$PWD:/app:rw" --workdir /app --entrypoint python strucsum-eval:v1.2 /app/statistical_extension.py "$@"
