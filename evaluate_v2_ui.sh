#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x .venv-ui/bin/python ]]; then
    exec .venv-ui/bin/python terminal_ui.py "$@"
fi
exec python3 terminal_ui.py "$@"
