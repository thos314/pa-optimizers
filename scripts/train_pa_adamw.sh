#!/usr/bin/env bash
set -euo pipefail
export OPTIMIZER=pa_adamw
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train.sh" "$@"
