#!/usr/bin/env bash
set -euo pipefail
export OPTIMIZER=adamw
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train.sh" "$@"
