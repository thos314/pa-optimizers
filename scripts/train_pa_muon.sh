#!/usr/bin/env bash
set -euo pipefail
export OPTIMIZER=pa_muon
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train.sh" "$@"
