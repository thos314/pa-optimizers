#!/usr/bin/env bash
set -euo pipefail
export OPTIMIZER=muon
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train.sh" "$@"
