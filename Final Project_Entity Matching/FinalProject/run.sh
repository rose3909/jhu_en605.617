#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x bin/entity_match ]]; then ./build.sh; fi
exec ./bin/entity_match "$@"
