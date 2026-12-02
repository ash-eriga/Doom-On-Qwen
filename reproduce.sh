#!/usr/bin/env bash
# Shell entry point equivalent to reproduce.py. Extra arguments are passed through, so MODE=short
# WAD=/path/doom1.wad ./reproduce.sh works as expected.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${MODE:-cpu}
WAD=${WAD:-${1:-}}
if [ -z "$WAD" ]; then
  echo "set WAD=/path/to/doom1.wad (shareware v1.9)" >&2
  exit 2
fi
shift $(( $# > 0 ? 1 : 0 )) || true
exec "${PYTHON:-python3}" reproduce.py --mode "$MODE" --wad "$WAD" "$@"
