#!/usr/bin/env bash
set -euo pipefail

# Local verifier entrypoint: runs the verifier command passed by compose.
exec "$@"
