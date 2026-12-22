#!/bin/bash
#
# Basilica Sandboxes (beta) - CLI Example
#
# Creates a sandbox, runs commands, copies files both ways, and deletes it.
#
# Prerequisites:
#   - basilica CLI installed
#   - BASILICA_EXPERIMENTAL_SANDBOX=1 set when you ran `basilica login`
#     (the login must carry the sandboxes:read/write scopes)
#   - BASILICA_SANDBOX_DOMAIN set, or [sandbox] domain in the CLI config
#
# Usage:
#   ./39_sandbox_cli.sh
#
# Sandboxes are billed while they exist; the trap deletes this one on exit.

set -euo pipefail

export BASILICA_EXPERIMENTAL_SANDBOX=1
: "${BASILICA_SANDBOX_DOMAIN:?set BASILICA_SANDBOX_DOMAIN to the sandbox domain of your deployment}"

ID=$(basilica --json sandbox create --ttl 600 --cpu 1 --memory 1Gi --wait | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
trap 'basilica sandbox delete "$ID" --yes' EXIT
echo "sandbox: $ID"

# argv form: no shell, arguments passed as-is
basilica sandbox exec "$ID" -- python3 -c 'print(6 * 7)'

# shell form, and the exit status passes through. Read $? into a variable
# first: inside `if ! cmd; then`, $? is the status of the negation (0), not
# the remote command's.
basilica sandbox exec "$ID" --shell 'test -d /workspace && exit 3' || rc=$?
if [ "${rc:-0}" -ne 0 ]; then
  echo "remote command failed with status $rc"
fi

# stdin forwarding
printf 'a\nb\nc\n' | basilica sandbox exec "$ID" --stdin -- wc -l

# files in and out
echo "hello from $(hostname)" > /tmp/basilica-sandbox-demo.txt
basilica sandbox cp /tmp/basilica-sandbox-demo.txt "$ID:/workspace/"
basilica sandbox exec "$ID" -- cat /workspace/basilica-sandbox-demo.txt
basilica sandbox exec "$ID" --shell 'date > /workspace/date.txt'
basilica sandbox cp "$ID:/workspace/date.txt" /tmp/basilica-sandbox-date.txt
cat /tmp/basilica-sandbox-date.txt

basilica sandbox status "$ID"
