#!/bin/bash
#
# Templar Sandboxes (beta) - CLI Example
#
# Creates a sandbox, runs commands, copies files both ways, and deletes it.
#
# Prerequisites:
#   - tplr CLI installed
#   - TPLR_EXPERIMENTAL_SANDBOX=1 set when you ran `tplr login`
#     (the login must carry the sandboxes:read/write scopes)
#   - TPLR_SANDBOX_DOMAIN set, or [sandbox] domain in the CLI config
#
# Usage:
#   ./39_sandbox_cli.sh
#
# Sandboxes are billed while they exist; the trap deletes this one on exit.

set -euo pipefail

export TPLR_EXPERIMENTAL_SANDBOX=1
: "${TPLR_SANDBOX_DOMAIN:?set TPLR_SANDBOX_DOMAIN to the sandbox domain of your deployment}"

ID=$(tplr --json sandbox create --ttl 600 --cpu 1 --memory 1Gi --wait | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
trap 'tplr sandbox delete "$ID" --yes' EXIT
echo "sandbox: $ID"

# argv form: no shell, arguments passed as-is
tplr sandbox exec "$ID" -- python3 -c 'print(6 * 7)'

# shell form, and the exit status passes through. Read $? into a variable
# first: inside `if ! cmd; then`, $? is the status of the negation (0), not
# the remote command's.
tplr sandbox exec "$ID" --shell 'test -d /workspace && exit 3' || rc=$?
if [ "${rc:-0}" -ne 0 ]; then
  echo "remote command failed with status $rc"
fi

# stdin forwarding
printf 'a\nb\nc\n' | tplr sandbox exec "$ID" --stdin -- wc -l

# files in and out
echo "hello from $(hostname)" > /tmp/basilica-sandbox-demo.txt
tplr sandbox cp /tmp/basilica-sandbox-demo.txt "$ID:/workspace/"
tplr sandbox exec "$ID" -- cat /workspace/basilica-sandbox-demo.txt
tplr sandbox exec "$ID" --shell 'date > /workspace/date.txt'
tplr sandbox cp "$ID:/workspace/date.txt" /tmp/basilica-sandbox-date.txt
cat /tmp/basilica-sandbox-date.txt

tplr sandbox status "$ID"
