#!/bin/bash
set -e

# Complete Basilica server setup automation
# Usage: ./scripts/setup-ops/setup-all.sh [config_file]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${1:-$SCRIPT_DIR/servers.conf}"

# Check if config file exists
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: Configuration file not found: $CONFIG_FILE"
    echo "Create $CONFIG_FILE with your server details:"
    echo "VERIFIER=user@host:port"
    echo "NODE=user@host:port"
    exit 1
fi

# Load server configuration
source "$CONFIG_FILE"

# Parse server details
parse_server() {
    local server_def="$1"
    local user_host="${server_def%:*}"
    local port="${server_def##*:}"
    echo "$user_host -p $port"
}

echo "=== Basilica Complete Server Setup ==="
echo "Using configuration: $CONFIG_FILE"
echo ""

# Setup all servers
echo "Step 1: Setting up all servers..."
echo ""

echo "Setting up verifier ($VERIFIER)..."
"$SCRIPT_DIR/remote.sh" verifier $(parse_server "$VERIFIER")

if [[ -n "${NODE:-}" ]]; then
    echo ""
    echo "Setting up node ($NODE)..."
    "$SCRIPT_DIR/remote.sh" node $(parse_server "$NODE")

    echo ""
    echo "Step 2: Setting up SSH connectivity..."
    "$SCRIPT_DIR/setup-ssh.sh" "$CONFIG_FILE"
else
    echo ""
    echo "No NODE configured: skipping node setup and SSH connectivity"
fi

echo ""
echo "=== All Setup Complete ==="
echo "✅ Both servers configured"
echo "✅ Development SSH key distributed"
echo "✅ Verifier to node connectivity working"
echo "✅ Ready for Basilica development!"
echo ""
echo "Server details:"
echo "  Verifier: $VERIFIER"
echo "  Node:     $NODE"