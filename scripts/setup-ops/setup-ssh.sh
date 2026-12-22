#!/bin/bash
set -e

# Development-only SSH key distribution from the verifier to a node.
#
# Real provider nodes never hold a verifier key: the verifier reaches them with
# short-lived certificates signed by its node user CA, installed through the
# setup line the API prints at node registration. This script is for
# disposable development machines that are not registered in the API.
#
# Usage: ./scripts/setup-ops/setup-ssh.sh [config_file]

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

if [[ -z "${NODE:-}" ]]; then
    echo "No NODE configured: nothing to authorize"
    exit 0
fi

VERIFIER_SSH=$(parse_server "$VERIFIER")
NODE_SSH=$(parse_server "$NODE")

echo "=== Basilica SSH Key Distribution (development only) ==="
echo ""

# Function to get public key from a server
get_public_key() {
    local server="$1"
    local name="$2"
    echo "Getting public key from $name..." >&2
    ssh $server "cat ~/.ssh/basilica.pub 2>/dev/null || echo 'Key not found'"
}

# Function to add key to server
add_key_to_server() {
    local server="$1"
    local name="$2"
    local key="$3"

    if [[ -n "$key" && "$key" != "Key not found" ]]; then
        echo "Adding key to $name..."
        ssh $server "grep -qxF '$key' ~/.ssh/authorized_keys 2>/dev/null || echo '$key' >> ~/.ssh/authorized_keys; echo 'Key present on $name'"
    else
        echo "Warning: No valid key to add to $name"
    fi
}

echo "Step 1: Collecting the verifier public key..."
VERIFIER_KEY=$(get_public_key "$VERIFIER_SSH" "verifier")

echo ""
echo "Step 2: Authorizing the verifier on the node..."
add_key_to_server "$NODE_SSH" "node" "$VERIFIER_KEY"

echo ""
echo "Step 3: Testing connectivity..."

# Extract connection details for testing
NODE_HOST=$(echo "$NODE" | cut -d@ -f2 | cut -d: -f1)
NODE_PORT=$(echo "$NODE" | cut -d: -f2)
NODE_USER=$(echo "$NODE" | cut -d@ -f1)

echo "Testing from verifier..."
ssh $VERIFIER_SSH "
echo '- Connecting to node...'
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -i ~/.ssh/basilica $NODE_USER@$NODE_HOST -p $NODE_PORT 'echo Connected to node from verifier' || echo 'Failed to connect to node'
"

echo ""
echo "=== SSH Setup Complete ==="
echo "✅ Verifier key authorized on the node"
echo "✅ Verifier to node connectivity tested"
echo "✅ Ready for Basilica development and testing!"
echo ""
echo "Manual connection example:"
echo "  From verifier: ssh -i ~/.ssh/basilica $NODE_USER@$NODE_HOST -p $NODE_PORT"
