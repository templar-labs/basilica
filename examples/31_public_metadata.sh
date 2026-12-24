#!/bin/bash
#
# Templar Public Deployment Metadata - CLI Example
#
# Demonstrates the full metadata enrollment lifecycle using the tplr CLI:
#   1. Deploy with --public-metadata to enable enrollment at creation
#   2. Check enrollment status with enroll-metadata subcommand
#   3. Query public metadata (no authentication required)
#   4. Toggle enrollment on/off
#
# This feature allows deployment owners to opt-in to exposing non-sensitive
# metadata publicly, enabling external verifiers to check what is
# deployed.
#
# Prerequisites:
#   - tplr CLI installed and authenticated (tplr login)
#
# Usage:
#   ./31_public_metadata.sh

set -e

INSTANCE_NAME="metadata-demo-$(date +%s)"

echo "========================================================================"
echo "Templar Public Deployment Metadata - CLI Example"
echo "========================================================================"
echo ""

# ------------------------------------------------------------------
# Step 1: Deploy with --public-metadata enabled at creation
# ------------------------------------------------------------------
echo "Step 1: Creating deployment with --public-metadata..."
echo "------------------------------------------------------------------------"

tplr deploy hashicorp/http-echo:latest \
    --name "$INSTANCE_NAME" \
    --port 5678 \
    --public-metadata \
    --ttl 600 \
    --json

echo ""

# ------------------------------------------------------------------
# Step 2: Check enrollment status (authenticated)
# ------------------------------------------------------------------
echo "Step 2: Checking enrollment status..."
echo "------------------------------------------------------------------------"

tplr deploy enroll-metadata "$INSTANCE_NAME"

echo ""

# ------------------------------------------------------------------
# Step 3: Query public metadata (no auth needed)
# ------------------------------------------------------------------
echo "Step 3: Querying public metadata (unauthenticated endpoint)..."
echo "------------------------------------------------------------------------"

tplr deploy metadata "$INSTANCE_NAME"

echo ""
echo "Same in JSON format:"
tplr deploy metadata "$INSTANCE_NAME" --json

echo ""

# ------------------------------------------------------------------
# Step 4: Disable enrollment
# ------------------------------------------------------------------
echo "Step 4: Disabling metadata enrollment..."
echo "------------------------------------------------------------------------"

tplr deploy enroll-metadata "$INSTANCE_NAME" --disable

echo ""

# ------------------------------------------------------------------
# Step 5: Verify public metadata is no longer visible
# ------------------------------------------------------------------
echo "Step 5: Querying public metadata after disabling..."
echo "------------------------------------------------------------------------"

tplr deploy metadata "$INSTANCE_NAME"

echo ""

# ------------------------------------------------------------------
# Step 6: Re-enable enrollment
# ------------------------------------------------------------------
echo "Step 6: Re-enabling metadata enrollment..."
echo "------------------------------------------------------------------------"

tplr deploy enroll-metadata "$INSTANCE_NAME" --enable

echo ""

# ------------------------------------------------------------------
# Step 7: Verify status shows enrolled again
# ------------------------------------------------------------------
echo "Step 7: Final status check..."
echo "------------------------------------------------------------------------"

tplr deploy enroll-metadata "$INSTANCE_NAME"

echo ""

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------
echo "------------------------------------------------------------------------"
read -p "Delete the deployment? (y/N): " CONFIRM
if [ "$CONFIRM" = "y" ] || [ "$CONFIRM" = "Y" ]; then
    tplr summon delete "$INSTANCE_NAME"
else
    echo "Deployment left running: $INSTANCE_NAME"
    echo "  Delete later: tplr summon delete $INSTANCE_NAME"
fi

echo ""
echo "========================================================================"
echo "CLI Commands Used:"
echo "  tplr deploy <image> --public-metadata      - Deploy with enrollment"
echo "  tplr deploy enroll-metadata <name>          - Check enrollment status"
echo "  tplr deploy enroll-metadata <name> --enable - Enable enrollment"
echo "  tplr deploy enroll-metadata <name> --disable- Disable enrollment"
echo "  tplr deploy metadata <name>                 - Public lookup (no auth)"
echo "  tplr deploy metadata <name> --json          - Public lookup as JSON"
echo "========================================================================"
