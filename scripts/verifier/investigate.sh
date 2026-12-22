#!/bin/bash
# Read-only investigation of the verifier's SQLite database.
#
# The database holds the working state for Bourse provider nodes: the node
# directory the verifier applied from the API, verification outcomes, GPU
# assignments and history, misbehaviour records and rentals.

DB_PATH=""
SSH_CONN=""
PROVIDER_ID=""
NODE_ID=""
NODE_ADDRESS=""
GPU_UUID=""
GPU_PROFILE=""
SHOW_GPU_UUIDS=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --db)
            DB_PATH="$2"
            shift 2
            ;;
        -c)
            SSH_CONN="$2"
            shift 2
            ;;
        --provider)
            PROVIDER_ID="$2"
            shift 2
            ;;
        --node-id)
            NODE_ID="$2"
            shift 2
            ;;
        --node-address)
            NODE_ADDRESS="$2"
            shift 2
            ;;
        --gpu-uuid)
            GPU_UUID="$2"
            shift 2
            ;;
        --gpu-profile)
            GPU_PROFILE="$2"
            shift 2
            ;;
        --gpu-uuids)
            SHOW_GPU_UUIDS=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$DB_PATH" ]; then
    echo "Usage: $0 --db <path> [-c <ssh_connection>] [--provider <bourse_provider_id>] [--node-id <uuid>] [--node-address <ip[:port]>] [--gpu-uuid <uuid>] [--gpu-profile <h100|h200>] [--gpu-uuids]"
    exit 1
fi

# Values are interpolated into SQL and, with -c, into a remote shell command.
# Identifiers, addresses and GPU UUIDs never need more than these characters.
# A provider id is the account's Auth0 user id (for example auth0|abc or
# google-oauth2|123), so '|' is also accepted there. It is inert inside the
# double-quoted query and the single-quoted SQL literal.
require_safe() {
    local name="$1"
    local value="$2"
    local allowed="${3:-^[A-Za-z0-9._:-]+$}"
    if [ -n "$value" ] && ! [[ "$value" =~ $allowed ]]; then
        echo "Invalid $name: only letters, digits, '.', '_', ':' and '-' are accepted"
        exit 1
    fi
}

require_safe "--provider" "$PROVIDER_ID" '^[A-Za-z0-9._:|-]+$'
require_safe "--node-id" "$NODE_ID"
require_safe "--node-address" "$NODE_ADDRESS"
require_safe "--gpu-uuid" "$GPU_UUID"
require_safe "--gpu-profile" "$GPU_PROFILE"

run_query() {
    local query="$1"
    if [ -n "$SSH_CONN" ]; then
        ssh "$SSH_CONN" "sqlite3 -readonly -header -column '$DB_PATH' \"$query\""
    else
        sqlite3 -readonly -header -column "$DB_PATH" "$query"
    fi
}

# Nodes that normal work (verification, placement, rentals) can see
SERVING_NODES="address_claimed = 1 AND in_directory = 1 AND lifecycle <> 'retired'"

if [ -n "$PROVIDER_ID" ]; then
    echo "=== PROVIDER $PROVIDER_ID BREAKDOWN ==="
    echo

    echo "Nodes:"
    run_query "SELECT
        node_id,
        provider_status,
        lifecycle,
        address_claimed,
        in_directory,
        verification_state,
        verification_reason,
        gpu_model,
        gpu_count,
        status,
        hourly_rate_cents,
        last_verified_at
    FROM nodes WHERE bourse_provider_id = '$PROVIDER_ID';"
    echo

    echo "Profile & Performance:"
    run_query "SELECT
        node_id,
        total_score,
        verification_count,
        gpu_counts_json,
        last_successful_validation,
        CASE
            WHEN total_score >= 0.9 THEN 'Excellent'
            WHEN total_score >= 0.7 THEN 'Good'
            WHEN total_score >= 0.5 THEN 'Fair'
            ELSE 'Poor'
        END as performance
    FROM node_gpu_profiles WHERE bourse_provider_id = '$PROVIDER_ID';"
    echo

    echo "GPU Assignments:"
    run_query "SELECT node_id, COUNT(DISTINCT gpu_uuid) as verified_gpus, gpu_name FROM gpu_uuid_assignments WHERE bourse_provider_id = '$PROVIDER_ID' GROUP BY node_id, gpu_name;"
    echo

    echo "=== FRAUD DETECTION ANALYSIS ==="
    echo

    echo "1. GPU UUID Conflicts (the same GPU on another node or provider):"
    run_query "SELECT
        h.gpu_uuid,
        h.node_id,
        other.node_id as other_node_id,
        other.bourse_provider_id as other_provider_id,
        CASE
            WHEN other.bourse_provider_id <> h.bourse_provider_id THEN 'CROSS-PROVIDER CONFLICT'
            ELSE 'Same provider, other node'
        END as status
    FROM gpu_uuid_history h
    INNER JOIN gpu_uuid_history other ON
        h.gpu_uuid = other.gpu_uuid
        AND other.node_id <> h.node_id
    WHERE h.bourse_provider_id = '$PROVIDER_ID';"
    echo

    echo "2. GPU Count Consistency Check:"
    run_query "SELECT
        'Reported by serving nodes' as source,
        COALESCE(SUM(gpu_count), 0) as total_gpus
    FROM nodes
    WHERE bourse_provider_id = '$PROVIDER_ID'
    AND $SERVING_NODES
    UNION ALL
    SELECT
        'Verified in assignments (ALL)' as source,
        COUNT(DISTINCT gpu_uuid) as total_gpus
    FROM gpu_uuid_assignments
    WHERE bourse_provider_id = '$PROVIDER_ID'
    UNION ALL
    SELECT
        'Verified on serving nodes' as source,
        COUNT(DISTINCT ga.gpu_uuid) as total_gpus
    FROM gpu_uuid_assignments ga
    INNER JOIN nodes n ON n.node_id = ga.node_id
    WHERE ga.bourse_provider_id = '$PROVIDER_ID'
    AND n.address_claimed = 1 AND n.in_directory = 1 AND n.lifecycle <> 'retired';"
    echo

    echo "3. Misbehaviour records (last 20):"
    run_query "SELECT recorded_at, node_id, type_of_misbehaviour, details
    FROM executor_misbehaviour_log
    WHERE bourse_provider_id = '$PROVIDER_ID'
    ORDER BY recorded_at DESC LIMIT 20;"
    echo

    echo "4. Nodes verified without a GPU (should not be verified):"
    run_query "SELECT node_id, verification_state, gpu_count, status
    FROM nodes
    WHERE bourse_provider_id = '$PROVIDER_ID'
    AND verification_state = 'verified'
    AND COALESCE(gpu_count, 0) = 0;"
    echo

    echo "=== AVAILABILITY ==="
    echo

    echo "Current availability rows:"
    run_query "SELECT node_id, is_available, is_rented, is_validated, source, gpu_category, gpu_count, row_effective_at
    FROM availability_log
    WHERE bourse_provider_id = '$PROVIDER_ID' AND is_current = 1;"
    echo

    echo "Rentals (last 10):"
    run_query "SELECT id, node_id, state, started_at, terminated_at, termination_reason
    FROM rentals
    WHERE bourse_provider_id = '$PROVIDER_ID'
    ORDER BY created_at DESC LIMIT 10;"

elif [ -n "$NODE_ID" ]; then
    echo "=== NODE $NODE_ID BREAKDOWN ==="
    echo

    echo "Node Info:"
    run_query "SELECT
        node_id,
        bourse_provider_id,
        provider_status,
        lifecycle,
        address_claimed,
        in_directory,
        node_ip,
        ssh_port,
        verification_state,
        verification_reason,
        consecutive_failures,
        last_verified_at,
        next_verification_at,
        gpu_model,
        gpu_count,
        status,
        active_rental_id
    FROM nodes WHERE node_id = '$NODE_ID';"
    echo

    echo "Claim probe:"
    run_query "SELECT claim_probe_attempts, claim_probe_first_at, claim_probe_last_at, claim_probe_next_at
    FROM nodes WHERE node_id = '$NODE_ID';"
    echo

    echo "GPU Assignments:"
    run_query "SELECT COUNT(DISTINCT gpu_uuid) as verified_gpus, gpu_name FROM gpu_uuid_assignments WHERE node_id = '$NODE_ID' GROUP BY gpu_name;"
    echo

    if [ "$SHOW_GPU_UUIDS" = true ]; then
        echo "GPU UUIDs:"
        run_query "SELECT gpu_uuid, gpu_name FROM gpu_uuid_assignments WHERE node_id = '$NODE_ID';"
        echo
    fi

    echo "Recent Verifications (last 10):"
    run_query "SELECT timestamp, verification_type, success, CASE WHEN success = 1 THEN score ELSE error_message END as result FROM verification_logs WHERE node_id = '$NODE_ID' ORDER BY timestamp DESC LIMIT 10;"
    echo

    echo "Verification statistics (last 24 hours):"
    run_query "SELECT
        COUNT(*) as total_validations,
        COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) as successful,
        COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) as failed
    FROM verification_logs
    WHERE node_id = '$NODE_ID'
    AND timestamp > datetime('now', '-1 day');"
    echo

    echo "Misbehaviour records (last 10):"
    run_query "SELECT recorded_at, type_of_misbehaviour, details
    FROM executor_misbehaviour_log
    WHERE node_id = '$NODE_ID'
    ORDER BY recorded_at DESC LIMIT 10;"
    echo

    echo "Rentals (last 10):"
    run_query "SELECT id, state, started_at, terminated_at, termination_reason
    FROM rentals WHERE node_id = '$NODE_ID'
    ORDER BY created_at DESC LIMIT 10;"

elif [ -n "$NODE_ADDRESS" ]; then
    NODE_IP="${NODE_ADDRESS%%:*}"
    echo "=== NODE ADDRESS $NODE_ADDRESS BREAKDOWN ==="
    echo

    echo "Nodes registered at this address (one claimed node per address):"
    if [[ "$NODE_ADDRESS" == *:* ]]; then
        NODE_PORT="${NODE_ADDRESS##*:}"
        run_query "SELECT node_id, bourse_provider_id, address_claimed, in_directory, lifecycle, verification_state, verification_reason, gpu_count, status
        FROM nodes WHERE node_ip = '$NODE_IP' AND ssh_port = '$NODE_PORT';"
    else
        run_query "SELECT node_id, bourse_provider_id, ssh_port, address_claimed, in_directory, lifecycle, verification_state, verification_reason, gpu_count, status
        FROM nodes WHERE node_ip = '$NODE_IP';"
    fi

elif [ -n "$GPU_UUID" ]; then
    echo "=== GPU UUID $GPU_UUID BREAKDOWN ==="
    echo

    echo "GPU Information:"
    run_query "SELECT
        gpu_uuid,
        gpu_name,
        gpu_index,
        node_id,
        bourse_provider_id,
        last_verified,
        created_at
    FROM gpu_uuid_assignments
    WHERE gpu_uuid = '$GPU_UUID';"
    echo

    echo "Every node that reported this GPU:"
    run_query "SELECT
        h.node_id,
        h.bourse_provider_id,
        h.first_seen_at,
        h.last_seen_at,
        n.lifecycle,
        n.verification_state,
        n.verification_reason
    FROM gpu_uuid_history h
    LEFT JOIN nodes n ON n.node_id = h.node_id
    WHERE h.gpu_uuid = '$GPU_UUID'
    ORDER BY h.first_seen_at;"
    echo

    echo "Recent verifications on the assigned node:"
    run_query "SELECT vl.timestamp, vl.verification_type, vl.success, vl.score
    FROM verification_logs vl
    INNER JOIN gpu_uuid_assignments ga ON ga.node_id = vl.node_id
    WHERE ga.gpu_uuid = '$GPU_UUID'
    ORDER BY vl.timestamp DESC LIMIT 10;"

elif [ -n "$GPU_PROFILE" ]; then
    GPU_MODEL=$(echo "$GPU_PROFILE" | tr '[:lower:]' '[:upper:]')
    echo "=== GPU PROFILE $GPU_MODEL BREAKDOWN ==="
    echo

    echo "Nodes with $GPU_MODEL:"
    run_query "SELECT node_id, bourse_provider_id, total_score, last_successful_validation FROM node_gpu_profiles WHERE json_extract(gpu_counts_json, '\$.\"$GPU_MODEL\"') IS NOT NULL AND total_score >= 0.1 ORDER BY total_score DESC;"
    echo

    echo "Total $GPU_MODEL GPUs:"
    run_query "SELECT COUNT(DISTINCT gpu_uuid) as total_gpus, COUNT(DISTINCT node_id) as total_nodes, COUNT(DISTINCT bourse_provider_id) as total_providers FROM gpu_uuid_assignments WHERE gpu_name LIKE '%$GPU_MODEL%';"

else
    echo "=== OVERALL DATABASE REPORT ==="
    echo

    echo "Summary:"
    run_query "SELECT
        (SELECT COUNT(DISTINCT bourse_provider_id) FROM nodes) as total_providers,
        (SELECT COUNT(*) FROM nodes) as total_nodes,
        (SELECT COUNT(*) FROM nodes WHERE $SERVING_NODES) as serving_nodes,
        (SELECT COUNT(*) FROM nodes WHERE verification_state = 'verified') as verified_nodes,
        (SELECT COUNT(DISTINCT gpu_uuid) FROM gpu_uuid_assignments) as verified_gpus;"
    echo

    echo "Directory sync:"
    run_query "SELECT generation, nodes_total, claim_candidates_total, synced_at, last_error, last_error_at FROM directory_sync;"
    echo

    echo "Nodes by verification state:"
    run_query "SELECT verification_state, COALESCE(verification_reason, '') as reason, COUNT(*) as nodes FROM nodes GROUP BY verification_state, verification_reason ORDER BY nodes DESC;"
    echo

    echo "=== CRITICAL FRAUD DETECTION ==="
    echo

    echo "GPU UUIDS SEEN ON MORE THAN ONE PROVIDER:"
    run_query "SELECT gpu_uuid, COUNT(DISTINCT bourse_provider_id) as providers, COUNT(DISTINCT node_id) as nodes
    FROM gpu_uuid_history
    GROUP BY gpu_uuid
    HAVING COUNT(DISTINCT bourse_provider_id) > 1;"
    echo

    echo "PHANTOM GPU PROFILES (scored nodes with no GPU on a serving node):"
    run_query "SELECT
        p.node_id,
        p.bourse_provider_id,
        p.total_score,
        p.gpu_counts_json
    FROM node_gpu_profiles p
    WHERE p.total_score > 0
    AND p.node_id NOT IN (
        SELECT DISTINCT ga.node_id
        FROM gpu_uuid_assignments ga
        INNER JOIN nodes n ON n.node_id = ga.node_id
        WHERE n.address_claimed = 1 AND n.in_directory = 1 AND n.lifecycle <> 'retired'
        AND n.gpu_count > 0
    )
    ORDER BY p.total_score DESC;"
    echo

    echo "VERIFIED NODES WITH 0 GPUs (should not be verified):"
    run_query "SELECT node_id, bourse_provider_id, status FROM nodes WHERE verification_state = 'verified' AND COALESCE(gpu_count, 0) = 0;"
    echo

    echo "NODES NOT IN THE DIRECTORY THAT STILL HOLD A CLAIMED ADDRESS:"
    run_query "SELECT node_id, bourse_provider_id, node_ip, ssh_port, left_directory_at FROM nodes WHERE in_directory = 0 AND address_claimed = 1 AND lifecycle <> 'retired';"
    echo

    echo "Top providers by serving GPUs:"
    run_query "SELECT bourse_provider_id, COUNT(*) as nodes, SUM(gpu_count) as gpus
    FROM nodes WHERE $SERVING_NODES AND verification_state = 'verified'
    GROUP BY bourse_provider_id ORDER BY gpus DESC LIMIT 10;"
    echo

    echo "=== FRAUD DETECTION SUMMARY ==="
    echo

    echo "Statistics:"
    run_query "SELECT
        'Verified nodes with real GPUs' as metric,
        COUNT(*) as count
    FROM nodes
    WHERE verification_state = 'verified' AND gpu_count > 0
    UNION ALL
    SELECT
        'Nodes with scores > 0' as metric,
        COUNT(*) as count
    FROM node_gpu_profiles
    WHERE total_score > 0
    UNION ALL
    SELECT
        'Verified nodes with 0 GPUs' as metric,
        COUNT(*) as count
    FROM nodes
    WHERE verification_state = 'verified'
    AND COALESCE(gpu_count, 0) = 0;"
    echo

    echo "Quick Action Items:"
    CROSS_PROVIDER_COUNT=$(run_query "SELECT COUNT(*) FROM (SELECT gpu_uuid FROM gpu_uuid_history GROUP BY gpu_uuid HAVING COUNT(DISTINCT bourse_provider_id) > 1);" | tail -1 | tr -d " ")
    VERIFIED_ZERO_COUNT=$(run_query "SELECT COUNT(*) FROM nodes WHERE verification_state = 'verified' AND COALESCE(gpu_count, 0) = 0;" | tail -1 | tr -d " ")

    if [ "$CROSS_PROVIDER_COUNT" -gt 0 ]; then
        echo "  CRITICAL: $CROSS_PROVIDER_COUNT GPU UUIDs reported by more than one provider"
        echo "  Investigate each with --gpu-uuid; the later node should be failed with gpu_uuid_conflict"
    fi

    if [ "$VERIFIED_ZERO_COUNT" -gt 0 ]; then
        echo "  WARNING: $VERIFIED_ZERO_COUNT nodes verified with 0 GPUs"
        echo "  Investigate each with --node-id"
    fi

    if [ "$CROSS_PROVIDER_COUNT" -eq 0 ] && [ "$VERIFIED_ZERO_COUNT" -eq 0 ]; then
        echo "  No critical issues detected"
    fi
fi
