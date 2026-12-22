#!/bin/bash
# validate_stack.dev.sh - Basilica Development Stack Validation Script
#
# PURPOSE:
#   Validates the health of a deployed Basilica verifier and its view of the
#   Bourse node directory: process health, the REST health endpoint, the last
#   directory snapshot applied from the API, and the verification state of the
#   nodes it knows about.
#
# USAGE:
#   ./validate_stack.dev.sh \
#       -v root@verifier:port \
#       -n user@node
#
# REQUIREMENTS:
#   - SSH access to the verifier host (and optionally one provider node)
#   - sqlite3 installed on the verifier host
#   - Verifier deployed with standard paths (/opt/basilica)

set -euo pipefail

VERIFIER_HOST=""
VERIFIER_PORT=""
NODE_HOST=""
NODE_PORT="22"
VERIFIER_API_PORT="8080"
VERBOSE=false
CHECK_INTERVAL=10
MAX_RETRIES=3
DB_PATH="/opt/basilica/data/verifier.db"

usage() {
    cat <<EOF2
Usage: $0 [OPTIONS]

Validates Basilica development stack health and directory sync.

OPTIONS:
    -v, --verifier HOST:PORT     Verifier SSH connection (e.g., root@10.0.1.20:22)
    -n, --node HOST[:PORT]       Provider node SSH connection (e.g., user@10.0.1.30), optional
    -p, --api-port PORT          Verifier REST port on the verifier host (default: 8080)
    -d, --db PATH                Verifier database path (default: /opt/basilica/data/verifier.db)
    -i, --interval SECONDS       Check interval in seconds (default: 10)
    -r, --retries COUNT          Max retry attempts (default: 3)
    -V, --verbose                Enable verbose output
    -h, --help                   Display this help message

EXAMPLE:
    $0 -v root@10.0.1.20:22 -n user@10.0.1.30

EOF2
    exit 1
}

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -v|--verifier)
                IFS=':' read -r VERIFIER_HOST VERIFIER_PORT <<< "$2"
                shift 2
                ;;
            -n|--node)
                IFS=':' read -r NODE_HOST NODE_PORT_ARG <<< "$2"
                NODE_PORT="${NODE_PORT_ARG:-22}"
                shift 2
                ;;
            -p|--api-port)
                VERIFIER_API_PORT="$2"
                shift 2
                ;;
            -d|--db)
                DB_PATH="$2"
                shift 2
                ;;
            -i|--interval)
                CHECK_INTERVAL="$2"
                shift 2
                ;;
            -r|--retries)
                MAX_RETRIES="$2"
                shift 2
                ;;
            -V|--verbose)
                VERBOSE=true
                shift
                ;;
            -h|--help)
                usage
                ;;
            *)
                echo "Unknown option: $1"
                usage
                ;;
        esac
    done
}

validate_args() {
    if [[ -z "$VERIFIER_HOST" ]] || [[ -z "$VERIFIER_PORT" ]]; then
        echo "Error: Verifier connection details required"
        usage
    fi
}

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log_verbose() {
    if [[ "$VERBOSE" == true ]]; then
        log "DEBUG: $*"
    fi
}

log_success() {
    log "[OK] $*"
}

log_error() {
    log "[ERROR] $*"
}

log_warning() {
    log "[WARN] $*"
}

ssh_cmd() {
    local host="$1"
    local port="${2:-22}"
    local cmd="$3"
    local retries=0

    while [[ $retries -lt $MAX_RETRIES ]]; do
        if ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -p "$port" "$host" "$cmd" 2>/dev/null; then
            return 0
        fi
        retries=$((retries + 1))
        if [[ $retries -lt $MAX_RETRIES ]]; then
            log_verbose "SSH command failed, retry $retries/$MAX_RETRIES"
            sleep "$CHECK_INTERVAL"
        fi
    done
    return 1
}

verifier_query() {
    ssh_cmd "$VERIFIER_HOST" "$VERIFIER_PORT" "sqlite3 -readonly '$DB_PATH' \"$1\" 2>/dev/null || echo DB_ERROR"
}

check_component_status() {
    local name="$1"
    local host="$2"
    local port="$3"
    local process_name="$4"

    log "Checking $name status..."

    if ssh_cmd "$host" "$port" "ps aux | grep -v grep | grep -q '$process_name'"; then
        log_success "$name process is running"
        return 0
    else
        log_error "$name process is not running"
        return 1
    fi
}

check_verifier() {
    log "=== Verifier Health Check ==="

    if ! check_component_status "Verifier" "$VERIFIER_HOST" "$VERIFIER_PORT" "basilica-verifier"; then
        return 1
    fi

    # GET /health is the only route that does not need the bearer token
    local health
    health=$(ssh_cmd "$VERIFIER_HOST" "$VERIFIER_PORT" "curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:${VERIFIER_API_PORT}/health || echo 000")
    if [[ "$health" == "200" ]]; then
        log_success "Verifier REST health endpoint answers 200"
    else
        log_warning "Verifier REST health endpoint answered '$health' (a TLS-only listener answers on https)"
    fi

    return 0
}

check_directory() {
    log "=== Node Directory Verification ==="

    local sync
    sync=$(verifier_query "SELECT generation || '|' || nodes_total || '|' || claim_candidates_total || '|' || synced_at || '|' || COALESCE(last_error, '') FROM directory_sync WHERE id = 1;")
    if [[ "$sync" == "DB_ERROR" ]]; then
        log_error "Could not query the directory_sync table in $DB_PATH"
        return 1
    fi
    if [[ -z "$sync" ]]; then
        log_error "The verifier has not applied a directory snapshot yet"
        return 1
    fi

    local generation nodes candidates synced_at last_error
    IFS='|' read -r generation nodes candidates synced_at last_error <<< "$sync"
    log_success "Directory generation $generation applied at $synced_at ($nodes node(s), $candidates claim candidate(s))"
    if [[ -n "$last_error" ]]; then
        log_warning "Last directory sync error: $last_error"
    fi

    local states
    states=$(verifier_query "SELECT verification_state || '=' || COUNT(*) FROM nodes WHERE in_directory = 1 GROUP BY verification_state;")
    if [[ -n "$states" && "$states" != "DB_ERROR" ]]; then
        log_verbose "Nodes by verification state:"
        echo "$states" | while IFS= read -r line; do
            log_verbose "  $line"
        done
    fi

    local verified
    verified=$(verifier_query "SELECT COUNT(*) FROM nodes WHERE in_directory = 1 AND address_claimed = 1 AND verification_state = 'verified';")
    if [[ "$verified" =~ ^[0-9]+$ ]] && [[ "$verified" -gt 0 ]]; then
        log_success "$verified verified node(s) available"
    else
        log_warning "No verified nodes yet"
    fi

    return 0
}

check_node() {
    if [[ -z "$NODE_HOST" ]]; then
        return 0
    fi

    log "=== Provider Node Check ==="

    if ssh_cmd "$NODE_HOST" "$NODE_PORT" "docker info > /dev/null 2>&1"; then
        log_success "Docker is available on the node"
    else
        log_error "Docker is not available on the node"
    fi

    if ssh_cmd "$NODE_HOST" "$NODE_PORT" "nvidia-smi -L > /dev/null 2>&1"; then
        log_success "GPUs are visible on the node"
    else
        log_warning "nvidia-smi found no GPUs on the node"
    fi

    return 0
}

generate_report() {
    log "=== Health Report Summary ==="

    local overall_status="HEALTHY"
    local issues=()

    if ! ssh_cmd "$VERIFIER_HOST" "$VERIFIER_PORT" "ps aux | grep -v grep | grep -q 'basilica-verifier'"; then
        overall_status="DEGRADED"
        issues+=("Verifier process not running")
    fi

    local sync_error
    sync_error=$(verifier_query "SELECT COALESCE(last_error, '') FROM directory_sync WHERE id = 1;")
    if [[ -n "$sync_error" && "$sync_error" != "DB_ERROR" ]]; then
        overall_status="DEGRADED"
        issues+=("Directory sync error: $sync_error")
    fi

    echo
    echo "Stack Status: $overall_status"
    echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S UTC' -u)"

    if [[ ${#issues[@]} -gt 0 ]]; then
        echo
        echo "Issues Found:"
        for issue in "${issues[@]}"; do
            echo "  - $issue"
        done
    fi

    echo
    log "Validation complete"
}

# Main execution
main() {
    parse_args "$@"
    validate_args

    log "Starting Basilica stack validation"
    log_verbose "Configuration:"
    log_verbose "  Verifier: $VERIFIER_HOST:$VERIFIER_PORT"
    log_verbose "  Node: ${NODE_HOST:-none}"

    # Run health checks
    check_verifier || true
    echo
    check_directory || true
    echo
    check_node
    echo

    # Generate final report
    generate_report
}

# Execute main function
main "$@"
