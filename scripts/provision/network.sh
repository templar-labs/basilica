#!/bin/bash
# Basilica Network Connectivity and Discovery Setup
# Manages firewall rules, service endpoints and connectivity checks for the verifier host

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASILICA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/../lib/common.sh"

print_usage() {
    cat << EOF
network.sh - Basilica Network Connectivity and Discovery Management

USAGE:
    network.sh <COMMAND> [OPTIONS]

COMMANDS:
    setup       Complete network setup (discovery + firewall + tests)
    discovery   Write the verifier endpoint description to the host
    firewall    Configure firewall rules for the verifier
    test        Test network connectivity and the verifier endpoints

OPTIONS:
    -e, --env ENV       Environment (production, staging, development)
    -n, --dry-run       Show what would be done without executing
    -v, --verbose       Verbose output
    -h, --help          Show this help message

EXAMPLES:
    network.sh setup --env production    # Complete network setup
    network.sh test                      # Test all connections
    network.sh firewall                  # Configure firewall rules
    network.sh discovery                 # Write the endpoint description

NETWORK FEATURES:
    - Firewall rule automation for the verifier ports
    - Endpoint description for operators
    - Network connectivity validation
    - Security hardening for production

The verifier reaches provider nodes with short-lived SSH certificates, so no
SSH keys are distributed between machines here.
EOF
}

# Default values
ENVIRONMENT="production"
DRY_RUN=false
VERBOSE=false

# Parse arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -e|--env)
                ENVIRONMENT="$2"
                shift 2
                ;;
            -n|--dry-run)
                DRY_RUN=true
                shift
                ;;
            -v|--verbose)
                VERBOSE=true
                shift
                ;;
            -h|--help)
                print_usage
                exit 0
                ;;
            *)
                break
                ;;
        esac
    done
}

# Load environment configuration
load_env_config() {
    local env_file="$SCRIPT_DIR/environments/${ENVIRONMENT}.conf"
    if [[ ! -f "$env_file" ]]; then
        log_error "Environment config not found: $env_file"
        exit 1
    fi
    # Template defaults first, then the environment on top of them
    set -a
    source "$SCRIPT_DIR/environments/template.conf"
    source "$env_file"
    set +a
}

# Execute command with dry-run support
execute_cmd() {
    local cmd="$1"
    local description="$2"
    
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "[DRY-RUN] Would execute: $description"
        if [[ "$VERBOSE" == "true" ]]; then
            log_info "Command: $cmd"
        fi
    else
        if [[ "$VERBOSE" == "true" ]]; then
            log_info "Executing: $description"
            log_info "Command: $cmd"
        fi
        eval "$cmd"
    fi
}

# Execute SSH command on a server
ssh_exec() {
    local host="$1"
    local port="$2"
    local user="$3"
    local command="$4"
    local description="${5:-Executing SSH command}"
    
    local ssh_cmd="ssh -p $port $user@$host '$command'"
    execute_cmd "$ssh_cmd" "$description on $user@$host:$port"
}

# Command: Complete network setup
cmd_setup() {
    log_header "Basilica Network Setup"
    load_env_config
    
    # Execute all network setup steps
    cmd_discovery
    cmd_firewall
    cmd_test
    
    log_success "Network setup completed successfully"
}

# Command: Configure service discovery
cmd_discovery() {
    log_header "Configuring Service Discovery"
    load_env_config
    
    # Create service endpoint description
    local discovery_config="/tmp/basilica_discovery.conf"
    
    cat > "$discovery_config" << EOF
# Basilica Service Endpoints
# Generated on $(date) for environment: $ENVIRONMENT

[services]
verifier_api = "${VERIFIER_HOST}:${VERIFIER_API_PORT:-8080}"
verifier_metrics = "${VERIFIER_HOST}:${VERIFIER_METRICS_PORT:-9090}"

[upstream]
basilica_api = "${BASILICA_API_ENDPOINT}"

[egress]
# Address provider nodes see; written into every SSH certificate's source-address option
verifier_egress_ip = "${VERIFIER_EGRESS_IP}"
EOF
    
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "[DRY-RUN] Would deploy endpoint description to $VERIFIER_USER@$VERIFIER_HOST:$VERIFIER_PORT"
        rm -f "$discovery_config"
        return
    fi
    
    scp -P "$VERIFIER_PORT" "$discovery_config" "$VERIFIER_USER@$VERIFIER_HOST:/tmp/"
    ssh_exec "$VERIFIER_HOST" "$VERIFIER_PORT" "$VERIFIER_USER" \
        "sudo mv /tmp/basilica_discovery.conf /etc/basilica/ && sudo chown root:basilica /etc/basilica/basilica_discovery.conf && sudo chmod 644 /etc/basilica/basilica_discovery.conf" \
        "Deploying endpoint description"
    
    rm -f "$discovery_config"
    log_success "Service discovery configuration completed"
}

# Command: Configure firewall rules
cmd_firewall() {
    log_header "Configuring Firewall Rules"
    load_env_config
    
    # Configure verifier firewall. Metric series carry provider account ids and
    # node ids, so the metrics port is opened only to the telemetry host; the
    # local Alloy agent scrapes it over loopback and needs no rule.
    local specs=("${VERIFIER_API_PORT:-8080}:tcp" "22:tcp")
    if [[ -n "${TELEMETRY_HOST_IP:-}" ]]; then
        specs+=("${VERIFIER_METRICS_PORT:-9090}:tcp:${TELEMETRY_HOST_IP}")
    else
        log_info "TELEMETRY_HOST_IP is not set: the metrics port stays closed to other hosts"
    fi
    configure_firewall_for_service "verifier" "$VERIFIER_HOST" "$VERIFIER_PORT" "$VERIFIER_USER" \
        "${specs[@]}"
    
    log_success "Firewall configuration completed"
}

# Configure firewall for a specific service
configure_firewall_for_service() {
    local service="$1"
    local host="$2"
    local port="$3"
    local user="$4"
    shift 4
    local ports=("$@")
    
    log_info "Configuring firewall for $service on $host"
    
    local firewall_script="
        # Enable UFW if not already enabled
        if ! ufw status | grep -q 'Status: active'; then
            ufw --force enable
        fi
        
        # Set default policies
        ufw default deny incoming
        ufw default allow outgoing
        
        # Allow SSH from anywhere (be careful in production)
        ufw allow ssh
        
        # Allow Basilica service ports
    "
    
    # Add port rules
    for port_spec in "${ports[@]}"; do
        IFS=':' read -r port_num proto source <<< "$port_spec"
        if [[ -n "${source:-}" ]]; then
            firewall_script+="\n        ufw allow from $source to any port $port_num proto $proto comment 'Basilica $service'"
        else
            firewall_script+="\n        ufw allow $port_num/$proto comment 'Basilica $service'"
        fi
    done
    
    firewall_script+="\n        
        # Show status
        ufw status numbered
    "
    
    ssh_exec "$host" "$port" "$user" \
        "$firewall_script" \
        "Configuring firewall rules for $service"
}

# Command: Test network connectivity
cmd_test() {
    log_header "Testing Network Connectivity"
    load_env_config
    
    local errors=0
    
    # Test service endpoints
    log_info "Testing service endpoints..."
    if ! test_service_endpoints; then
        ((errors++))
    fi
    
    # Test connectivity to the API
    log_info "Testing connectivity to the Basilica API..."
    if ! test_api_connectivity; then
        ((errors++))
    fi
    
    if [[ $errors -eq 0 ]]; then
        log_success "All network connectivity tests passed"
    else
        log_error "Network connectivity tests failed with $errors errors"
        return 1
    fi
}

# Test service endpoints
test_service_endpoints() {
    local errors=0
    
    # Test verifier API
    if ssh -p "$VERIFIER_PORT" "$VERIFIER_USER@$VERIFIER_HOST" \
        "timeout 10 bash -c '</dev/tcp/localhost/${VERIFIER_API_PORT:-8080}'" >/dev/null 2>&1; then
        log_success "Verifier API port is accessible"
    else
        log_warning "Verifier API port is not accessible (service may not be running)"
    fi
    
    return $errors
}

# The verifier pulls the node directory from the API, so the API must be reachable from the host
test_api_connectivity() {
    local errors=0
    
    if ssh -p "$VERIFIER_PORT" "$VERIFIER_USER@$VERIFIER_HOST" \
        "curl -s -o /dev/null --max-time 10 '${BASILICA_API_ENDPOINT}/health'" >/dev/null 2>&1; then
        log_success "Verifier host can reach the Basilica API"
    else
        log_error "Verifier host cannot reach the Basilica API at ${BASILICA_API_ENDPOINT}"
        ((errors++))
    fi
    
    return $errors
}

# Main function
main() {
    local command="${1:-help}"
    shift || true
    
    parse_args "$@"
    
    case "$command" in
        setup)
            cmd_setup
            ;;
        discovery)
            cmd_discovery
            ;;
        firewall)
            cmd_firewall
            ;;
        test)
            cmd_test
            ;;
        help|--help|-h)
            print_usage
            ;;
        *)
            log_error "Unknown command: $command"
            print_usage
            exit 1
            ;;
    esac
}

main "$@"