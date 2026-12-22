#!/bin/bash
# Basilica Service Configuration Generator
# Generates production-ready configurations for the verifier

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASILICA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/../lib/common.sh"

print_usage() {
    cat << EOF
configure.sh - Generate and deploy Basilica service configurations

USAGE:
    configure.sh <COMMAND> [OPTIONS]

COMMANDS:
    generate    Generate configurations for all services
    deploy      Deploy configurations to servers
    validate    Validate generated configurations
    keys        Create the node SSH CA on the verifier host

OPTIONS:
    -e, --env ENV       Environment (production, staging, development)
    -s, --service SVC   Specific service (verifier)
    -o, --output DIR    Output directory for configurations
    -n, --dry-run       Show generated configs without writing
    -h, --help          Show this help message

EXAMPLES:
    configure.sh generate --env production       # Generate all configs
    configure.sh generate --service verifier     # Generate verifier config only
    configure.sh deploy --env production         # Deploy configs to servers
    configure.sh keys --env production           # Create the node SSH CA
    configure.sh validate                        # Validate all configurations

CONFIGURATION FEATURES:
    - Environment-specific settings (dev/staging/production)
    - Automatic service discovery configuration
    - Node SSH CA management
    - Network topology optimization
    - Security hardening settings
    - Monitoring and logging setup
EOF
}

# Default values
ENVIRONMENT="production"
SERVICE=""
OUTPUT_DIR="$SCRIPT_DIR/configs"
DRY_RUN=false

# Parse arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -e|--env)
                ENVIRONMENT="$2"
                shift 2
                ;;
            -s|--service)
                SERVICE="$2"
                shift 2
                ;;
            -o|--output)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            -n|--dry-run)
                DRY_RUN=true
                shift
                ;;
            --check-secrets)
                # Generated files never hold secrets: the verifier reads its
                # tokens from BOURSE_* variables and refuses to start without
                # them. Accepted for the documented invocation.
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

# The verifier refuses to start unless every certificate source address is an
# IP or CIDR, and the TEST-NET-1 range is only ever a placeholder.
check_egress_ip() {
    if [[ -z "${VERIFIER_EGRESS_IP:-}" ]]; then
        return 1
    fi
    # A range wider than /24 (IPv4) or /48 (IPv6) would let the certificate be
    # used from addresses the operator does not control
    python3 -c 'import ipaddress, sys; n = ipaddress.ip_network(sys.argv[1], strict=False); sys.exit(1 if n.subnet_of(ipaddress.ip_network("192.0.2.0/24")) or n.prefixlen < (24 if n.version == 4 else 48) else 0)' "$VERIFIER_EGRESS_IP" 2>/dev/null
}

# Generate verifier configuration from the shared template
generate_verifier_config() {
    log_info "Generating verifier configuration"

    local config_file="$OUTPUT_DIR/verifier.toml"
    mkdir -p "$OUTPUT_DIR"

    if ! check_egress_ip; then
        log_error "VERIFIER_EGRESS_IP must be a real IP address or a CIDR range of /24 (IPv4) or /48 (IPv6) or narrower (not unset or in 192.0.2.0/24), got: ${VERIFIER_EGRESS_IP:-<unset>}"
        exit 1
    fi

    envsubst < "$SCRIPT_DIR/templates/verifier.toml.template" > "$config_file"

    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "[DRY-RUN] Would write verifier config to: $config_file"
        cat "$config_file"
    else
        log_success "Generated verifier config: $config_file"
    fi
}

# Generate systemd service files
generate_systemd_services() {
    log_info "Generating systemd service files"
    
    local services_dir="$OUTPUT_DIR/systemd"
    mkdir -p "$services_dir"
    
    # Single source: the unit under configs/systemd is what gets deployed
    cp "$SCRIPT_DIR/configs/systemd/basilica-verifier.service" "$services_dir/basilica-verifier.service"

    log_success "Generated systemd services in: $services_dir"
}

# Command: Generate configurations
cmd_generate() {
    log_header "Generating Service Configurations"
    load_env_config

    if [[ -n "$SERVICE" ]]; then
        case "$SERVICE" in
            verifier)
                generate_verifier_config
                ;;
            *)
                log_error "Unknown service: $SERVICE"
                exit 1
                ;;
        esac
    else
        generate_verifier_config
        generate_systemd_services
    fi

    log_success "Configuration generation completed"
}

# Command: Deploy configurations to servers
cmd_deploy() {
    log_header "Deploying Configurations"
    load_env_config
    
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "[DRY-RUN] Would deploy configurations to servers"
        return
    fi
    
    # Deploy verifier config
    log_info "Deploying verifier configuration"
    scp -P "$VERIFIER_PORT" "$OUTPUT_DIR/verifier.toml" \
        "$VERIFIER_USER@$VERIFIER_HOST:/tmp/verifier.toml"
    ssh -p "$VERIFIER_PORT" "$VERIFIER_USER@$VERIFIER_HOST" \
        "sudo mv /tmp/verifier.toml /etc/basilica/verifier.toml && sudo chown root:basilica /etc/basilica/verifier.toml && sudo chmod 640 /etc/basilica/verifier.toml"

    # Deploy systemd services
    if [[ -d "$OUTPUT_DIR/systemd" ]]; then
        log_info "Deploying systemd service files"
        
        for service_file in "$OUTPUT_DIR/systemd"/*.service; do
            local service_name=$(basename "$service_file")
            local target_host target_port target_user
            
            case "$service_name" in
                basilica-verifier.service)
                    target_host="$VERIFIER_HOST"
                    target_port="$VERIFIER_PORT"
                    target_user="$VERIFIER_USER"
                    ;;
                *)
                    continue
                    ;;
            esac
            
            scp -P "$target_port" "$service_file" "$target_user@$target_host:/tmp/"
            ssh -p "$target_port" "$target_user@$target_host" \
                "sudo mv /tmp/$service_name /etc/systemd/system/ && sudo systemctl daemon-reload"
        done
    fi
    
    log_success "Configuration deployment completed"
}

# Command: Validate configurations
cmd_validate() {
    log_header "Validating Configurations"
    load_env_config

    local errors=0

    # Validate config files exist
    for config in verifier.toml; do
        if [[ ! -f "$OUTPUT_DIR/$config" ]]; then
            log_error "Missing configuration file: $config"
            ((errors++))
        else
            log_success "Found configuration: $config"
        fi
    done

    # Validate environment variables are set
    local required_vars=("VERIFIER_HOST" "VERIFIER_EGRESS_IP" "BASILICA_API_ENDPOINT")
    for var in "${required_vars[@]}"; do
        if [[ -z "${!var}" ]]; then
            log_error "Missing required environment variable: $var"
            ((errors++))
        else
            log_success "Environment variable set: $var"
        fi
    done

    if [[ -n "${VERIFIER_EGRESS_IP:-}" ]] && ! check_egress_ip; then
        log_error "VERIFIER_EGRESS_IP must be a real IP address or CIDR range, got: $VERIFIER_EGRESS_IP"
        ((errors++))
    fi

    if [[ $errors -eq 0 ]]; then
        log_success "All configuration validations passed"
    else
        log_error "Configuration validation failed with $errors errors"
        exit 1
    fi
}

# Command: Create the node SSH CA on the verifier host
cmd_keys() {
    log_header "Managing the Node SSH CA"
    load_env_config

    local ca_key="/opt/basilica/data/ssh/node_ca"

    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "[DRY-RUN] Would run: basilica-verifier ssh-ca init --key-file $ca_key on $VERIFIER_HOST"
        return
    fi

    # `ssh-ca init` is the only way a CA is created and refuses to overwrite one
    log_info "Creating the node SSH CA on $VERIFIER_HOST"
    ssh -p "$VERIFIER_PORT" "$VERIFIER_USER@$VERIFIER_HOST" \
        "sudo install -d -m 0750 -o basilica -g basilica /opt/basilica/data && sudo install -d -m 0700 -o basilica -g basilica $(dirname "$ca_key") && sudo -u basilica basilica-verifier ssh-ca init --key-file $ca_key"

    log_success "Node SSH CA created. Back the key up offline; it is never copied to nodes or Veritas."
}

# Main function
main() {
    local command="${1:-help}"
    shift || true
    
    parse_args "$@"
    
    case "$command" in
        generate)
            cmd_generate
            ;;
        deploy)
            cmd_deploy
            ;;
        validate)
            cmd_validate
            ;;
        keys)
            cmd_keys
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