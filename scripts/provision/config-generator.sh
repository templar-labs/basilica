#!/bin/bash
# Configuration generator for Basilica services

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../lib/common.sh"

# SSH wrapper not needed for dynamic discovery
# If ssh-wrapper.sh exists, source it for backward compatibility
if [[ -f "$SCRIPT_DIR/../lib/ssh-wrapper.sh" ]]; then
    source "$SCRIPT_DIR/../lib/ssh-wrapper.sh"
fi

TEMPLATE_DIR="$SCRIPT_DIR/templates"
CONFIG_OUTPUT_DIR="${CONFIG_OUTPUT_DIR:-$BASILICA_ROOT}"

# Generate configuration from template using envsubst
generate_config() {
    local template_file="$1"
    local output_file="$2"
    local env_file="$3"
    
    if [[ ! -f "$template_file" ]]; then
        log_error "Template not found: $template_file"
        return 1
    fi
    
    if [[ ! -f "$env_file" ]]; then
        log_error "Environment file not found: $env_file"
        return 1
    fi
    
    log_info "Generating config from $(basename "$template_file")"
    
    # Load template defaults first, then the environment file on top, so an
    # environment only has to set what differs from the template
    local defaults_file="$SCRIPT_DIR/environments/template.conf"
    set -a
    source "$defaults_file"
    source "$env_file"
    set +a

    # Certificates are bound to this address, so the TEST-NET-1 placeholder (or an
    # unset/non-IP value) must never be rendered into a config
    if ! python3 -c 'import ipaddress, sys; n = ipaddress.ip_network(sys.argv[1], strict=False); sys.exit(1 if n.subnet_of(ipaddress.ip_network("192.0.2.0/24")) else 0)' "${VERIFIER_EGRESS_IP:-}" 2>/dev/null; then
        log_error "VERIFIER_EGRESS_IP must be a real IP address or CIDR range (not unset or in 192.0.2.0/24), got: ${VERIFIER_EGRESS_IP:-<unset>}"
        return 1
    fi

    # Use envsubst to replace variables
    envsubst < "$template_file" > "$output_file"
    
    # Validate the generated config
    validate_toml "$output_file" || {
        log_error "Generated configuration is invalid"
        rm -f "$output_file"
        return 1
    }
    
    log_success "Generated: $output_file"
}

# Validate TOML file
validate_toml() {
    local file="$1"
    
    # Skip validation if python3 or toml module not available
    if ! command -v python3 &> /dev/null; then
        log_warning "Python3 not found, skipping TOML validation"
        return 0
    fi
    
    # Try to parse the TOML file
    python3 -c "
import sys
try:
    import toml
    with open('$file', 'r') as f:
        toml.load(f)
    sys.exit(0)
except ImportError:
    print('TOML module not installed, skipping validation', file=sys.stderr)
    sys.exit(0)
except Exception as e:
    print(f'TOML validation error: {e}', file=sys.stderr)
    sys.exit(1)
" 2>&1

    return $?
}

# Generate all configurations
generate_all_configs() {
    local env="${1:-production}"
    local env_file="$SCRIPT_DIR/environments/${env}.conf"
    
    if [[ ! -f "$env_file" ]]; then
        log_error "Environment file not found: $env_file"
        return 1
    fi
    
    log_header "Generating configurations for $env environment"
    
    # Generate verifier config
    generate_config \
        "$TEMPLATE_DIR/verifier.toml.template" \
        "$CONFIG_OUTPUT_DIR/verifier.toml" \
        "$env_file" || return 1
    
    log_success "All configurations generated successfully"
}

# Main function
main() {
    local command="${1:-help}"
    shift || true
    
    case "$command" in
        all)
            generate_all_configs "$@"
            ;;
        verifier)
            generate_config \
                "$TEMPLATE_DIR/verifier.toml.template" \
                "$CONFIG_OUTPUT_DIR/verifier.toml" \
                "$SCRIPT_DIR/environments/${1:-production}.conf"
            ;;
        help|*)
            cat << EOF
Basilica Configuration Generator

Usage: config-generator.sh <command> [environment]

Commands:
    all         Generate all service configurations
    verifier    Generate verifier configuration only

Environment:
    production  Production environment (default)
    staging     Staging environment
    testnet     Testnet environment

Examples:
    config-generator.sh all production
    config-generator.sh verifier staging
    config-generator.sh verifier testnet
EOF
            ;;
    esac
}

main "$@"