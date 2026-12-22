#!/bin/bash
# Basilica End-to-End Validation System
# Comprehensive validation of the complete Basilica infrastructure

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASILICA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/../lib/common.sh"

# Validation results tracking
VALIDATION_LOG="$BASILICA_ROOT/validation_results.log"
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

print_usage() {
    cat << EOF
validate.sh - Basilica End-to-End Infrastructure Validation

USAGE:
    validate.sh <COMMAND> [OPTIONS]

COMMANDS:
    all         Complete end-to-end validation workflow
    network     Network connectivity validation
    services    Service health and functionality validation
    workflow    Node directory sync and node SSH CA validation
    security    Security configuration validation
    performance Basic performance validation

OPTIONS:
    -e, --env ENV       Environment (production, staging, development)
    -v, --verbose       Verbose output with detailed test results
    -f, --fail-fast     Stop on first failure
    -r, --report        Generate detailed validation report
    -h, --help          Show this help message

EXAMPLES:
    validate.sh all --env production     # Complete validation
    validate.sh network                  # Network tests only
    validate.sh workflow --verbose       # Detailed workflow testing
    validate.sh services --fail-fast     # Stop on first service failure
    validate.sh all --report             # Generate validation report

VALIDATION COVERAGE:
    - Network connectivity of the verifier host (including the Basilica API)
    - Service health and API responsiveness
    - Node directory sync from the API
    - Node SSH CA custody and token handling
    - Security configuration compliance
    - Performance baseline validation
EOF
}

# Default values
ENVIRONMENT="production"
VERBOSE=false
FAIL_FAST=false
GENERATE_REPORT=false

# Parse arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -e|--env)
                ENVIRONMENT="$2"
                shift 2
                ;;
            -v|--verbose)
                VERBOSE=true
                shift
                ;;
            -f|--fail-fast)
                FAIL_FAST=true
                shift
                ;;
            -r|--report)
                GENERATE_REPORT=true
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

# Validation helper functions
validation_log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$VALIDATION_LOG"
}

run_test() {
    local test_name="$1"
    local test_command="$2"
    local test_description="$3"
    
    ((TOTAL_TESTS++))
    
    validation_log "TEST: $test_name - $test_description"
    
    if [[ "$VERBOSE" == "true" ]]; then
        log_info "Running: $test_name"
        log_info "Command: $test_command"
    fi
    
    if eval "$test_command" >/dev/null 2>&1; then
        validation_log "PASS: $test_name"
        ((PASSED_TESTS++))
        if [[ "$VERBOSE" == "true" ]]; then
            log_success "$test_name passed"
        fi
        return 0
    else
        validation_log "FAIL: $test_name"
        ((FAILED_TESTS++))
        log_error "$test_name failed"
        
        if [[ "$FAIL_FAST" == "true" ]]; then
            log_error "Stopping validation due to --fail-fast option"
            exit 1
        fi
        return 1
    fi
}

# Command: Complete end-to-end validation
cmd_all() {
    log_header "Basilica Complete Infrastructure Validation"
    validation_log "Starting complete validation for environment: $ENVIRONMENT"
    
    load_env_config
    
    # Run all validation suites
    cmd_network
    cmd_services
    cmd_security
    cmd_workflow
    cmd_performance
    
    # Generate summary
    generate_validation_summary
    
    if [[ "$GENERATE_REPORT" == "true" ]]; then
        generate_validation_report
    fi
    
    if [[ $FAILED_TESTS -eq 0 ]]; then
        log_success "All validation tests passed!"
        validation_log "VALIDATION COMPLETE: SUCCESS"
        return 0
    else
        log_error "Validation failed: $FAILED_TESTS/$TOTAL_TESTS tests failed"
        validation_log "VALIDATION COMPLETE: FAILED"
        return 1
    fi
}

# Command: Network validation
cmd_network() {
    log_header "Network Connectivity Validation"
    load_env_config
    
    # Service endpoint connectivity
    run_test "verifier_api_port" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'timeout 10 bash -c \"</dev/tcp/localhost/${VERIFIER_API_PORT:-8080}\"'" \
        "Verifier API port accessibility"
    
    # The verifier pulls the node directory from the API
    run_test "verifier_to_api" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'curl -s -o /dev/null --max-time 10 ${BASILICA_API_ENDPOINT}/health'" \
        "Verifier host can reach the Basilica API"
}

# Command: Service validation
cmd_services() {
    log_header "Service Health Validation"
    load_env_config
    
    # Service binary existence
    run_test "verifier_binary_exists" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test -f /opt/basilica/bin/basilica-verifier && test -x /opt/basilica/bin/basilica-verifier'" \
        "Verifier binary exists and is executable"
    
    # Configuration files
    run_test "verifier_config_exists" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test -f /etc/basilica/verifier.toml'" \
        "Verifier configuration file exists"
    
    # Systemd services
    run_test "verifier_service_enabled" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'systemctl is-enabled basilica-verifier'" \
        "Verifier systemd service is enabled"
    
    # Service health (if running)
    run_test "verifier_service_healthy" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'curl -sf http://localhost:${VERIFIER_API_PORT:-8080}/health'" \
        "Verifier service health endpoint responds"
    
    # Database connectivity
    run_test "verifier_database_accessible" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test -f /opt/basilica/data/verifier.db'" \
        "Verifier database file exists"
}

# Command: Security validation
cmd_security() {
    log_header "Security Configuration Validation"
    load_env_config
    
    # Node SSH CA custody: owner read only, never readable by others
    run_test "node_ca_key_permissions" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'stat -c \"%a\" /opt/basilica/data/ssh/node_ca | grep -q \"^400$\"'" \
        "Node SSH CA key is mode 0400"
    
    # Tokens come from the environment, never from the configuration file
    local token_check='! grep -Eqi "token *= *\"[^\"]+\"" /etc/basilica/verifier.toml'
    run_test "config_has_no_tokens" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST '$token_check'" \
        "Configuration file holds no token values"
    
    run_test "token_env_file_secure" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test ! -e /etc/basilica/verifier.env || stat -c \"%a\" /etc/basilica/verifier.env | grep -q \"^600$\"'" \
        "Token environment file is mode 0600"
    
    # Configuration file security
    run_test "config_files_secure" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'find /etc/basilica -name \"*.toml\" -exec stat -c \"%a\" {} \\; | grep -q \"^640$\"'" \
        "Configuration files have secure permissions (640)"
    
    # Firewall configuration
    run_test "firewall_enabled" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'ufw status | grep -q \"Status: active\"'" \
        "UFW firewall is enabled on the verifier"
    
    # Service user security
    run_test "basilica_user_exists" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'id basilica'" \
        "Basilica system user exists"
    
    run_test "basilica_user_no_shell" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'getent passwd basilica | grep -q \"/bin/false\"'" \
        "Basilica user has no shell access"
}

# Command: Workflow validation
cmd_workflow() {
    log_header "Node Directory and CA Validation"
    load_env_config
    
    # The verifier applied at least one directory snapshot and the last sync did not fail
    run_test "directory_snapshot_applied" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'sqlite3 -readonly /opt/basilica/data/verifier.db \"SELECT COUNT(*) FROM directory_sync WHERE id = 1\" | grep -q \"^1$\"'" \
        "Verifier has applied a node directory snapshot"
    
    run_test "directory_sync_no_error" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'sqlite3 -readonly /opt/basilica/data/verifier.db \"SELECT COUNT(*) FROM directory_sync WHERE id = 1 AND last_error IS NULL\" | grep -q \"^1$\"'" \
        "Last node directory sync reported no error"
    
    # The CA public line operators install on nodes can be served
    run_test "node_ca_present" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test -f /opt/basilica/data/ssh/node_ca'" \
        "Node SSH CA key exists"
    
    # Service discovery validation
    run_test "service_discovery_config" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'test -f /etc/basilica/basilica_discovery.conf'" \
        "Endpoint description is deployed"
}

# Command: Performance validation
cmd_performance() {
    log_header "Performance Validation"
    load_env_config
    
    # Basic performance tests
    run_test "verifier_response_time" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'timeout 10 curl -sf http://localhost:${VERIFIER_API_PORT:-8080}/health'" \
        "Verifier API responds within timeout"
    
    # System resource checks
    run_test "verifier_docker_functional" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'docker info'" \
        "Docker is functional on the verifier host"
    
    run_test "verifier_disk_space" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'df / | awk \"NR==2 {if(\\\$4 > 10000000) exit 0; else exit 1}\"'" \
        "Verifier host has sufficient disk space (>10GB)"
    
    # Memory and CPU checks
    run_test "system_memory_adequate" \
        "ssh -p $VERIFIER_PORT $VERIFIER_USER@$VERIFIER_HOST 'free -m | awk \"NR==2 {if(\\\$2 > 4000) exit 0; else exit 1}\"'" \
        "System has adequate memory (>4GB)"
}

# Generate validation summary
generate_validation_summary() {
    log_header "Validation Summary"
    
    echo ""
    echo "Total Tests: $TOTAL_TESTS"
    echo "Passed: $PASSED_TESTS"
    echo "Failed: $FAILED_TESTS"
    echo "Success Rate: $(( PASSED_TESTS * 100 / TOTAL_TESTS ))%"
    echo ""
    
    validation_log "SUMMARY: $PASSED_TESTS/$TOTAL_TESTS tests passed ($(( PASSED_TESTS * 100 / TOTAL_TESTS ))%)"
    
    if [[ $FAILED_TESTS -gt 0 ]]; then
        echo "Failed tests:"
        grep "^FAIL:" "$VALIDATION_LOG" | sed 's/^.*FAIL: /- /'
    fi
}

# Generate detailed validation report
generate_validation_report() {
    local report_file="$BASILICA_ROOT/validation_report_$(date +%Y%m%d_%H%M%S).md"
    
    log_info "Generating detailed validation report: $report_file"
    
    cat > "$report_file" << EOF
# Basilica Infrastructure Validation Report

**Date**: $(date)
**Environment**: $ENVIRONMENT
**Total Tests**: $TOTAL_TESTS
**Passed Tests**: $PASSED_TESTS
**Failed Tests**: $FAILED_TESTS
**Success Rate**: $(( PASSED_TESTS * 100 / TOTAL_TESTS ))%

## Environment Configuration

- **Verifier**: $VERIFIER_USER@$VERIFIER_HOST:$VERIFIER_PORT

## Test Results

### Passed Tests
EOF
    
    grep "^PASS:" "$VALIDATION_LOG" | sed 's/^.*PASS: /- /' >> "$report_file"
    
    if [[ $FAILED_TESTS -gt 0 ]]; then
        cat >> "$report_file" << EOF

### Failed Tests
EOF
        grep "^FAIL:" "$VALIDATION_LOG" | sed 's/^.*FAIL: /- /' >> "$report_file"
    fi
    
    cat >> "$report_file" << EOF

## Recommendations

EOF
    
    # Add recommendations based on failures
    if [[ $FAILED_TESTS -gt 0 ]]; then
        cat >> "$report_file" << EOF
Based on the failed tests, consider the following actions:

1. **Network Issues**: Check firewall configurations and network connectivity
2. **Service Issues**: Verify service configurations and restart if necessary
3. **Directory Issues**: Check the directory token and the API allowlist for the verifier
4. **Performance Issues**: Check system resources and optimize configurations

For detailed troubleshooting, review the validation log: $VALIDATION_LOG
EOF
    else
        cat >> "$report_file" << EOF
All validation tests passed successfully. The Basilica infrastructure is properly configured and operational.

**Next Steps**:
1. Begin production operations
2. Set up monitoring and alerting
3. Schedule regular validation runs
4. Implement backup and disaster recovery procedures
EOF
    fi
    
    log_success "Validation report generated: $report_file"
}

# Main function
main() {
    local command="${1:-help}"
    shift || true
    
    parse_args "$@"
    
    # Initialize validation log
    echo "=== Basilica Validation Started at $(date) ===" > "$VALIDATION_LOG"
    
    case "$command" in
        all)
            cmd_all
            ;;
        network)
            load_env_config
            cmd_network
            generate_validation_summary
            ;;
        services)
            load_env_config
            cmd_services
            generate_validation_summary
            ;;
        security)
            load_env_config
            cmd_security
            generate_validation_summary
            ;;
        workflow)
            load_env_config
            cmd_workflow
            generate_validation_summary
            ;;
        performance)
            load_env_config
            cmd_performance
            generate_validation_summary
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