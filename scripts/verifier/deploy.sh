#!/bin/bash
set -euo pipefail

SERVICE="verifier"
SERVER_USER=""
SERVER_HOST=""
SERVER_PORT=""
DEPLOY_MODE="binary"
CONFIG_FILE="config/verifier.correct.toml"
FOLLOW_LOGS=false
HEALTH_CHECK=false
TIMEOUT=60
VERITAS_BINARIES_DIR=""

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Deploy Basilica verifier component to remote server.

OPTIONS:
    -s, --server USER@HOST:PORT      Server connection
    -d, --deploy-mode MODE           Deployment mode: binary, systemd (default: binary)
    -c, --config FILE                Config file path (default: config/verifier.correct.toml)
    -f, --follow-logs                Stream logs after deployment
    --health-check                   Perform health checks on service endpoints
    -t, --timeout SECONDS           SSH timeout (default: 60)
    -b, --veritas-binaries DIR       Directory containing veritas binaries to deploy
    -h, --help                       Show this help

DEPLOYMENT MODES:
    binary   - Deploy binary with nohup (default)
    systemd  - Deploy binary with systemd service management

EXAMPLES:
    # Deploy verifier with binary mode (default)
    $0 -s root@64.247.196.98:9001

    # Deploy verifier with systemd
    $0 -s root@64.247.196.98:9001 -d systemd

    # Deploy with custom config
    $0 -s root@64.247.196.98:9001 -c config/verifier.prod.toml

    # Deploy with health checks
    $0 -s root@64.247.196.98:9001 --health-check

    # Deploy with veritas binaries
    $0 -s root@64.247.196.98:9001 -b ../veritas/binaries
EOF
    exit 1
}

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}


ssh_cmd() {
    local cmd="$1"
    ssh -o ConnectTimeout=30 "$SERVER_USER@$SERVER_HOST" -p "$SERVER_PORT" "$cmd"
}

scp_file() {
    local src="$1"
    local dest="$2"
    scp -o ConnectTimeout=30 -P "$SERVER_PORT" "$src" "$SERVER_USER@$SERVER_HOST:$dest"
}

validate_config() {
    if [[ ! -f "$CONFIG_FILE" ]]; then
        log "ERROR: Config file not found: $CONFIG_FILE"
        exit 1
    fi
    log "Using config file: $CONFIG_FILE"
}

build_service() {
    log "Building verifier..."
    if [[ ! -f "scripts/verifier/build.sh" ]]; then
        log "ERROR: Build script scripts/verifier/build.sh not found"
        exit 1
    fi

    # Build with veritas binaries if specified
    if [[ -n "$VERITAS_BINARIES_DIR" ]]; then
        ./scripts/verifier/build.sh --veritas-binaries "$VERITAS_BINARIES_DIR"
    else
        ./scripts/verifier/build.sh
    fi

    if [[ ! -f "./basilica-verifier" ]]; then
        log "ERROR: Binary ./basilica-verifier not found after build"
        exit 1
    fi
}

deploy_veritas_binaries() {
    local binaries_dir="${VERITAS_BINARIES_DIR:-./bin}"

    if [[ ! -d "$binaries_dir" ]]; then
        log "ERROR: Veritas binaries directory does not exist: $binaries_dir"
        exit 1
    fi

    local executor_binary="$binaries_dir/basilica-veritas-executor"
    local verifier_binary="$binaries_dir/basilica-veritas-verifier"

    if [[ ! -f "$executor_binary" ]]; then
        log "ERROR: basilica-veritas-executor not found at: $executor_binary"
        exit 1
    fi

    if [[ ! -f "$verifier_binary" ]]; then
        log "ERROR: basilica-veritas-verifier not found at: $verifier_binary"
        exit 1
    fi

    log "Deploying veritas binaries to verifier"
    ssh_cmd "mkdir -p /opt/basilica/bin"

    scp_file "$executor_binary" "/opt/basilica/bin/basilica-veritas-executor"
    scp_file "$verifier_binary" "/opt/basilica/bin/basilica-veritas-verifier"

    ssh_cmd "chmod +x /opt/basilica/bin/basilica-veritas-executor /opt/basilica/bin/basilica-veritas-verifier"

    log "Veritas binaries deployed successfully"
}

deploy_binary() {
    log "Deploying verifier in binary mode"

    log "Stopping existing verifier processes"
    ssh -o ConnectTimeout=5 "$SERVER_USER@$SERVER_HOST" -p "$SERVER_PORT" "pkill -f '/opt/basilica/basilica-verifier' 2>/dev/null || true" || log "WARNING: Could not connect to stop verifier processes"

    sleep 2

    # Force kill with shorter timeout
    ssh -o ConnectTimeout=5 "$SERVER_USER@$SERVER_HOST" -p "$SERVER_PORT" "pkill -9 -f '/opt/basilica/basilica-verifier' 2>/dev/null || true" || log "WARNING: Could not connect for force kill"

    sleep 3

    log "Removing old verifier files"
    ssh_cmd "cp /opt/basilica/basilica-verifier /opt/basilica/basilica-verifier.backup 2>/dev/null || true"

    # Try to move the current binary out of the way to avoid "Text file busy"
    ssh_cmd "mv /opt/basilica/basilica-verifier /opt/basilica/basilica-verifier.old 2>/dev/null || true"

    scp_file "basilica-verifier" "/opt/basilica/basilica-verifier"
    ssh_cmd "chmod +x /opt/basilica/basilica-verifier"

    log "Creating directories for verifier"
    ssh_cmd "mkdir -p /opt/basilica/config"
    scp_file "$CONFIG_FILE" "/opt/basilica/config/verifier.toml"

    ssh_cmd "mkdir -p /opt/basilica/data && chmod 755 /opt/basilica/data"

    # Deploy veritas binaries if specified
    deploy_veritas_binaries

    # The service tokens (BOURSE_*) live in /etc/basilica/verifier.env; without them the
    # verifier fails closed, so refuse to start when the file is missing.
    if ! ssh_cmd "test -r /etc/basilica/verifier.env"; then
        log "ERROR: /etc/basilica/verifier.env is missing or unreadable on the server"
        exit 1
    fi
    local start_cmd="cd /opt/basilica && set -a && . /etc/basilica/verifier.env && set +a && RUST_LOG=debug nohup /opt/basilica/basilica-verifier --config config/verifier.toml start > verifier.log 2>&1 &"

    log "Starting verifier"
    ssh -o ConnectTimeout=5 "$SERVER_USER@$SERVER_HOST" -p "$SERVER_PORT" "$start_cmd" || true

    sleep 5
    if ssh_cmd "pgrep -f /opt/basilica/basilica-verifier > /dev/null"; then
        log "Verifier started successfully"
    else
        log "ERROR: Verifier failed to start"
        ssh_cmd "tail -10 /opt/basilica/verifier.log"
        exit 1
    fi
}

deploy_systemd() {
    log "Deploying verifier in systemd mode"

    log "Stopping existing verifier service"
    ssh_cmd "systemctl stop basilica-verifier 2>/dev/null || true"

    log "Removing old verifier files"
    ssh_cmd "cp /opt/basilica/basilica-verifier /opt/basilica/basilica-verifier.backup 2>/dev/null || true"
    ssh_cmd "mv /opt/basilica/basilica-verifier /opt/basilica/basilica-verifier.old 2>/dev/null || true"

    scp_file "basilica-verifier" "/opt/basilica/basilica-verifier"
    ssh_cmd "chmod +x /opt/basilica/basilica-verifier"

    log "Creating directories for verifier"
    ssh_cmd "mkdir -p /opt/basilica/config"
    scp_file "$CONFIG_FILE" "/opt/basilica/config/verifier.toml"

    ssh_cmd "mkdir -p /opt/basilica/data && chmod 755 /opt/basilica/data"

    # Deploy veritas binaries if specified
    deploy_veritas_binaries

    log "Installing systemd service"
    if [[ ! -f "scripts/verifier/systemd/basilica-verifier.service" ]]; then
        log "ERROR: Systemd service file not found: scripts/verifier/systemd/basilica-verifier.service"
        exit 1
    fi

    scp_file "scripts/verifier/systemd/basilica-verifier.service" "/etc/systemd/system/"
    ssh_cmd "systemctl daemon-reload"
    ssh_cmd "systemctl enable basilica-verifier"

    log "Starting verifier service"
    ssh_cmd "systemctl start basilica-verifier"

    sleep 5
    if ssh_cmd "systemctl is-active basilica-verifier --quiet"; then
        log "Verifier service started successfully"
    else
        log "ERROR: Verifier service failed to start"
        ssh_cmd "journalctl -u basilica-verifier --lines=20 --no-pager"
        exit 1
    fi
}

deploy_service() {
    case "$DEPLOY_MODE" in
        binary)
            deploy_binary
            ;;
        systemd)
            deploy_systemd
            ;;
        *)
            log "ERROR: Unknown deployment mode: $DEPLOY_MODE"
            exit 1
            ;;
    esac
}

health_check_service() {
    case "$DEPLOY_MODE" in
        binary)
            if ssh_cmd "pgrep -f /opt/basilica/basilica-verifier > /dev/null"; then
                local port=$(ssh_cmd "grep '^port = ' /opt/basilica/config/verifier.toml | cut -d' ' -f3")
                log "Verifier running (port $port)"
            else
                log "Verifier not running"
            fi
            ;;
        systemd)
            if ssh_cmd "systemctl is-active basilica-verifier --quiet"; then
                local port=$(ssh_cmd "grep '^port = ' /opt/basilica/config/verifier.toml | cut -d' ' -f3")
                log "Verifier service active (port $port)"
            else
                log "Verifier service not active"
            fi
            ;;
    esac
}

follow_logs_service() {
    log "Following logs for verifier"
    case "$DEPLOY_MODE" in
        binary)
            ssh_cmd "tail -f /opt/basilica/verifier.log"
            ;;
        systemd)
            ssh_cmd "journalctl -u basilica-verifier -f"
            ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -s|--server)
            IFS='@' read -r SERVER_USER temp <<< "$2"
            IFS=':' read -r SERVER_HOST SERVER_PORT <<< "$temp"
            shift 2
            ;;
        -d|--deploy-mode)
            DEPLOY_MODE="$2"
            if [[ "$DEPLOY_MODE" != "binary" && "$DEPLOY_MODE" != "systemd" ]]; then
                echo "ERROR: Invalid deployment mode: $DEPLOY_MODE. Must be binary or systemd"
                exit 1
            fi
            shift 2
            ;;
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -f|--follow-logs)
            FOLLOW_LOGS=true
            shift
            ;;
        --health-check)
            HEALTH_CHECK=true
            shift
            ;;
        -t|--timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        -b|--veritas-binaries)
            VERITAS_BINARIES_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "ERROR: Unknown option: $1"
            usage
            ;;
    esac
done

if [[ -z "$SERVER_USER" || -z "$SERVER_HOST" || -z "$SERVER_PORT" ]]; then
    echo "ERROR: Server connection required (-s)"
    usage
fi

log "Deployment mode: $DEPLOY_MODE"
validate_config

log "Building verifier"
build_service

deploy_service

if [[ "$HEALTH_CHECK" == "true" ]]; then
    log "Running health check on verifier"
    health_check_service
fi

log "Deployment completed successfully"

if [[ "$FOLLOW_LOGS" == "true" ]]; then
    follow_logs_service
fi
