#!/bin/bash
set -euo pipefail

SERVICES=""
VERIFIER_USER=""
VERIFIER_HOST=""
VERIFIER_PORT=""
FOLLOW_LOGS=false
HEALTH_CHECK=false
TIMEOUT=60
VERITAS_BINARIES_DIR=""

usage() {
    cat <<EOF2
Usage: $0 [OPTIONS]

Deploy the Basilica verifier to a remote server.

OPTIONS:
    -s, --services SERVICES      Services to deploy: verifier or 'all'
    -v, --verifier USER@HOST:PORT     Verifier server connection
    -f, --follow-logs                Stream logs after deployment
    -c, --health-check               Perform health checks on service endpoints
    -t, --timeout SECONDS           SSH timeout (default: 60)
    -b, --veritas-binaries DIR       Directory containing veritas binaries to deploy
    -h, --help                       Show this help

EXAMPLES:
    # Deploy the verifier
    $0 -s all -v root@64.247.196.98:9001

    # Deploy the verifier with health checks
    $0 -s verifier -v root@64.247.196.98:9001 -c

    # Deploy the verifier and follow logs
    $0 -s all -v root@64.247.196.98:9001 -f

    # Deploy the verifier with veritas binaries
    $0 -s verifier -v root@64.247.196.98:9001 -b ../veritas/binaries
EOF2
    exit 1
}

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

deploy_service() {
    local service="$1"
    log "Deploying $service using service-specific script"

    local deploy_script="./scripts/$service/deploy.sh"
    if [[ ! -f "$deploy_script" ]]; then
        log "ERROR: Deploy script $deploy_script not found"
        exit 1
    fi

    local server_arg=""
    local deploy_args=()

    case $service in
        verifier)
            server_arg="$VERIFIER_USER@$VERIFIER_HOST:$VERIFIER_PORT"
            ;;
    esac

    deploy_args+=("-s" "$server_arg")
    deploy_args+=("-t" "$TIMEOUT")

    if [[ "$FOLLOW_LOGS" == "true" ]]; then
        deploy_args+=("-f")
    fi

    if [[ "$HEALTH_CHECK" == "true" ]]; then
        deploy_args+=("--health-check")
    fi

    if [[ -n "$VERITAS_BINARIES_DIR" && ("$service" == "verifier") ]]; then
        deploy_args+=("-b" "$VERITAS_BINARIES_DIR")
    fi

    log "Executing: $deploy_script ${deploy_args[*]}"
    "$deploy_script" "${deploy_args[@]}"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -s|--services)
            SERVICES="$2"
            shift 2
            ;;
        -v|--verifier)
            IFS='@' read -r VERIFIER_USER temp <<< "$2"
            IFS=':' read -r VERIFIER_HOST VERIFIER_PORT <<< "$temp"
            shift 2
            ;;
        -f|--follow-logs)
            FOLLOW_LOGS=true
            shift
            ;;
        -c|--health-check)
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

if [[ -z "$SERVICES" ]]; then
    echo "ERROR: Services parameter required (-s)"
    usage
fi

if [[ "$SERVICES" == "all" ]]; then
    SERVICES="verifier"
fi

IFS=',' read -ra SERVICE_LIST <<< "$SERVICES"

for service in "${SERVICE_LIST[@]}"; do
    case $service in
        verifier)
            if [[ -z "$VERIFIER_USER" || -z "$VERIFIER_HOST" || -z "$VERIFIER_PORT" ]]; then
                echo "ERROR: Verifier connection required for verifier deployment (-v)"
                exit 1
            fi
            ;;
        *)
            echo "ERROR: Unknown service: $service"
            exit 1
            ;;
    esac
done

log "Building services: ${SERVICE_LIST[*]}"
for service in "${SERVICE_LIST[@]}"; do
    if [[ ! -f "scripts/$service/build.sh" ]]; then
        log "ERROR: Build script scripts/$service/build.sh not found"
        exit 1
    fi
    log "Building $service..."
    ./scripts/$service/build.sh
done

for service in "${SERVICE_LIST[@]}"; do
    deploy_service "$service"
done

log "Deployment completed successfully"
