#!/bin/bash
set -e

# Quick start script for the Basilica verifier

echo "Basilica Quick Start Script"
echo "=========================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check prerequisites
check_prerequisites() {
    echo -e "${YELLOW}Checking prerequisites...${NC}"

    # Check Docker
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}Docker is not installed. Please install Docker first.${NC}"
        exit 1
    fi

    echo -e "${GREEN}Prerequisites check complete!${NC}"
}

# Build the verifier if needed
build_verifier() {
    if [ ! -f "target/release/basilica-verifier" ]; then
        echo -e "${YELLOW}Building verifier...${NC}"
        cargo build --release -p basilica-verifier
    fi
}

# Create default configuration
create_default_config() {
    local config_dir="config"

    mkdir -p $config_dir

    if [ ! -f "$config_dir/verifier.toml" ]; then
        echo -e "${YELLOW}Creating default verifier configuration...${NC}"
        build_verifier
        ./target/release/basilica-verifier gen-config --output "$config_dir/verifier.toml"
        echo -e "${GREEN}Created $config_dir/verifier.toml${NC}"
    fi
}

# The verifier reads its service tokens from the environment and refuses to
# serve without them. Tokens are never written to the configuration file.
check_tokens() {
    local missing=false
    for var in BOURSE_DIRECTORY_TOKEN BOURSE_LEDGER_TOKEN BOURSE_VERIFIER_API_TOKEN; do
        if [ -z "${!var:-}" ]; then
            echo -e "${RED}$var is not set.${NC}"
            missing=true
        fi
    done
    if [ "$missing" = true ]; then
        echo "Export the service tokens issued for this verifier, then run again."
        exit 1
    fi
}

# The verifier refuses to start without its node SSH CA. Creating a CA is a
# deliberate act (its public key goes into every node's setup line), so this
# script stops and says how instead of minting one.
check_ssh_ca() {
    if ! grep -q '^ssh_user_ca_key_file' config/verifier.toml; then
        echo -e "${RED}config/verifier.toml names no node SSH CA.${NC}"
        echo "Create one, then set ssh.ssh_user_ca_key_file and ssh.cert_source_addresses"
        echo "(or ssh.allow_any_source_address for a local run) in config/verifier.toml:"
        echo "  ./target/release/basilica-verifier ssh-ca init --key-file data/ssh/node_ca"
        exit 1
    fi
}

# Run verifier
run_verifier() {
    echo -e "${YELLOW}Starting Basilica Verifier...${NC}"

    create_default_config
    check_tokens
    check_ssh_ca

    # Create data directory
    mkdir -p data

    build_verifier

    # Run verifier
    echo -e "${GREEN}Starting verifier on port 8080...${NC}"
    ./target/release/basilica-verifier --config config/verifier.toml start
}

# Run with Docker
run_docker() {
    echo -e "${YELLOW}Building and running verifier with Docker...${NC}"

    create_default_config
    check_tokens

    # Build Docker image
    ./scripts/verifier/build.sh --no-extract

    # Stop existing container if any
    docker stop basilica-verifier 2>/dev/null || true
    docker rm basilica-verifier 2>/dev/null || true

    # Run container; the tokens are passed by name so their values stay out of the command line
    docker run -d \
        --name basilica-verifier \
        -p 8080:8080 \
        -v "$(pwd)/config/verifier.toml:/app/verifier.toml:ro" \
        -v "$(pwd)/data:/app/data" \
        -e BOURSE_DIRECTORY_TOKEN \
        -e BOURSE_LEDGER_TOKEN \
        -e BOURSE_VERIFIER_API_TOKEN \
        basilica/verifier:latest \
        --config /app/verifier.toml start

    echo -e "${GREEN}Verifier started! Check logs with: docker logs basilica-verifier${NC}"
}

# Show usage
usage() {
    echo "Usage: $0 [OPTIONS] <SERVICE>"
    echo ""
    echo "SERVICE:"
    echo "  verifier   Run the verifier service"
    echo ""
    echo "OPTIONS:"
    echo "  --docker   Run services in Docker containers"
    echo "  --help     Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 verifier                 # Run verifier directly"
    echo "  $0 --docker verifier        # Run verifier in Docker"
}

# Main script logic
main() {
    local use_docker=false
    local service=""

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --docker)
                use_docker=true
                shift
                ;;
            --help)
                usage
                exit 0
                ;;
            verifier)
                service=$1
                shift
                ;;
            *)
                echo -e "${RED}Unknown option: $1${NC}"
                usage
                exit 1
                ;;
        esac
    done

    if [ -z "$service" ]; then
        echo -e "${RED}Error: No service specified${NC}"
        usage
        exit 1
    fi

    # Check prerequisites
    check_prerequisites

    # Run services
    if [ "$use_docker" = true ]; then
        run_docker
    else
        run_verifier
    fi
}

# Run main function
main "$@"
