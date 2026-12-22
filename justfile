# Basilica Justfile - Public repo (verifier, cli, sdk)
# Run `just --list` to see all available commands

# Install development tools
install-dev-tools:
    cargo install cargo-audit cargo-deny cargo-license

# =============================================================================
# FORMATTING & LINTING
# =============================================================================

# Format all code
fmt:
    cargo fmt --all

# Check if code is formatted (CI style)
fmt-check:
    cargo fmt --all -- --check

# Fix linting issues and format code
fix:
    #!/usr/bin/env bash
    cargo clippy --fix --allow-dirty --workspace --all-targets
    cargo clippy --workspace --all-targets -- -D warnings
    cargo fmt --all

# Lint workspace packages
lint: fmt-check
    cargo clippy --workspace --all-targets -- -D warnings

# =============================================================================
# TEST COMMANDS
# =============================================================================

# Run tests
test-run *ARGS:
    #!/usr/bin/env bash
    chmod +x scripts/test/run.sh
    ./scripts/test/run.sh {{ARGS}}

# Verify test implementation
test-verify:
    #!/usr/bin/env bash
    chmod +x scripts/test/verify.sh
    ./scripts/test/verify.sh

# Show test statistics
test-stats *ARGS:
    #!/usr/bin/env bash
    chmod +x scripts/test/stats.sh
    ./scripts/test/stats.sh {{ARGS}}

# =============================================================================
# WORKSPACE COMMANDS
# =============================================================================

# Build workspace
build:
    cargo build --workspace

# Build workspace (release)
build-release:
    cargo build --release --workspace

# Test workspace
test:
    cargo test --workspace

# Check workspace
check:
    cargo check --workspace

# Test with coverage
cov:
    #!/usr/bin/env bash
    cargo install cargo-tarpaulin 2>/dev/null || true
    cargo tarpaulin --workspace --out Html --output-dir target/coverage

# Clean workspace
clean:
    cargo clean
    rm -f *.log

# =============================================================================
# SECURITY & QUALITY
# =============================================================================

# Run security audit
audit:
    cargo audit

# =============================================================================
# DOCKER BUILDS
# =============================================================================

# Build all local Docker images
docker-build-all TAG="latest":
    #!/usr/bin/env bash
    TAG="{{TAG}}" ./scripts/build-images.sh

# Build verifier Docker image
docker-build-verifier TAG="latest":
    #!/usr/bin/env bash
    set -euo pipefail
    chmod +x scripts/verifier/build.sh
    CLEAN_TAG="{{TAG}}"
    if [[ "$CLEAN_TAG" == TAG=* ]]; then CLEAN_TAG="${CLEAN_TAG#TAG=}"; fi
    ./scripts/verifier/build.sh --image-name basilica/verifier --image-tag "$CLEAN_TAG"

# =============================================================================
# DEPLOYMENT COMMANDS
# =============================================================================

# Deploy verifier to remote server
deploy-verifier HOST PORT="22":
    #!/usr/bin/env bash
    chmod +x scripts/verifier/deploy.sh
    ./scripts/verifier/deploy.sh {{HOST}} {{PORT}}

# Set docker compose command (use v2 by default)
docker_compose := "docker compose"

# Build docker compose services
docker-compose-build:
    docker compose -f docker/docker-compose.yml build

# Start services with GPU support
docker-up:
    docker compose -f docker/docker-compose.yml up -d

# Stop all services
docker-down:
    docker compose -f docker/docker-compose.yml down

# =============================================================================
# CI SHORTCUTS
# =============================================================================

# Trigger CI on current branch
ci-run REF="":
    #!/usr/bin/env bash
    if ! command -v gh >/dev/null 2>&1; then
        echo "GitHub CLI (gh) is not installed. Install from https://cli.github.com/" >&2
        exit 1
    fi
    if [[ -z "{{REF}}" ]]; then
        REF=$(git rev-parse --abbrev-ref HEAD)
    else
        REF={{REF}}
    fi
    echo "Triggering CI workflow on ref $REF"
    gh workflow run ci.yml -r "$REF"

# View logs for all services
docker-logs:
    docker compose -f docker/docker-compose.yml logs -f

# View logs for specific service
docker-logs-service service:
    docker compose -f docker/docker-compose.yml logs -f {{service}}

# Rebuild and restart services
docker-restart:
    @just docker-down
    @just docker-compose-build
    @just docker-up

# Clean up docker resources
docker-clean:
    docker compose -f docker/docker-compose.yml down -v
    docker system prune -f

# =============================================================================
# DOCUMENTATION
# =============================================================================

# Build documentation
docs:
    cargo doc --workspace --no-deps --document-private-items

# Open documentation
docs-open:
    cargo doc --workspace --no-deps --document-private-items --open

# =============================================================================
# PYTHON SDK
# =============================================================================

# Develop Python SDK (install in editable mode with auto-generated stubs)
develop-python:
    #!/usr/bin/env bash

    # Create venv if needed
    if [ ! -d ".venv" ]; then
        echo "Creating virtual environment..."
        uv venv
    fi

    # Install Python SDK in editable mode
    echo "Installing Python SDK..."
    uv pip install -e crates/basilica-sdk-python

    # Generate type stubs
    echo "Generating type stubs..."
    cd crates/basilica-sdk-python

    # Set PYTHONHOME for pyo3 stub generator to find Python's standard library
    export PYTHONHOME=$(python3 -c "import sys; print(sys.base_prefix)")
    cargo run --bin stub_gen --features stub-gen

    echo "Python SDK installed with type stubs"
    echo "Stub file generated at: python/basilica/_basilica.pyi"
    echo "Virtual environment: .venv (root directory)"

# =============================================================================
# SHOW HELP
# =============================================================================

# Show help
default:
    @just --list
