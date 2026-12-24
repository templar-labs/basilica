# syntax=docker/dockerfile:1
FROM rust:1.98.1-bookworm@sha256:93ce27a88655056a51dbdd8f5f2d7ddc071c7b0070fb288a37b5a285fc83971e AS builder

# Install system dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    build-essential \
    protobuf-compiler \
    libfuse3-dev \
    fuse3 \
    && rm -rf /var/lib/apt/lists/*

# Install rustfmt for code formatting
RUN rustup component add rustfmt

WORKDIR /workspace

# Copy workspace files
COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/

# Fetch dependencies with cache mount
RUN --mount=type=cache,target=/usr/local/cargo/registry,id=basilica-cargo-registry \
    --mount=type=cache,target=/usr/local/cargo/git,id=basilica-cargo-git \
    cargo fetch --locked

# Build arguments
ARG BUILD_MODE=release
ARG FEATURES=""

# Set environment variables to reduce build size and use less disk space
ENV CARGO_TARGET_DIR=/tmp/target
ENV CARGO_INCREMENTAL=0
ENV RUST_BACKTRACE=1
# Add retry configuration for network operations during build
ENV CARGO_NET_RETRY=10
ENV CARGO_HTTP_TIMEOUT=120

# Build the verifier directly (workspace should resolve dependencies)
# Use cache mounts for cargo registry and target to speed up rebuilds
RUN --mount=type=cache,target=/usr/local/cargo/registry,id=basilica-cargo-registry \
    --mount=type=cache,target=/usr/local/cargo/git,id=basilica-cargo-git \
    --mount=type=cache,target=/tmp/target,id=basilica-cargo-target \
    if [ "$BUILD_MODE" = "release" ]; then \
        if [ -n "$FEATURES" ]; then \
            cargo build --locked --release -p basilica-verifier --bin basilica-verifier --features "$FEATURES"; \
        else \
            cargo build --locked --release -p basilica-verifier --bin basilica-verifier; \
        fi; \
    else \
        if [ -n "$FEATURES" ]; then \
            cargo build --locked -p basilica-verifier --bin basilica-verifier --features "$FEATURES"; \
        else \
            cargo build --locked -p basilica-verifier --bin basilica-verifier; \
        fi; \
    fi && \
    # Copy binary out of cache mount to a regular layer
    cp /tmp/target/${BUILD_MODE}/basilica-verifier /workspace/basilica-verifier

# Runtime image
FROM nvidia/cuda:13.4.2-runtime-ubuntu24.04@sha256:6eb1cce4caa426c4aea6c7f05b8c6acbc6972341f18276676d35399975d9fc54

# Install runtime dependencies
RUN apt-get update && \
    apt-get install -y --only-upgrade gnupg && \
    apt-get install -y \
    libssl3 \
    ca-certificates \
    curl \
    libsqlite3-0 \
    openssh-client \
    libfuse3-3 \
    fuse3 \
    && rm -rf /var/lib/apt/lists/*

# Copy the built binary
COPY --from=builder /workspace/basilica-verifier /usr/local/bin/basilica-verifier

# Stage the Veritas binaries when build.sh supplied them (basilica-veritas-verifier,
# basilica-veritas-executor and SHA256SUMS from the Veritas release build in
# bin/); every hash is verified again here. Without them the image still builds
# and runs, and refuses verification with veritas_failed until they are present.
COPY scripts/verifier/stage-veritas.sh /usr/local/bin/stage-veritas
COPY bin/ /tmp/veritas-input/
RUN if [ -f /tmp/veritas-input/SHA256SUMS ]; then \
        /usr/local/bin/stage-veritas --destination /opt/basilica/bin \
            --source-dir /tmp/veritas-input && \
        test -x /opt/basilica/bin/basilica-veritas-executor && \
        test -x /opt/basilica/bin/basilica-veritas-verifier; \
    else \
        echo "No Veritas binaries staged: verification will report veritas_failed" >&2; \
    fi && \
    chmod +x /usr/local/bin/basilica-verifier && \
    rm -rf /tmp/veritas-input

# Create data directory for SQLite database
RUN mkdir -p /var/lib/basilica/basilica-verifier && \
    chmod 755 /var/lib/basilica/basilica-verifier

EXPOSE 8080 9090 50052

# Default command
ENTRYPOINT ["/usr/local/bin/basilica-verifier"]
