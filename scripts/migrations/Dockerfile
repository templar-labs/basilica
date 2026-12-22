# AEAD Key Migration Tool Dockerfile
# Builds a minimal container for running the migration in ECS Fargate

FROM rust:1.98.1-slim-bookworm AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy migration source
COPY Cargo.toml migrate_aead_key.rs ./

# Build release binary
RUN cargo build --release --bin migrate-aead-key

# Runtime stage - minimal image
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3 \
    libpcre2-8-0 \
    zlib1g \
    libzstd1 \
    libpam0g \
    libpam-modules \
    libpam-modules-bin \
    libpam-runtime \
    libc6 \
    libc-bin \
    bsdutils \
    libblkid1 \
    libmount1 \
    libsmartcols1 \
    libuuid1 \
    mount \
    util-linux \
    util-linux-extra \
    login \
    passwd \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 1000 -s /bin/false migration

WORKDIR /app

COPY --from=builder /build/target/release/migrate-aead-key /app/migrate-aead-key

RUN chown migration:migration /app/migrate-aead-key

USER migration

ENTRYPOINT ["/app/migrate-aead-key"]
