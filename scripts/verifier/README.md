# Basilica Verifier

Verifies Bourse provider nodes (GPU model and count, Docker, network, storage), keeps them available and operates customer rentals on them. It reads the node directory from the Basilica API and reaches nodes over SSH with short-lived certificates.

## Quick Start

```bash
# Build locally
./build.sh

# Deploy with binary mode (default)
./deploy.sh -s root@verifier.example.com:9001

# Deploy with systemd
./deploy.sh -s root@verifier.example.com:9001 -d systemd

# Run locally for development
export BOURSE_DIRECTORY_TOKEN=... BOURSE_LEDGER_TOKEN=... BOURSE_VERIFIER_API_TOKEN=...
cp ../../config/verifier.toml.example ../../config/verifier.toml   # then edit it
docker-compose -f compose.dev.yml run --rm verifier ssh-ca init --key-file /app/data/ssh/node_ca
docker-compose -f compose.dev.yml up
```

The compose files read the three service tokens from the environment (or an
untracked `.env` file here) and refuse to start without them. The node SSH CA
lives under `./data`; the operator's `~/.ssh` is not mounted.

## Veritas binaries

Verifier images stage two x86-64 Veritas executables built from this
repository by `.github/workflows/veritas-release.yml`. `build.sh
--veritas-binaries DIR` copies that build (`basilica-veritas-verifier`,
`basilica-veritas-executor` and `SHA256SUMS`) into the root `bin/` directory,
which is ignored by Git, and `scripts/verifier/stage-veritas.sh` verifies
every hash against `SHA256SUMS` and the release pinned in the script, again
inside the image build, and installs the binaries as
`/opt/basilica/bin/basilica-veritas-verifier` and
`/opt/basilica/bin/basilica-veritas-executor`.

There is no download and no pinned public blob: the earlier public binaries
lack the pinned host keys and argv-only SSH of the current Veritas. An image
built without the binaries runs and refuses verification with `veritas_failed`
until they are present.

## Deployment Modes

The verifier supports two deployment modes:

### Binary Mode (Default)
Deploys the verifier binary and runs it with nohup:
```bash
./deploy.sh -s root@verifier.example.com:9001
./deploy.sh -s root@verifier.example.com:9001 -d binary
```

### Systemd Mode
Deploys the verifier binary and manages it as a systemd service:
```bash
./deploy.sh -s root@verifier.example.com:9001 -d systemd
```

## Files

- `Dockerfile` - Container image definition
- `build.sh` - Build script for Docker image and binary
- `deploy.sh` - Multi-mode deployment script
- `systemd/basilica-verifier.service` - Systemd service definition
- `compose.dev.yml` - Development docker-compose with local build
- `compose.local.yml` - Runs the verifier alone in Docker against an API you configure
- `telemetry/config.alloy` - Alloy agent configuration for verifier logs and metrics

## Configuration

The verifier uses configuration files from the `config/` directory. Default is `config/verifier.correct.toml`. `basilica-verifier gen-config` writes a complete example.

Specify custom config:
```bash
./deploy.sh -s root@verifier.example.com:9001 -c config/verifier.prod.toml
```

Key settings:
- `[directory]` - How often the node directory is read from the API, and the names of the environment variables that hold the directory and ledger tokens
- `[ssh]` - The node user CA key file, the verifier's egress addresses (`cert_source_addresses`) and address deny lists
- `[api_server]` - Name of the environment variable that holds the bearer token the API presents, and TLS files
- `[verification]` - GPU proof of work and benchmark settings
- `[server]` and `[api]` - HTTP listener

Token values are read from the named environment variables and are never written to configuration files. The variable names must not start with `BASILICA_VERIFIER_` or `BASILICA_API_`.

## Ports

- `8080` - HTTP API server (all routes except `GET /health` need the bearer token)
- `9090` - Prometheus metrics endpoint

## Deployment Options

```bash
Usage: ./deploy.sh [OPTIONS]

OPTIONS:
    -s, --server USER@HOST:PORT      Server connection
    -d, --deploy-mode MODE           Deployment mode: binary, systemd (default: binary)
    -c, --config FILE                Config file path (default: config/verifier.correct.toml)
    -f, --follow-logs                Stream logs after deployment
    --health-check                   Perform health checks on service endpoints
    -t, --timeout SECONDS           SSH timeout (default: 60)
    -b, --veritas-binaries DIR       Directory containing veritas binaries to deploy
    -h, --help                       Show this help
```

## Examples

```bash
# Deploy with health checks
./deploy.sh -s root@verifier.example.com:9001 --health-check

# Deploy with custom config and follow logs
./deploy.sh -s root@verifier.example.com:9001 -c config/verifier.staging.toml -f

# Deploy with veritas binaries
./deploy.sh -s root@verifier.example.com:9001 -b ../veritas/binaries

# Deploy with systemd and health monitoring
./deploy.sh -s root@verifier.example.com:9001 -d systemd --health-check -f
```

## Service Management

### Binary Mode
```bash
# Check status
ssh root@verifier.example.com -p 9001 "pgrep -f /opt/basilica/verifier"

# View logs
ssh root@verifier.example.com -p 9001 "tail -f /opt/basilica/verifier.log"

# Stop service
ssh root@verifier.example.com -p 9001 "pkill -f /opt/basilica/verifier"
```

### Systemd Mode
```bash
# Check status
ssh root@verifier.example.com -p 9001 "systemctl status basilica-verifier"

# View logs
ssh root@verifier.example.com -p 9001 "journalctl -u basilica-verifier -f"

# Restart service
ssh root@verifier.example.com -p 9001 "systemctl restart basilica-verifier"
```

## Node user CA

The verifier reaches provider nodes with short-lived SSH certificates signed by a node user CA. It never uses a long-lived key on a node. Create the CA once, on the verifier host, and keep the file readable only by the verifier's user:
```bash
basilica-verifier ssh-ca init --key-file /opt/basilica/data/ssh/node_ca
```

The service refuses to start when the CA key is missing or accessible to other users. Providers add the matching public line to their machines through the setup line the API prints at node registration.
