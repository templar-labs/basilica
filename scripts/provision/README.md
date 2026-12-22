# Basilica Provisioning System

End-to-end provisioning for the host that runs the Basilica verifier. Bourse providers run their own machines; Basilica provisions only the verifier.

> This directory, `scripts/deploy.sh` and `scripts/basilica.sh` are kept byte-identical
> with their copies under `public/scripts/` (a test enforces it). The copies are
> meant to run from the `public/` workspace, where `scripts/verifier/build.sh`
> lives; run them from there, not from the repository root.

## Overview

The verifier host:

- **Reads the node directory** from the Basilica API every minute and applies it to a local SQLite database
- **Verifies provider nodes** (GPU model and count via Veritas proof of work, Docker, network, storage) and keeps them available
- **Operates rentals** on verified nodes over SSH, using short-lived certificates signed by the node user CA
- **Serves a REST API** that accepts only the API's bearer token (except `GET /health`)

## Quick Start

### 1. Configure Your Environment

Copy and edit the appropriate environment configuration:

```bash
# For production deployment
cp scripts/provision/environments/template.conf scripts/provision/environments/production.conf
vim scripts/provision/environments/production.conf

# For development setup
vim scripts/provision/environments/development.conf
```

Every environment file only needs to set what differs from `environments/template.conf`, which supplies the defaults.

### 2. Provide the Service Tokens

The verifier reads three tokens from environment variables and never from configuration files:

| Variable | Purpose |
| --- | --- |
| `BOURSE_DIRECTORY_TOKEN` | Read the node directory, report node state and claims |
| `BOURSE_LEDGER_TOKEN` | CU, RU, slash, incentive-config and baseline-price calls |
| `BOURSE_VERIFIER_API_TOKEN` | Bearer token the API presents to the verifier's REST API |

Put them in `/etc/basilica/verifier.env` (mode 0600, owned by the service user); the systemd unit loads that file.

### 3. Complete End-to-End Provisioning

```bash
# Complete provisioning for production
./scripts/basilica.sh provision all --env production

# Or step by step
./scripts/basilica.sh provision servers    # Setup server dependencies
./scripts/basilica.sh provision configure  # Generate configurations
./scripts/basilica.sh deploy production    # Deploy services
./scripts/basilica.sh provision validate   # Validate setup
```

### 4. Create the Node SSH CA

```bash
./scripts/provision/configure.sh keys --env production
```

This runs `basilica-verifier ssh-ca init` on the verifier host. The command is the only way a CA is created and refuses to overwrite one. The service refuses to start when the CA key is missing or accessible to other users.

### 5. Manage Services

```bash
# Check service status
./scripts/basilica.sh manage status

# Start/stop services
./scripts/basilica.sh manage start
./scripts/basilica.sh manage stop verifier

# View logs
./scripts/basilica.sh manage logs verifier --follow
```

## Provisioning Workflow

### 1. Server Setup Phase (`provision servers`)

- Install system dependencies (Docker, Rust)
- Set up system users and directories
- Configure firewall rules
- Install and configure monitoring tools

### 2. Configuration Phase (`provision configure`)

- Generate the environment-specific `verifier.toml` from `templates/verifier.toml.template`
- Create the systemd service definition
- Deploy configurations to the verifier host

### 3. Deployment Phase (`deploy <environment>`)

- Build the verifier binary from source
- Deploy the binary to the verifier host
- Install the systemd service
- Configure the database connection
- Set up log rotation and monitoring

### 4. Startup Phase (`manage start`)

- Start the verifier service

### 5. Validation Phase (`provision validate`)

- Network connectivity validation (including the Basilica API)
- Service health checks
- Node directory sync check
- Security configuration validation (CA key mode, no tokens in files)
- Performance baseline testing

## Command Reference

### Main CLI Commands

```bash
# Provisioning commands
./scripts/basilica.sh provision all              # Complete end-to-end provisioning
./scripts/basilica.sh provision servers          # Setup servers with dependencies
./scripts/basilica.sh provision configure        # Generate service configurations
./scripts/basilica.sh provision validate         # Validate infrastructure

# Deployment commands
./scripts/basilica.sh deploy production          # Deploy to production
./scripts/basilica.sh deploy staging             # Deploy to staging
./scripts/basilica.sh deploy development         # Deploy to development

# Management commands
./scripts/basilica.sh manage status              # Check service status
./scripts/basilica.sh manage start [service]     # Start services
./scripts/basilica.sh manage stop [service]      # Stop services
./scripts/basilica.sh manage restart [service]   # Restart services
./scripts/basilica.sh manage logs [service]      # View service logs
```

### Direct Script Access

```bash
# Provisioning scripts
./scripts/provision/provision.sh all --env production
./scripts/provision/configure.sh generate --env production
./scripts/provision/services.sh deploy production
./scripts/provision/network.sh setup --env production
./scripts/provision/validate.sh all --env production

# Individual operations
./scripts/provision/configure.sh generate --service verifier
./scripts/provision/services.sh start verifier
./scripts/provision/network.sh test
./scripts/provision/validate.sh workflow --verbose
```

## Environment Configuration

### Production Environment

- **Purpose**: Live deployment with full security
- **API**: Production API gateway
- **Security**: TLS on the REST API, firewall restrictions, node CA key mode 0400
- **Monitoring**: Comprehensive metrics and alerting

### Staging Environment

- **Purpose**: Pre-production testing with production-like setup
- **API**: Staging API gateway
- **Security**: Production security with staging certificates
- **Monitoring**: Detailed metrics for testing verification

### Development Environment

- **Purpose**: Local development and testing
- **Security**: Relaxed for development convenience (`VERIFIER_ALLOW_INSECURE_API`)
- **Monitoring**: Verbose logging and debug endpoints

## Configuration Schema

Each environment configuration includes:

### Server Configuration
- Verifier host address, SSH port and user
- REST API and metrics ports
- The verifier's egress address (`VERIFIER_EGRESS_IP`), written into every node certificate's `source-address` option

### Basilica API
- `BASILICA_API_ENDPOINT`: the API gateway the verifier reads the node directory from

### Service Settings
- Verification concurrency, thresholds and intervals
- Node SSH certificate lifetime (`SSH_CERT_TTL_SECS`)
- Database and resource limits

### Security Configuration
- TLS certificate and key paths for the REST API
- Firewall rules and access control

### Monitoring & Logging
- Log levels and formats
- Metrics collection and export
- Health check configuration

## Network Topology

### Service Communication

- **API → Verifier**: REST calls with the bearer token (`BOURSE_VERIFIER_API_TOKEN`)
- **Verifier → API**: node directory, state reports, claims, CU/RU/slash submission (`BOURSE_DIRECTORY_TOKEN`, `BOURSE_LEDGER_TOKEN`)
- **Verifier → Node**: SSH with short-lived certificates
- **Verifier**: Prometheus metrics export on port 9090

### Port Configuration

| Service  | API Port | Metrics | SSH |
|----------|----------|---------|-----|
| Verifier | 8080     | 9090    | 22  |

### Firewall Rules

Automatically configured by the provisioning system:

- **Verifier**: Inbound 8080 (REST API, restrict to the API's addresses), 9090 (metrics, restrict to the monitoring network), 22 (SSH)

## Monitoring & Observability

### Metrics Collection

- **Prometheus**: Metrics aggregation on port 9090 (`basilica_verifier_*`, labelled by `bourse_provider_id` and `node_id`)
- **Grafana**: Visualization and dashboards (none for the verifier yet)
- **AlertManager**: Alert routing and notification

### Logging

- **Structured Logging**: JSON format for production
- **Log Aggregation**: Alloy ships logs to Loki (`public/scripts/verifier/telemetry/config.alloy`)
- **Log Rotation**: Automatic cleanup and compression

### Health Monitoring

- **Service Health**: `GET /health` on the REST API
- **Resource Monitoring**: CPU, memory and disk utilization
- **Directory Monitoring**: `basilica_verifier_directory_nodes_total` (no alert yet)

## Security Features

### Authentication & Authorization

- **Node access**: Short-lived SSH certificates from the node user CA; no long-lived key is placed on a node
- **API access**: Bearer token on every REST route except `/health`
- **Tokens**: Read from the environment only; never in configuration files or logs

### Network Security

- **Firewall Configuration**: UFW rules with service-specific ports
- **TLS Encryption**: TLS on the REST API
- **Network Isolation**: VPC/subnet configuration support

### Operational Security

- **Principle of Least Privilege**: Service-specific system users
- **Security Hardening**: systemd security features enabled
- **Audit Logging**: SSH session audit log

## Troubleshooting

### Common Issues

1. **Service Startup Failures**
   ```bash
   # Check service logs
   ./scripts/basilica.sh manage logs verifier

   # Validate configuration
   ./scripts/provision/validate.sh services --env production
   ```

2. **Network Connectivity Problems**
   ```bash
   # Test network connectivity
   ./scripts/provision/network.sh test --env production

   # Check firewall rules
   ./scripts/provision/network.sh firewall --env production
   ```

3. **No nodes appear**
   ```bash
   # Check the last directory sync
   ./scripts/provision/validate.sh workflow --env production
   ```

### Validation and Diagnostics

```bash
# Complete infrastructure validation
./scripts/provision/validate.sh all --env production --verbose --report

# Network-specific validation
./scripts/provision/validate.sh network --env production

# Service-specific validation
./scripts/provision/validate.sh services --env production

# Security validation
./scripts/provision/validate.sh security --env production
```

### Log Analysis

```bash
# View real-time logs
./scripts/basilica.sh manage logs verifier --follow

# Search logs for errors
./scripts/basilica.sh manage logs verifier | grep ERROR

# Check systemd service status
ssh user@host 'sudo systemctl status basilica-verifier'
```

## Advanced Usage

### Custom Environments

Create custom environment configurations:

```bash
# Copy template
cp scripts/provision/environments/template.conf scripts/provision/environments/custom.conf

# Edit configuration
vim scripts/provision/environments/custom.conf

# Use custom environment
./scripts/basilica.sh provision all --env custom
```

### Rolling Updates

```bash
# Stop the service
./scripts/basilica.sh manage stop verifier

# Deploy new version
./scripts/basilica.sh deploy production

# Start the service
./scripts/basilica.sh manage start verifier
```

## Integration with Existing Scripts

The provisioning system integrates with existing Basilica scripts:

- **setup-ops/**: Used for initial server setup and dependency installation
- **verifier/**: Build, deploy and investigation scripts for the verifier
- **test/**: Test running and statistics helpers

## Support and Documentation

For additional help:

- Use `--help` option with any command for detailed usage information
- Check the `SYSTEM_ARCHITECTURE_OPERATIONS_GUIDE.md` for detailed architecture documentation
- Review `TODO.md` for current implementation status and known issues
- Generate validation reports for detailed infrastructure analysis

## Contributing

When extending the provisioning system:

1. Follow the modular design principles
2. Add appropriate validation tests
3. Update environment configurations as needed
4. Maintain backward compatibility with existing scripts
5. Document new features and configuration options