# Remote Server Setup Scripts

Scripts for setting up remote servers for Basilica development and testing.

## Usage

### Complete Automated Setup (Recommended)

1. **Configure your servers** by editing `scripts/setup-ops/servers.conf`:
```bash
# Edit the configuration file with your server details
VERIFIER=user@your-verifier-host:port
NODE=user@your-node-host:port
```

2. **Run the complete setup**:
```bash
# Setup everything with one command
./scripts/setup-ops/setup-all.sh
```

This will:
1. Setup both servers (verifier and node)
2. Authorize the verifier's development key on the node
3. Test verifier to node connectivity
4. Verify everything is working

### Individual Setup (Advanced)

```bash
# Setup individual servers
./scripts/setup-ops/remote.sh verifier user@host -p port
./scripts/setup-ops/remote.sh node user@host -p port

# Then setup SSH connectivity
./scripts/setup-ops/setup-ssh.sh
```

## What the Script Does

### All Servers
- ✅ Installs basic dependencies (curl, wget, git, build-essential, pkg-config, libssl-dev, rsync)
- ✅ Installs Rust toolchain (latest stable)
- ✅ Installs Docker and Docker Compose
- ✅ Generates SSH keys for cross-machine access
- ✅ Creates `/opt/basilica` workspace directory
- ✅ Verifies all installations

### Node Specific
- ✅ Installs NVIDIA Container Toolkit
- ✅ Configures Docker for GPU access
- ✅ Tests GPU availability

## Scripts Overview

### `setup-all.sh`
Complete automation - runs everything in sequence and tests connectivity.

### `remote.sh` 
Sets up individual servers with all dependencies and generates SSH keys.

### `setup-ssh.sh`
Automates development SSH key distribution from the verifier to a node and tests connectivity.

## SSH Key Management

The scripts automatically handle SSH key generation and distribution for development machines:

1. Each server generates its own `~/.ssh/basilica` key pair
2. `setup-ssh.sh` authorizes the verifier's public key on the node
3. Connectivity testing ensures everything works properly

This is for disposable development machines only. Real provider nodes never hold a verifier key: the verifier reaches them with short-lived certificates signed by its node user CA, installed through the setup line the API prints at node registration.

## Features

- **Idempotent**: Safe to run multiple times
- **Simple**: Minimal, maintainable code
- **Role-aware**: Specific setup for node GPU requirements
- **Verified**: Comprehensive final verification step

## Configuration File

### `servers.conf` Format

```bash
# Server configuration format: user@host:port
VERIFIER=root@verifier-host:22
NODE=root@node-host:22
```

### Server Roles

- **Verifier**: Verifies provider nodes and operates rentals on them
- **Node**: A GPU machine standing in for a provider node (requires NVIDIA Docker setup)

## Troubleshooting

### Docker Issues
```bash
# Restart Docker if needed
service docker restart

# Check Docker status
docker info
```

### SSH Issues
```bash
# Test SSH connectivity
ssh -i ~/.ssh/basilica target_host

# Check SSH key permissions
chmod 600 ~/.ssh/basilica
chmod 644 ~/.ssh/basilica.pub
```

### NVIDIA Docker Issues (Node only)
```bash
# Test GPU access
nvidia-smi

# Test Docker GPU access
docker run --rm --gpus all ubuntu:22.04 ls /dev/nvidia*
```
