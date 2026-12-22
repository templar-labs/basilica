# Protocol Crate

This crate provides the gRPC protocol definitions and generated Rust code for all inter-service communication in the Basilca network.

## Overview

The protocol crate defines **BillingService** (`billing.proto`): rental tracking and
telemetry, including the `CommunityCloudData` of a Bourse rental (`node_id`,
`bourse_provider_id`), and the messages it shares (`common.proto`).

Provider nodes are not a gRPC peer: the verifier reaches them over SSH with short-lived
certificates, and learns about providers and nodes from the Basilica API's node directory
(`GET /internal/bourse/nodes`), whose wire types live in `basilica-common::bourse`.

## Building

The protobuf files are automatically compiled during the build process:

```bash
cargo build -p protocol
```

Generated code is emitted to cargo's `OUT_DIR` at build time and pulled in via `tonic::include_proto!`. Nothing is written into the source tree, so generated files are never committed.

## Usage

### Client Example

```rust
use protocol::node_control::node_control_client::NodeControlClient;
use protocol::helpers;

let mut client = NodeControlClient::connect("http://[::1]:50051").await?;

// Add authentication
let request = helpers::add_bearer_token(Request::new(request_data), "service-token");

let response = client.health_check(request).await?;
```

### Server Example

```rust
use protocol::node_control::node_control_server::{NodeControl, NodeControlServer};

#[tonic::async_trait]
impl NodeControl for MyService {
    // Implement service methods
}

Server::builder()
    .add_service(NodeControlServer::new(MyService))
    .serve(addr)
    .await?;
```

## Helper Functions

The crate provides utility functions in the `utils` and `helpers` modules:

- `validate_gpu_spec()` - Validate GPU specifications
- `validate_container_spec()` - Validate container configurations
- `current_timestamp()` - Create protocol timestamps
- `extract_metadata()` - Extract gRPC metadata
- `add_bearer_token()` - Add a service bearer token to requests
- `verify_protocol_version()` - Check protocol compatibility

## Security

All gRPC communication should use mTLS in production. The `helpers::create_tls_config()` function provides a starting point for TLS configuration.

## Testing

Run tests with:

```bash
cargo test -p protocol
```

See `tests/integration_test.rs` for comprehensive examples of using the protocol types and services.
