//! Container deployment management
//!
//! This module handles the orchestration of container deployments
//! including validation, resource allocation, and lifecycle management.

use anyhow::{Context, Result};
use basilica_common::utils::validate_docker_image;
use tracing::{debug, info, warn};

use super::container_client::{
    is_valid_env_key, quote_arg, validate_rental_volume, ContainerClient, DEFAULT_RENTAL_DATA_ROOT,
};
use super::types::{ContainerInfo, ContainerSpec};

/// Container deployment manager
pub struct DeploymentManager {
    /// Deployment configuration
    config: DeploymentConfig,
}

/// Deployment configuration
#[derive(Debug, Clone)]
pub struct DeploymentConfig {
    /// Allowed container registries
    pub allowed_registries: Vec<String>,
    /// Blocked images
    pub blocked_images: Vec<String>,
    /// Default resource limits
    pub default_resource_limits: DefaultResourceLimits,
    /// Network policies
    pub network_policies: NetworkPolicies,
    /// Node directory that holds one volume directory per rental
    pub node_data_path: String,
}

/// Default resource limits
#[derive(Debug, Clone)]
pub struct DefaultResourceLimits {
    pub max_cpu_cores: f64,
    pub max_memory_mb: i64,
    pub max_storage_mb: i64,
    pub max_gpu_count: u32,
}

/// Network policies
#[derive(Debug, Clone)]
pub struct NetworkPolicies {
    pub allowed_network_modes: Vec<String>,
    pub blocked_ports: Vec<u32>,
    pub require_network_isolation: bool,
}

impl Default for DeploymentConfig {
    fn default() -> Self {
        Self {
            allowed_registries: vec![
                "docker.io".to_string(),
                "gcr.io".to_string(),
                "ghcr.io".to_string(),
            ],
            blocked_images: vec!["alpine/socat".to_string(), "nicolaka/netshoot".to_string()],
            default_resource_limits: DefaultResourceLimits {
                max_cpu_cores: 0.0,
                max_memory_mb: 0,
                max_storage_mb: 0,
                max_gpu_count: 0,
            },
            network_policies: NetworkPolicies {
                allowed_network_modes: vec!["bridge".to_string(), "none".to_string()],
                blocked_ports: vec![22, 111, 2049],
                require_network_isolation: false,
            },
            node_data_path: DEFAULT_RENTAL_DATA_ROOT.to_string(),
        }
    }
}

/// Host roots a rental container may never mount, at, below or above (a
/// parent would expose them). `/` itself is refused separately.
const BLOCKED_HOST_ROOTS: &[&str] = &[
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/home",
    "/lib",
    "/lib32",
    "/lib64",
    "/proc",
    "/root",
    "/run",
    "/sbin",
    "/sys",
    "/usr",
    "/var/lib/containerd",
    "/var/lib/docker",
    "/var/lib/kubelet",
    "/var/lib/rancher",
    "/var/log",
    "/var/run",
];

/// Container-runtime sockets, refused wherever they live.
const BLOCKED_SOCKET_NAMES: &[&str] = &["docker.sock", "containerd.sock", "crio.sock"];

/// Returns the path with duplicate and trailing slashes removed, or `None`
/// when it is not absolute or contains `.`, `..` or a NUL byte.
fn normalized_absolute_path(path: &str) -> Option<String> {
    if !path.starts_with('/') || path.contains('\0') {
        return None;
    }
    let mut parts = Vec::new();
    for part in path.split('/').filter(|p| !p.is_empty()) {
        if part == "." || part == ".." {
            return None;
        }
        parts.push(part);
    }
    Some(format!("/{}", parts.join("/")))
}

/// Whether a rental may mount `host_path` from the node. Used to vet the
/// node's declared extra-mount path before building a volume from it.
pub(crate) fn host_mount_allowed(host_path: &str) -> bool {
    normalized_absolute_path(host_path).is_some_and(|path| blocked_host_root(&path).is_none())
}

/// The blocked root that `path` (already normalized) is at, below or above,
/// if any.
fn blocked_host_root(path: &str) -> Option<&'static str> {
    if path == "/" {
        return Some("/");
    }
    if let Some(name) = path.rsplit('/').next() {
        if let Some(socket) = BLOCKED_SOCKET_NAMES.iter().find(|s| **s == name) {
            return Some(socket);
        }
    }
    // Refuse a path at or below a blocked root, and also a parent of one
    // (mounting `/var` would expose `/var/lib/docker`).
    BLOCKED_HOST_ROOTS.iter().copied().find(|root| {
        path == *root
            || path
                .strip_prefix(root)
                .is_some_and(|rest| rest.starts_with('/'))
            || root
                .strip_prefix(path)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// The caller's OpenSSH public key re-encoded as `<algorithm> <base64>`,
/// dropping the comment (free-form text chosen by the caller).
fn sanitized_public_key(ssh_public_key: &str) -> Result<String> {
    let mut key = ssh_key::PublicKey::from_openssh(ssh_public_key.trim())
        .map_err(|e| anyhow::anyhow!("Invalid SSH public key: {e}"))?;
    key.set_comment("");
    let encoded = key
        .to_openssh()
        .map_err(|e| anyhow::anyhow!("Failed to encode SSH public key: {e}"))?;
    Ok(encoded.trim().to_string())
}

impl Default for DeploymentManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DeploymentManager {
    /// Create a new deployment manager
    pub fn new() -> Self {
        Self {
            config: DeploymentConfig::default(),
        }
    }

    /// Create with custom configuration
    pub fn with_config(config: DeploymentConfig) -> Self {
        Self { config }
    }

    /// Deploy a container
    pub async fn deploy_container(
        &self,
        client: &ContainerClient,
        spec: &ContainerSpec,
        rental_id: &str,
        ssh_public_key: &str,
    ) -> Result<ContainerInfo> {
        self.deploy_container_on_node(client, spec, rental_id, ssh_public_key, None)
            .await
    }

    /// Deploy a container on a node. `node_extra_mount_path` is the node's own
    /// extra mount path (`bourse_nodes.extra_mount_path`), when the provider set
    /// one; host volumes may live under it as `<path>/<rental_id>`.
    pub async fn deploy_container_on_node(
        &self,
        client: &ContainerClient,
        spec: &ContainerSpec,
        rental_id: &str,
        ssh_public_key: &str,
        node_extra_mount_path: Option<&str>,
    ) -> Result<ContainerInfo> {
        info!("Starting container deployment for rental {}", rental_id);

        // Validate container specification
        self.validate_container_spec(spec, rental_id, node_extra_mount_path)
            .context("Container specification validation failed")?;

        // Apply security policies
        let secured_spec = self.apply_security_policies(spec)?;

        // Only configure SSH if the container is expected to stay running
        let has_interactive_entrypoint = secured_spec.entrypoint.is_empty()
            || secured_spec
                .entrypoint
                .iter()
                .any(|e| e.contains("bash") || e.contains("sh"));
        let has_interactive_command = secured_spec.command.is_empty()
            || secured_spec
                .command
                .iter()
                .any(|c| c.contains("bash") || c.contains("sh"));
        let should_configure_ssh = (has_interactive_entrypoint && has_interactive_command)
            || secured_spec.ports.iter().any(|p| p.container_port == 22);

        // The key is refused before anything runs on the node: a refusal after
        // `docker run` would leave a live, billed rental nobody can log in to
        if should_configure_ssh {
            sanitized_public_key(ssh_public_key)
                .context("Container specification validation failed")?;
        }

        // Deploy the container
        let client = client
            .clone()
            .with_rental_data_roots(self.data_roots(node_extra_mount_path));
        let container_info = client
            .deploy_container(&secured_spec, rental_id)
            .await
            .context("Failed to deploy container")?;

        if should_configure_ssh {
            // Give container a moment to fully start
            tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;

            if let Err(e) = self
                .configure_container_ssh_access(
                    &client,
                    &container_info.container_id,
                    ssh_public_key,
                )
                .await
            {
                warn!("Failed to configure SSH access for container: {}", e);
            }
        } else {
            debug!("Skipping SSH configuration for container with custom command");
        }

        info!(
            "Container {} deployed successfully for rental {}",
            container_info.container_id, rental_id
        );

        Ok(container_info)
    }

    /// Stop a container
    pub async fn stop_container(
        &self,
        client: &ContainerClient,
        container_id: &str,
        force: bool,
    ) -> Result<()> {
        info!("Stopping container {}", container_id);

        // Helper to check if error indicates container is already gone
        let is_container_gone = |e: &anyhow::Error| {
            let msg = e.to_string().to_lowercase();
            msg.contains("no such container") || msg.contains("not found")
        };

        // First try graceful stop
        if !force {
            match client.stop_container(container_id, false).await {
                Ok(_) => {
                    info!("Container {} stopped gracefully", container_id);
                    return Ok(());
                }
                Err(e) if is_container_gone(&e) => {
                    info!(
                        "Container {} already removed during graceful stop",
                        container_id
                    );
                    return Ok(());
                }
                Err(e) => {
                    warn!(
                        "Graceful stop failed for container {}: {}. Trying force stop...",
                        container_id, e
                    );
                }
            }
        }

        // Force stop if needed
        match client.stop_container(container_id, true).await {
            Ok(_) => {}
            Err(e) if is_container_gone(&e) => {
                info!(
                    "Container {} already removed by --rm flag during stop",
                    container_id
                );
            }
            Err(e) => return Err(e).context("Failed to force stop container"),
        }

        // Remove the container
        match client.remove_container(container_id).await {
            Ok(_) => {}
            Err(e) if is_container_gone(&e) => {
                info!("Container {} already removed by --rm flag", container_id);
            }
            Err(e) => return Err(e).context("Failed to remove container"),
        }

        info!("Container {} stopped and removed", container_id);
        Ok(())
    }

    /// Validate container specification
    fn validate_container_spec(
        &self,
        spec: &ContainerSpec,
        rental_id: &str,
        node_extra_mount_path: Option<&str>,
    ) -> Result<()> {
        // Validate image
        self.validate_image(&spec.image)?;

        // Validate resources
        self.validate_resources(spec)?;

        // Validate network configuration
        self.validate_network_config(spec)?;

        // Validate environment
        Self::validate_environment(spec)?;

        // Validate volumes
        self.validate_volumes(spec, rental_id, node_extra_mount_path)?;

        // Validate ports
        self.validate_ports(spec)?;

        Ok(())
    }

    /// Validate container image
    fn validate_image(&self, image: &str) -> Result<()> {
        validate_docker_image(image)?;

        // Check if image is in blocked list
        for blocked in &self.config.blocked_images {
            if image.contains(blocked) {
                return Err(anyhow::anyhow!("Image {} is blocked", image));
            }
        }

        if !self.config.allowed_registries.is_empty() {
            let registry = if image.contains('/') {
                let first_part = image.split('/').next().unwrap_or("docker.io");
                if first_part.contains('.') || first_part.contains(':') || first_part == "localhost"
                {
                    first_part
                } else {
                    "docker.io"
                }
            } else {
                "docker.io"
            };

            if !self
                .config
                .allowed_registries
                .contains(&registry.to_string())
            {
                return Err(anyhow::anyhow!("Registry {} is not allowed", registry));
            }
        }

        Ok(())
    }

    /// Validate resource requirements
    fn validate_resources(&self, spec: &ContainerSpec) -> Result<()> {
        let limits = &self.config.default_resource_limits;

        if limits.max_cpu_cores.is_finite()
            && limits.max_cpu_cores > 0.0
            && spec.resources.cpu_cores.is_finite()
            && spec.resources.cpu_cores > 0.0
            && spec.resources.cpu_cores > limits.max_cpu_cores
        {
            return Err(anyhow::anyhow!(
                "CPU cores {} exceeds limit {}",
                spec.resources.cpu_cores,
                limits.max_cpu_cores
            ));
        }

        if limits.max_memory_mb > 0
            && spec.resources.memory_mb > 0
            && spec.resources.memory_mb > limits.max_memory_mb
        {
            return Err(anyhow::anyhow!(
                "Memory {} MB exceeds limit {} MB",
                spec.resources.memory_mb,
                limits.max_memory_mb
            ));
        }

        if limits.max_storage_mb > 0
            && spec.resources.storage_mb > 0
            && spec.resources.storage_mb > limits.max_storage_mb
        {
            return Err(anyhow::anyhow!(
                "Storage {} MB exceeds limit {} MB",
                spec.resources.storage_mb,
                limits.max_storage_mb
            ));
        }

        if limits.max_gpu_count > 0
            && spec.resources.gpu_count > 0
            && spec.resources.gpu_count > limits.max_gpu_count
        {
            return Err(anyhow::anyhow!(
                "GPU count {} exceeds limit {}",
                spec.resources.gpu_count,
                limits.max_gpu_count
            ));
        }

        Ok(())
    }

    /// Validate network configuration
    fn validate_network_config(&self, spec: &ContainerSpec) -> Result<()> {
        let policies = &self.config.network_policies;

        // Check network mode
        if !policies.allowed_network_modes.contains(&spec.network.mode) {
            return Err(anyhow::anyhow!(
                "Network mode {} is not allowed",
                spec.network.mode
            ));
        }

        // Check if host network is allowed
        if spec.network.mode == "host" && policies.require_network_isolation {
            return Err(anyhow::anyhow!("Host network mode is not allowed"));
        }

        Ok(())
    }

    /// Environment variable names must match `^[A-Za-z_][A-Za-z0-9_]{0,127}$`
    fn validate_environment(spec: &ContainerSpec) -> Result<()> {
        if let Some(key) = spec.environment.keys().find(|k| !is_valid_env_key(k)) {
            return Err(anyhow::anyhow!(
                "Invalid environment variable name ({} characters)",
                key.chars().count()
            ));
        }
        Ok(())
    }

    /// The directories a rental's volume may live under on this node: the
    /// configured default plus the node's own extra mount path. A declared path
    /// at, below or above a host-sensitive root is ignored.
    fn data_roots(&self, node_extra_mount_path: Option<&str>) -> Vec<String> {
        let mut roots = Vec::new();
        if !self.config.node_data_path.is_empty() {
            roots.push(self.config.node_data_path.clone());
        }
        if let Some(extra) = node_extra_mount_path
            .map(|p| p.trim_end_matches('/'))
            .filter(|p| !p.is_empty() && host_mount_allowed(p))
        {
            if !roots.iter().any(|r| r == extra) {
                roots.push(extra.to_string());
            }
        }
        roots
    }

    /// Validate volume mounts. Customer-supplied host volumes are refused in
    /// practice: the rental id is generated after the customer sends the spec,
    /// so a customer cannot name `<root>/<rental_id>`. Only the verifier's own
    /// per-rental extra mount volume passes. Only the rental's own directory under the node's
    /// data path. The check is lexical; the path names a location on the node,
    /// not on the verifier's filesystem.
    fn validate_volumes(
        &self,
        spec: &ContainerSpec,
        rental_id: &str,
        node_extra_mount_path: Option<&str>,
    ) -> Result<()> {
        let roots = self.data_roots(node_extra_mount_path);
        let roots: Vec<&str> = roots.iter().map(String::as_str).collect();
        for volume in &spec.volumes {
            validate_rental_volume(&roots, rental_id, &volume.host_path, &volume.container_path)?;
        }

        Ok(())
    }

    /// Validate port mappings
    fn validate_ports(&self, spec: &ContainerSpec) -> Result<()> {
        let blocked_ports = &self.config.network_policies.blocked_ports;

        for port in &spec.ports {
            // Check blocked ports
            if blocked_ports.contains(&port.host_port) {
                return Err(anyhow::anyhow!("Port {} is blocked", port.host_port));
            }

            // Validate port range
            if port.host_port > 65535 {
                return Err(anyhow::anyhow!("Invalid host port {}", port.host_port));
            }

            if port.container_port == 0 || port.container_port > 65535 {
                return Err(anyhow::anyhow!(
                    "Invalid container port {}",
                    port.container_port
                ));
            }

            // Validate protocol
            if port.protocol != "tcp" && port.protocol != "udp" {
                return Err(anyhow::anyhow!("Invalid protocol {}", port.protocol));
            }
        }

        Ok(())
    }

    /// Apply security policies to container specification
    fn apply_security_policies(&self, spec: &ContainerSpec) -> Result<ContainerSpec> {
        let mut secured_spec = spec.clone();

        // Add security labels
        secured_spec.labels.insert(
            "io.kubernetes.cri-o.userns-mode".to_string(),
            "auto".to_string(),
        );
        secured_spec
            .labels
            .insert("basilica.security.isolated".to_string(), "true".to_string());

        // Rentals get no added capabilities
        secured_spec.capabilities.clear();

        debug!("Applied security policies to container specification");

        Ok(secured_spec)
    }

    /// Run `script` through `<shell> -c` inside the container. Both the container
    /// id and the script are quoted for the node's shell.
    fn docker_exec_script(container_id: &str, shell: &str, script: &str) -> Result<String> {
        Ok(format!(
            "docker exec {} {} -c {}",
            quote_arg(container_id)?,
            shell,
            quote_arg(script)?
        ))
    }

    /// Configure SSH access for the container
    async fn configure_container_ssh_access(
        &self,
        client: &ContainerClient,
        container_id: &str,
        ssh_public_key: &str,
    ) -> Result<()> {
        debug!("Configuring SSH access for container {}", container_id);

        // The id comes from the node's `docker run` output
        if container_id.is_empty()
            || container_id.len() > 64
            || !container_id.chars().all(|c| c.is_ascii_alphanumeric())
        {
            return Err(anyhow::anyhow!("Invalid container ID format"));
        }
        // Re-encoded without its comment, so no caller-chosen text reaches a shell
        let ssh_public_key = sanitized_public_key(ssh_public_key)?;

        // First, check if container is running
        let check_running = format!("docker inspect -f '{{{{.State.Running}}}}' {container_id}");
        let is_running = client
            .execute_ssh_command(&check_running)
            .await
            .unwrap_or_default()
            .trim()
            .eq("true");

        if !is_running {
            debug!(
                "Container {} is not running, skipping SSH configuration",
                container_id
            );
            return Ok(());
        }

        let check_ssh =
            format!("docker exec {container_id} which sshd 2>/dev/null || echo 'not_found'");
        let ssh_check_result = client
            .execute_ssh_command(&check_ssh)
            .await
            .unwrap_or_else(|_| "not_found".to_string());

        let needs_ssh_install =
            ssh_check_result.trim() == "not_found" || ssh_check_result.trim().is_empty();

        if needs_ssh_install {
            info!(
                "SSH not found in container {}, attempting to install...",
                container_id
            );

            // Try to detect the package manager and install SSH
            let detect_pkg_manager = Self::docker_exec_script(
                container_id,
                "sh",
                "if command -v apt-get >/dev/null 2>&1; then echo apt; \
                 elif command -v yum >/dev/null 2>&1; then echo yum; \
                 elif command -v apk >/dev/null 2>&1; then echo apk; \
                 else echo unknown; fi",
            )?;

            let pkg_manager = client
                .execute_ssh_command(&detect_pkg_manager)
                .await
                .unwrap_or_else(|_| "unknown".to_string())
                .trim()
                .to_string();

            let install = match pkg_manager.as_str() {
                "apt" => {
                    // Ubuntu/Debian based
                    info!("Installing OpenSSH on Ubuntu/Debian container");
                    Some((
                        "bash",
                        "apt-get update && \
                         DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server && \
                         mkdir -p /var/run/sshd",
                    ))
                }
                "yum" => {
                    // RHEL/CentOS based
                    info!("Installing OpenSSH on RHEL/CentOS container");
                    Some((
                        "bash",
                        "yum install -y openssh-server && ssh-keygen -A && mkdir -p /var/run/sshd",
                    ))
                }
                "apk" => {
                    // Alpine based
                    info!("Installing OpenSSH on Alpine container");
                    Some((
                        "sh",
                        "apk add --no-cache openssh-server && ssh-keygen -A && mkdir -p /var/run/sshd",
                    ))
                }
                _ => {
                    debug!("Unknown package manager or unable to install SSH automatically");
                    None
                }
            };
            if let Some((shell, script)) = install {
                let install_cmd = Self::docker_exec_script(container_id, shell, script)?;
                if let Err(e) = client.execute_ssh_command(&install_cmd).await {
                    debug!("Failed to install SSH via {}: {}", pkg_manager, e);
                }
            }
        }

        info!("Setting up SSH key for container {}", container_id);

        let mkdir_script = "mkdir -p /root/.ssh && chmod 700 /root/.ssh";
        let mkdir_cmd = Self::docker_exec_script(container_id, "bash", mkdir_script)?;
        if let Err(e) = client.execute_ssh_command(&mkdir_cmd).await {
            debug!("Failed to create .ssh directory: {}", e);
            let mkdir_alt = Self::docker_exec_script(container_id, "sh", mkdir_script)?;
            client.execute_ssh_command(&mkdir_alt).await?;
        }

        // Add the SSH public key; the key is quoted inside the script, which is
        // quoted again for the outer shell
        let add_key_script = format!(
            "printf '%s\\n' {} > /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys",
            quote_arg(&ssh_public_key)?
        );
        let add_key_cmd = Self::docker_exec_script(container_id, "bash", &add_key_script)?;
        if let Err(e) = client.execute_ssh_command(&add_key_cmd).await {
            debug!("Failed to add SSH key with bash: {}", e);
            // Try without bash
            let add_key_alt = Self::docker_exec_script(container_id, "sh", &add_key_script)?;
            client.execute_ssh_command(&add_key_alt).await?;
        }

        // Configure SSH to allow root login with key
        let config_ssh = Self::docker_exec_script(
            container_id,
            "bash",
            "echo \"PermitRootLogin prohibit-password\" >> /etc/ssh/sshd_config && \
             echo \"PubkeyAuthentication yes\" >> /etc/ssh/sshd_config && \
             echo \"PasswordAuthentication no\" >> /etc/ssh/sshd_config",
        )?;
        let _ = client.execute_ssh_command(&config_ssh).await;

        // Start SSH service (try multiple methods)
        info!("Starting SSH service in container {}", container_id);

        // Try systemctl first (for systemd-based systems)
        let start_systemctl = Self::docker_exec_script(
            container_id,
            "sh",
            "systemctl start ssh 2>/dev/null || systemctl start sshd 2>/dev/null",
        )?;
        if client.execute_ssh_command(&start_systemctl).await.is_err() {
            // Try service command
            let start_service = Self::docker_exec_script(
                container_id,
                "sh",
                "service ssh start 2>/dev/null || service sshd start 2>/dev/null",
            )?;
            if client.execute_ssh_command(&start_service).await.is_err() {
                // Try running sshd directly
                let start_direct = format!("docker exec -d {container_id} /usr/sbin/sshd -D");
                let _ = client.execute_ssh_command(&start_direct).await;
            }
        }

        info!("SSH access configured for container {}", container_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::{NetworkConfig, ResourceRequirements, VolumeMount};
    use super::*;

    const RENTAL: &str = "11111111-2222-3333-4444-555555555555";

    fn spec() -> ContainerSpec {
        ContainerSpec {
            image: "docker.io/library/ubuntu:22.04".to_string(),
            environment: Default::default(),
            ports: vec![],
            resources: ResourceRequirements {
                cpu_cores: 1.0,
                memory_mb: 512,
                storage_mb: 0,
                gpu_count: 1,
                gpu_types: vec![],
            },
            entrypoint: vec![],
            command: vec![],
            volumes: vec![],
            labels: Default::default(),
            capabilities: vec![],
            network: NetworkConfig {
                mode: "bridge".to_string(),
                dns: vec![],
                extra_hosts: Default::default(),
            },
        }
    }

    fn mount(host: &str) -> VolumeMount {
        VolumeMount {
            host_path: host.to_string(),
            container_path: "/data".to_string(),
            read_only: false,
        }
    }

    #[test]
    fn root_and_sensitive_mounts_are_refused() {
        let manager = DeploymentManager::new();
        for host in [
            "/",
            "/etc",
            "/root",
            "/var/run/docker.sock",
            "/proc",
            "/home/u",
        ] {
            let mut s = spec();
            s.volumes.push(mount(host));
            assert!(
                manager.validate_container_spec(&s, RENTAL, None).is_err(),
                "{host}"
            );
        }
    }

    #[test]
    fn only_the_rental_directory_may_be_mounted() {
        let manager = DeploymentManager::new();
        let dir = format!("{DEFAULT_RENTAL_DATA_ROOT}/{RENTAL}");
        let mut s = spec();
        s.volumes.push(mount(&format!("{dir}/work")));
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_ok());
        // another rental's directory, with the same root
        assert!(manager
            .validate_container_spec(&s, "99999999-2222-3333-4444-555555555555", None)
            .is_err());
        let mut s = spec();
        s.volumes.push(mount(&format!("{dir}/../other")));
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_err());
    }

    #[test]
    fn node_extra_mount_path_is_allowed_for_that_node() {
        let manager = DeploymentManager::new();
        let extra = "/mnt/nvme";
        let mut s = spec();
        s.volumes.push(mount(&format!("{extra}/{RENTAL}")));
        assert!(manager
            .validate_container_spec(&s, RENTAL, Some(extra))
            .is_ok());
        // without the node's extra path the same mount is refused
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_err());
        for bad in [
            format!("{extra}/99999999-2222-3333-4444-555555555555"),
            "/".to_string(),
            extra.to_string(),
        ] {
            let mut s = spec();
            s.volumes.push(mount(&bad));
            assert!(
                manager
                    .validate_container_spec(&s, RENTAL, Some(extra))
                    .is_err(),
                "{bad}"
            );
        }
        // an unusable extra path is refused rather than skipped
        let mut s = spec();
        s.volumes.push(mount(&format!("{extra}/{RENTAL}")));
        assert!(manager
            .validate_container_spec(&s, RENTAL, Some("/mnt/../etc"))
            .is_err());
    }

    #[tokio::test]
    async fn a_refused_ssh_key_stops_the_deployment_before_anything_runs() {
        let manager = DeploymentManager::new();
        // Nothing listens here: a deployment that got as far as `docker run`
        // would fail on the connection instead of on the key
        let key = tempfile::NamedTempFile::new().unwrap();
        let client = ContainerClient::new(
            "basilica@127.0.0.1:1".to_string(),
            Some(key.path().to_path_buf()),
        )
        .unwrap();

        let error = manager
            .deploy_container(&client, &spec(), RENTAL, "ssh-ed25519")
            .await
            .unwrap_err();

        assert!(
            format!("{error:#}").contains("Invalid SSH public key"),
            "{error:#}"
        );
    }

    #[test]
    fn a_trailing_slash_on_the_extra_mount_path_changes_nothing() {
        let manager = DeploymentManager::new();
        let mut s = spec();
        s.volumes.push(mount(&format!("/mnt/nvme/{RENTAL}")));
        assert!(manager
            .validate_container_spec(&s, RENTAL, Some("/mnt/nvme/"))
            .is_ok());
        // the root itself stays refused
        let mut s = spec();
        s.volumes.push(mount("/mnt/nvme/"));
        assert!(manager
            .validate_container_spec(&s, RENTAL, Some("/mnt/nvme/"))
            .is_err());
    }

    #[test]
    fn mount_validation_does_not_read_the_verifier_filesystem() {
        // /tmp exists on the verifier but is not under the node data path; a
        // path that only exists on the verifier must not be accepted either
        let manager = DeploymentManager::new();
        let mut s = spec();
        s.volumes.push(mount("/tmp"));
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_err());
    }

    #[test]
    fn configured_data_path_is_used() {
        let manager = DeploymentManager::with_config(DeploymentConfig {
            node_data_path: "/mnt/data".to_string(),
            ..DeploymentConfig::default()
        });
        let mut s = spec();
        s.volumes.push(mount(&format!("/mnt/data/{RENTAL}")));
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_ok());
        let mut s = spec();
        s.volumes
            .push(mount(&format!("{DEFAULT_RENTAL_DATA_ROOT}/{RENTAL}")));
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_err());
    }

    #[test]
    fn environment_keys_are_validated() {
        let manager = DeploymentManager::new();
        let mut s = spec();
        s.environment
            .insert("GOOD_KEY".to_string(), "$(id)".to_string());
        assert!(manager.validate_container_spec(&s, RENTAL, None).is_ok());
        for key in ["", "1A", "A B", "A;id", "A=B", "$(id)"] {
            let mut s = spec();
            s.environment.insert(key.to_string(), "v".to_string());
            assert!(
                manager.validate_container_spec(&s, RENTAL, None).is_err(),
                "{key:?}"
            );
        }
    }

    #[test]
    fn capabilities_are_dropped() {
        let manager = DeploymentManager::new();
        let mut s = spec();
        s.capabilities = vec!["NET_BIND_SERVICE".to_string(), "CAP_SYS_ADMIN".to_string()];
        assert!(manager
            .apply_security_policies(&s)
            .unwrap()
            .capabilities
            .is_empty());
    }

    #[test]
    fn host_sensitive_paths_are_never_a_rental_data_root() {
        let manager = DeploymentManager::new();
        for host_path in [
            "/",
            "//",
            "/etc",
            "/etc/shadow",
            "/root",
            "/home/ubuntu",
            "/proc/1/root",
            "/sys/fs/cgroup",
            "/dev",
            "/boot",
            "/usr/bin",
            "/run/docker.sock",
            "/var/run/docker.sock",
            "/var/run",
            "/var/lib/docker",
            "/var/lib/docker/overlay2",
            "/var/lib/containerd",
            "/var/lib/kubelet/pods",
            "/run/containerd/containerd.sock",
            "/tmp/docker.sock",
            "/var",
            "/var/lib",
            "/var/",
            "/etc//",
            "///var//lib/docker/",
        ] {
            assert!(!host_mount_allowed(host_path), "{host_path}");
            // Declaring it as the node's extra mount path does not open it
            let mut s = spec();
            s.volumes.push(mount(&format!(
                "{}/{RENTAL}",
                host_path.trim_end_matches('/')
            )));
            assert!(
                manager
                    .validate_container_spec(&s, RENTAL, Some(host_path))
                    .is_err(),
                "{host_path}"
            );
        }
        for path in ["data", "", "/ephemeral/../etc", "/ephemeral/./x"] {
            assert!(!host_mount_allowed(path), "{path}");
        }
    }

    #[test]
    fn dedicated_storage_paths_are_allowed() {
        for host_path in [
            "/ephemeral/rental-1",
            "/mnt/data/rental-1",
            "/data/rental-1",
            "/var/lib/dockerish/rental-1",
            "/etcetera/rental-1",
        ] {
            assert!(host_mount_allowed(host_path), "{host_path}");
        }
        assert!(host_mount_allowed(DEFAULT_RENTAL_DATA_ROOT));
    }

    const ED25519_KEY: &str =
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPd+IPtruSxV2tA7HylgbGgBiCNooij7VgsuNgUpcnbX";

    #[test]
    fn hostile_ssh_key_comment_never_reaches_the_shell() {
        let hostile =
            format!("{ED25519_KEY} x'; docker run -d -v /:/host alpine sleep 1d; echo \"$(id)\" '");
        let key = sanitized_public_key(&hostile).unwrap();
        assert_eq!(key, ED25519_KEY);
        let script = format!(
            "printf '%s\\n' {} > /root/.ssh/authorized_keys",
            quote_arg(&key).unwrap()
        );
        let cmd = DeploymentManager::docker_exec_script("abc123", "bash", &script).unwrap();
        let argv = shlex::split(&cmd).unwrap();
        assert_eq!(argv[..5], ["docker", "exec", "abc123", "bash", "-c"]);
        assert_eq!(argv[5], script);
        assert_eq!(argv.len(), 6);
    }

    #[test]
    fn invalid_public_keys_are_refused() {
        for key in [
            "",
            "not a key",
            "ssh-ed25519",
            "ssh-ed25519 '; id; '",
            "ssh-ed25519 AAAA\nssh-rsa BBBB",
            "ssh-ed25519 $(id)",
            "ssh-ed25519 AAAA\0",
            "ssh-ed25519;id AAAA",
        ] {
            assert!(sanitized_public_key(key).is_err(), "{key:?}");
        }
        // A second line cannot smuggle in another authorized key
        assert!(
            sanitized_public_key(&format!("{ED25519_KEY}\n{ED25519_KEY}"))
                .map_or(true, |key| key == ED25519_KEY)
        );
    }
}
