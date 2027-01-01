use basilica_common::types::GpuCategory;
use basilica_sdk::types::RentalState;
use clap::{Parser, Subcommand, ValueEnum, ValueHint};
use std::path::PathBuf;

use crate::handlers::gpu_rental::GpuTarget;

/// Human and machine-readable formats supported by resource list commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    /// Choose the human-readable layout automatically
    Auto,
    /// Show only the required columns
    Compact,
    /// Show every column, even when the table exceeds the terminal width
    Wide,
    /// Emit machine-readable JSON
    Json,
}

/// Fully resolved output mode after combining `--json` and `-o`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedOutput {
    Auto,
    Compact,
    Wide,
    Json,
}

impl ResolvedOutput {
    pub fn resolve(json: bool, output: Option<OutputFormat>) -> Result<Self, String> {
        match (json, output) {
            (true, Some(OutputFormat::Auto | OutputFormat::Compact | OutputFormat::Wide)) => Err(
                "--json conflicts with -o auto, -o compact, and -o wide; use --json or -o json"
                    .to_string(),
            ),
            (true, None | Some(OutputFormat::Json)) | (false, Some(OutputFormat::Json)) => {
                Ok(Self::Json)
            }
            (false, Some(OutputFormat::Auto)) => Ok(Self::Auto),
            (false, Some(OutputFormat::Compact)) => Ok(Self::Compact),
            (false, Some(OutputFormat::Wide)) => Ok(Self::Wide),
            (false, None) => Ok(Self::Auto),
        }
    }

    pub const fn is_json(self) -> bool {
        matches!(self, Self::Json)
    }
}

/// CLI wrapper for ComputeCategory to implement ValueEnum
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ComputeCategoryArg {
    /// The Citadel - Datacenter providers
    #[value(
        name = "citadel",
        alias = "secure-cloud",
        alias = "secure",
        alias = "secure_cloud"
    )]
    SecureCloud,
    /// The Bourse - Provider-owned GPUs
    #[value(
        name = "bourse",
        alias = "community-cloud",
        alias = "community",
        alias = "community_cloud"
    )]
    CommunityCloud,
}

impl From<ComputeCategoryArg> for basilica_common::types::ComputeCategory {
    fn from(arg: ComputeCategoryArg) -> Self {
        match arg {
            ComputeCategoryArg::SecureCloud => basilica_common::types::ComputeCategory::SecureCloud,
            ComputeCategoryArg::CommunityCloud => {
                basilica_common::types::ComputeCategory::CommunityCloud
            }
        }
    }
}

/// Main CLI commands
#[derive(Subcommand, Debug, Clone)]
pub enum Commands {
    /// List available GPU resources
    #[command(alias = "list")]
    Ls {
        /// Filter by GPU category (e.g., 'h100', 'h200', 'b200') (optional)
        gpu_type: Option<GpuCategory>,

        /// Compute source: 'citadel' (The Citadel) or 'bourse' (The Bourse)
        #[arg(long, value_name = "TYPE")]
        compute: Option<ComputeCategoryArg>,

        #[command(flatten)]
        filters: ListFilters,

        /// Output format (default: auto; adapts columns to terminal width)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },

    /// Provision and start GPU instances
    #[command(alias = "start")]
    Up {
        /// GPU category to filter by (e.g., 'h100', 'a100', 'b200') (optional)
        target: Option<GpuTarget>,

        /// Compute source: 'citadel' (The Citadel) or 'bourse' (The Bourse)
        #[arg(long, value_name = "TYPE")]
        compute: Option<ComputeCategoryArg>,

        #[command(flatten)]
        options: Box<UpOptions>,
    },

    /// Cancel a keyed GPU start, even if the rental ID was never received
    CancelStart {
        /// Original private start key. Repeat until settled.
        #[arg(long)]
        idempotency_key: RentalStartKey,
    },

    /// List active rentals and their status
    Ps {
        /// Compute source: 'citadel' (The Citadel) or 'bourse' (The Bourse)
        #[arg(long, value_name = "TYPE")]
        compute: Option<ComputeCategoryArg>,

        #[command(flatten)]
        filters: PsFilters,

        /// Output format (default: auto; adapts columns to terminal width)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },

    /// Check instance status
    Status {
        /// Rental name or ID (optional)
        target: Option<String>,
    },

    /// View instance logs
    Logs {
        /// Rental name or ID (optional)
        target: Option<String>,

        #[command(flatten)]
        options: LogsOptions,
    },

    /// Terminate instance
    #[command(alias = "stop")]
    Down {
        /// Rental name or ID to terminate (optional)
        target: Option<String>,

        /// Compute source: 'citadel' (The Citadel) or 'bourse' (The Bourse)
        #[arg(long, value_name = "TYPE")]
        compute: Option<ComputeCategoryArg>,

        /// Stop all active rentals
        #[arg(long, conflicts_with = "target")]
        all: bool,
    },

    /// Restart instance container
    Restart {
        /// Rental name or ID to restart (optional)
        target: Option<String>,
    },

    /// Execute commands on instances
    Exec {
        /// Command to execute
        command: String,

        /// Rental name or ID (optional)
        #[arg(long)]
        target: Option<String>,

        /// Maximum total SSH execution duration in seconds, including connection setup
        /// (unbounded by default)
        #[arg(long, value_name = "SECS")]
        timeout: Option<u64>,
    },

    /// SSH into instances
    #[command(alias = "connect")]
    Ssh {
        /// Rental name or ID (optional)
        target: Option<String>,

        #[command(flatten)]
        options: SshOptions,
    },

    /// Copy files to/from instances
    Cp {
        /// Source path (local or rental_name:remote_path)
        #[arg(value_hint = ValueHint::AnyPath)]
        source: String,

        /// Destination path (local or rental_name:remote_path)
        #[arg(value_hint = ValueHint::AnyPath)]
        destination: String,
    },

    /// Log in to Templar
    Login {
        /// Use device authorization flow (for WSL, SSH, containers)
        #[arg(long)]
        device_code: bool,
    },

    /// Log out of Templar
    Logout,

    /// Test authentication token
    #[cfg(debug_assertions)]
    TestAuth {
        /// Test against Templar API instead of Auth0
        #[arg(long)]
        api: bool,
    },

    /// Tokens management commands
    Tokens {
        #[command(subcommand)]
        action: TokenAction,
    },

    /// SSH keys management commands
    SshKeys {
        #[command(subcommand)]
        action: SshKeyAction,
    },

    /// Provide GPU nodes to the Bourse: register, manage nodes, earnings and payouts
    ///
    /// Hidden until the Bourse opens. Set BASILICA_EXPERIMENTAL_PROVIDER=1 to use it.
    #[command(hide = true)]
    Provider {
        #[command(subcommand)]
        action: ProviderAction,
    },

    /// Fund your account with a card
    Fund {
        #[command(subcommand)]
        action: Option<FundAction>,

        /// Amount in USD ($5-$5000). Prompted for when omitted.
        #[arg(long, value_name = "AMOUNT")]
        usd: Option<u32>,
    },

    /// Check your account balance
    Balance,

    /// Upgrade the Templar CLI to a newer version
    Upgrade {
        /// Specific version to upgrade to (e.g., "0.5.4")
        #[arg(long)]
        version: Option<String>,

        /// Check for updates without installing
        #[arg(long)]
        dry_run: bool,
    },

    /// Deploy applications to Templar
    #[command(name = "deploy", visible_alias = "summon", alias = "d")]
    Deploy(Box<DeployCommand>),

    // Sibling verb to `deploy`: distributed training has a different
    // model (rendezvous, world-size triple, per-rank pods) from "run a
    // service", so it is its own subcommand group (SDK arch § 10).
    // `train preflight` and `nccl-baseline` are deliberately absent; bench
    // data is per-UD (SDK arch § 7 tenancy invariant).
    /// Distributed training commands (multi-rank PyTorch / NCCL jobs).
    ///
    /// To measure NCCL bandwidth for a run, start it with
    /// `tplr train up --bench on-start`, then read the result with
    /// `tplr train bench <name>`.
    #[command(name = "train")]
    Train(Box<TrainCommand>),

    /// Volume management commands
    Volumes {
        #[command(subcommand)]
        action: VolumeAction,
    },

    /// Install Templar agent skills for AI coding tools
    Skills(SkillsCommand),

    /// Sandboxes (beta): short-lived isolated containers for agents.
    ///
    /// Hidden while in beta. Set TPLR_EXPERIMENTAL_SANDBOX=1 to use it.
    #[command(hide = true, alias = "sb")]
    Sandbox(Box<SandboxCommand>),
}

/// `tplr sandbox ...`
#[derive(Parser, Debug, Clone)]
pub struct SandboxCommand {
    #[command(subcommand)]
    pub action: SandboxAction,
}

/// Sandbox profile (`agent` for interactive agents, `rl` for internal RL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SandboxProfileArg {
    Agent,
    Rl,
}

/// Sandbox egress profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SandboxNetworkArg {
    /// No egress at all (default)
    None,
    /// Package mirrors only
    Mirror,
    /// Public TCP 80/443 (payment-verified accounts)
    Internet,
}

/// A data-plane token scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SandboxScopeArg {
    /// exec, stdin, signal, cancel
    Exec,
    /// read_file, stat, list_dir
    #[value(name = "fs:read")]
    FsRead,
    /// write_file, mkdir, remove, rename
    #[value(name = "fs:write")]
    FsWrite,
    /// presigned object-store transfers
    Transfer,
}

/// `tplr sandbox create` options.
#[derive(clap::Args, Debug, Clone)]
pub struct SandboxCreateArgs {
    /// Profile (default: agent). `rl` is for internal RL callers only.
    #[arg(long, value_enum)]
    pub profile: Option<SandboxProfileArg>,

    /// Image (default: the platform's default sandbox image; must be allowlisted)
    #[arg(long)]
    pub image: Option<String>,

    /// CPU as a Kubernetes quantity, e.g. 2 or 500m
    #[arg(long)]
    pub cpu: Option<String>,

    /// Memory as a Kubernetes quantity, e.g. 4Gi
    #[arg(long)]
    pub memory: Option<String>,

    /// Ephemeral disk as a Kubernetes quantity, e.g. 10Gi
    #[arg(long)]
    pub disk: Option<String>,

    /// Lifetime in seconds; the sandbox is deleted after it (server enforces bounds)
    #[arg(long, value_name = "SECS")]
    pub ttl: Option<u32>,

    /// Delete the sandbox after this many idle seconds
    #[arg(long, value_name = "SECS", conflicts_with = "no_idle_timeout")]
    pub idle_timeout: Option<u32>,

    /// Disable idle teardown (TTL still applies)
    #[arg(long)]
    pub no_idle_timeout: bool,

    /// Egress profile
    #[arg(long, value_enum)]
    pub network: Option<SandboxNetworkArg>,

    /// Environment variable KEY=VALUE (repeatable). Do not put secrets here;
    /// use --env-file instead, which keeps them out of shell history
    #[arg(short = 'e', long = "env", value_name = "KEY=VALUE")]
    pub env: Vec<String>,

    /// Read KEY=VALUE lines from a file (blank lines and # comments ignored)
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    pub env_file: Option<PathBuf>,

    /// Group sandboxes under a job id (for listing and bulk delete)
    #[arg(long)]
    pub job_id: Option<String>,

    /// Replay the same body within 24 h only while the sandbox exists
    #[arg(long, value_name = "KEY")]
    pub idempotency_key: Option<String>,

    /// Wait until the sandbox is running
    #[arg(long)]
    pub wait: bool,

    /// How long --wait waits, in seconds
    #[arg(long, value_name = "SECS", default_value_t = 300, requires = "wait")]
    pub wait_timeout: u64,
}

/// `tplr sandbox exec` options.
#[derive(clap::Args, Debug, Clone)]
pub struct SandboxExecArgs {
    /// Sandbox id (sb-...)
    pub id: String,

    /// Run this string with /bin/sh -c instead of an argv
    #[arg(long, value_name = "SCRIPT", conflicts_with = "command")]
    pub shell: Option<String>,

    /// Working directory in the sandbox
    #[arg(long)]
    pub cwd: Option<String>,

    /// Environment variable KEY=VALUE for this command (repeatable)
    #[arg(short = 'e', long = "env", value_name = "KEY=VALUE")]
    pub env: Vec<String>,

    /// Kill the command after this many seconds (server default: 600; at
    /// most 960, the life of one sandbox connection)
    #[arg(long, value_name = "SECS")]
    pub timeout: Option<u32>,

    /// Forward local stdin to the command
    #[arg(long = "stdin")]
    pub forward_stdin: bool,

    /// Command and arguments, passed verbatim (no shell): `-- python -c "print(1)"`
    #[arg(
        value_name = "COMMAND",
        trailing_var_arg = true,
        allow_hyphen_values = true,
        required_unless_present = "shell"
    )]
    pub command: Vec<String>,
}

/// `tplr sandbox ...` subcommands.
#[derive(Subcommand, Debug, Clone)]
pub enum SandboxAction {
    /// Create a sandbox (billed per second until deleted or expired)
    Create(Box<SandboxCreateArgs>),

    /// List your sandboxes
    #[command(alias = "ls")]
    List {
        /// Only sandboxes of this job
        #[arg(long)]
        job_id: Option<String>,
    },

    /// Show one sandbox
    Status {
        /// Sandbox id (sb-...)
        id: String,
    },

    /// Delete sandboxes by id, or every sandbox of a job
    #[command(alias = "rm")]
    Delete {
        /// Sandbox ids (sb-...)
        #[arg(required_unless_present = "job_id")]
        ids: Vec<String>,

        /// Delete every sandbox of this job instead
        #[arg(long, conflicts_with = "ids")]
        job_id: Option<String>,

        /// Skip the confirmation prompt
        #[arg(short, long)]
        yes: bool,
    },

    /// Run a command and stream its output; exits with the command's code
    Exec(Box<SandboxExecArgs>),

    /// Line-based interactive shell (no TTY: full-screen programs will not
    /// work; ends after at most 960 s, the life of one sandbox connection)
    Shell {
        /// Sandbox id (sb-...)
        id: String,

        /// Shell to run
        #[arg(long, default_value = "/bin/sh")]
        shell: String,

        /// Working directory in the sandbox
        #[arg(long)]
        cwd: Option<String>,
    },

    /// Copy a file to or from a sandbox: `cp ./a sb-ID:/workspace/a` or `cp sb-ID:/workspace/a ./a`
    Cp {
        /// Source: local path or sb-ID:/path
        #[arg(value_hint = ValueHint::AnyPath)]
        source: String,

        /// Destination: local path or sb-ID:/path
        #[arg(value_hint = ValueHint::AnyPath)]
        destination: String,
    },

    /// Mint a data-plane token for direct WebSocket use (printed to stdout), or revoke all tokens
    Token {
        /// Sandbox id (sb-...)
        id: String,

        /// Limit the token to these scopes (default: all)
        #[arg(long, value_enum, value_delimiter = ',')]
        scope: Vec<SandboxScopeArg>,

        /// Token lifetime in seconds (at most 900)
        #[arg(long, value_name = "SECS")]
        ttl: Option<u32>,

        /// Revoke every token issued for the sandbox instead
        #[arg(long, conflicts_with_all = ["scope", "ttl"])]
        revoke: bool,
    },
}

/// Agent skills command with shared target flags.
#[derive(Parser, Debug, Clone)]
pub struct SkillsCommand {
    #[command(subcommand)]
    pub action: Option<SkillsAction>,

    /// Target specific agent(s) instead of auto-detected agents
    #[arg(long, value_name = "AGENT", global = true)]
    pub agent: Vec<String>,

    /// Skip confirmation prompts
    #[arg(short = 'y', long, global = true)]
    pub yes: bool,
}

/// Agent skills actions
#[derive(Subcommand, Debug, Clone)]
pub enum SkillsAction {
    /// Install Templar agent skills
    #[command(visible_alias = "update")]
    Install,

    /// Uninstall Templar agent skills
    #[command(alias = "remove")]
    Uninstall,

    /// List available skills and install targets
    List,
}

/// Fund management actions
#[derive(Subcommand, Debug, Clone)]
pub enum FundAction {
    /// List card payments
    List {
        /// Limit number of results (default: 50)
        #[arg(long, default_value = "50")]
        limit: u32,

        /// Offset for pagination (default: 0)
        #[arg(long, default_value = "0")]
        offset: u32,

        /// Output format (default: auto)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },
}

/// Bourse provider actions
#[derive(Subcommand, Debug, Clone)]
pub enum ProviderAction {
    /// Register your account as a provider
    Register {
        #[arg(long)]
        display_name: String,
        #[arg(long)]
        contact_email: String,
        /// Country of residence (ISO 3166-1 alpha-2)
        #[arg(long)]
        country_code: String,
        /// Provider terms version you accept (required: acceptance is an explicit act)
        #[arg(long)]
        terms_version: String,
    },

    /// Show your provider profile
    Show,

    /// Manage your nodes
    Node {
        #[command(subcommand)]
        action: ProviderNodeAction,
    },

    /// Show settled earnings
    Earnings {
        /// Start of the range (RFC 3339)
        #[arg(long)]
        from: Option<String>,
        /// End of the range (RFC 3339)
        #[arg(long)]
        to: Option<String>,
    },

    /// Manage your payout address
    Wallet {
        #[command(subcommand)]
        action: ProviderWalletAction,
    },

    /// Show your balance and past payouts
    Payouts,
}

/// Bourse provider node actions
#[derive(Subcommand, Debug, Clone)]
pub enum ProviderNodeAction {
    /// Register a node
    Add {
        /// Public IPv4 address of the node
        #[arg(long)]
        ip: String,
        #[arg(long, default_value_t = 22)]
        port: u16,
        /// SSH user with Docker access (root-equivalent; dedicate the machine)
        #[arg(long)]
        user: String,
        /// Price per GPU-hour in cents
        #[arg(long)]
        price_cents: u32,
        /// File with the node's host public keys (/etc/ssh/ssh_host_*_key.pub)
        #[arg(long = "host-keys")]
        host_keys_file: std::path::PathBuf,
    },
    /// List your nodes
    List,
    /// Show one node
    Show { node_id: uuid::Uuid },
    /// Change a node's price
    SetPrice {
        node_id: uuid::Uuid,
        #[arg(long)]
        price_cents: u32,
    },
    /// Replace a node's host keys (the node is verified again)
    SetHostKeys {
        node_id: uuid::Uuid,
        #[arg(long = "host-keys")]
        host_keys_file: std::path::PathBuf,
    },
    /// Stop new rentals and retire the node after its last rental
    Retire { node_id: uuid::Uuid },
    /// Print the authorized_keys lines to install on the node
    SetupLines { node_id: uuid::Uuid },
    /// Ask for another address-claim probe (at most 3 a day)
    Probe { node_id: uuid::Uuid },
}

/// Bourse provider payout-address actions
#[derive(Subcommand, Debug, Clone)]
pub enum ProviderWalletAction {
    /// Get the message to sign to bind an address
    Challenge {
        /// 0x-prefixed Base address you control
        address: String,
        /// What the signature is for; each purpose has its own message
        #[arg(long, value_parser = ["bind", "unfreeze", "cosign"], default_value = "bind")]
        purpose: String,
        /// For `--purpose cosign`: the new address the current address approves
        #[arg(long, required_if_eq("purpose", "cosign"))]
        change_to: Option<String>,
    },
    /// Bind the address with your signature
    Set {
        #[arg(long)]
        address: String,
        #[arg(long)]
        nonce: String,
        #[arg(long)]
        signature: String,
        /// For a change: nonce of the current address's co-signature
        #[arg(long, requires = "cosign_signature")]
        cosign_nonce: Option<String>,
        /// For a change: the current address's signature over the change
        #[arg(long, requires = "cosign_nonce")]
        cosign_signature: Option<String>,
    },
    /// Show the effective and pending address
    Show,
    /// Stop all payouts until you unfreeze with a fresh challenge
    Freeze,
    /// Resume payouts with your signature over a fresh challenge
    Unfreeze {
        #[arg(long)]
        nonce: String,
        #[arg(long)]
        signature: String,
    },
    /// Cancel a pending address change
    CancelPending,
}

/// Trust mode accepted by `tokens create --inference`
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TrustModeArg {
    /// Prompt cache isolated to this key (default, most isolating)
    Key,
    /// One prompt-cache scope shared across all of your account's keys
    Account,
}

impl From<TrustModeArg> for basilica_sdk::TrustMode {
    fn from(arg: TrustModeArg) -> Self {
        match arg {
            TrustModeArg::Key => basilica_sdk::TrustMode::Key,
            TrustModeArg::Account => basilica_sdk::TrustMode::Account,
        }
    }
}

/// Token management actions
#[derive(Subcommand, Debug, Clone)]
pub enum TokenAction {
    /// Create a new API key
    Create {
        /// Name for the API key (will prompt if not provided)
        name: Option<String>,

        /// Mint a signed key for managed inference instead of a Templar API token
        #[arg(long)]
        inference: bool,

        /// Trust mode for the inference key (default: key)
        #[arg(long, value_enum, requires = "inference")]
        trust_mode: Option<TrustModeArg>,

        /// Expire the inference key after N hours or days, for example 24h or 30d
        #[arg(
            long,
            value_name = "N(h|d)",
            value_parser = crate::cli::handlers::tokens::parse_expires_in,
            requires = "inference"
        )]
        expires_in: Option<chrono::TimeDelta>,
    },

    /// List all API keys
    List {
        /// Output format (default: auto)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },

    /// Revoke an API key
    Revoke {
        /// Name of the API key to revoke (will prompt if not provided)
        name: Option<String>,

        /// Skip confirmation prompt
        #[arg(long, short = 'y')]
        yes: bool,
    },
}

/// SSH key management actions
#[derive(Subcommand, Debug, Clone)]
pub enum SshKeyAction {
    /// Add a new SSH key
    Add {
        /// Name for the SSH key (will prompt if not provided)
        #[arg(short, long)]
        name: Option<String>,

        /// Path to SSH public key file (default: auto-detect from ~/.ssh/)
        #[arg(short, long, value_hint = ValueHint::FilePath)]
        file: Option<PathBuf>,
    },

    /// List registered SSH keys
    List,

    /// Delete the registered SSH key
    Delete {
        /// Skip confirmation prompt
        #[arg(long, short = 'y')]
        yes: bool,
    },
}

/// Volume management actions
#[derive(Subcommand, Debug, Clone)]
pub enum VolumeAction {
    /// Create a new volume
    Create {
        /// Volume name (unique per user, will prompt if not provided)
        #[arg(short, long)]
        name: Option<String>,

        /// Volume size in GB (1-10240, will prompt if not provided)
        #[arg(short, long)]
        size: Option<u32>,

        /// Availability-zone root (e.g., cyan, will prompt if not provided)
        #[arg(short, long)]
        provider: Option<String>,

        /// Templar region segment (e.g., us-texas-1, ca-quebec-1, will prompt if not provided)
        #[arg(short, long)]
        region: Option<String>,

        /// Optional description
        #[arg(short, long)]
        description: Option<String>,
    },

    /// List all volumes
    #[command(alias = "ls")]
    List {
        /// Output format (default: auto)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },

    /// Delete a volume (must be detached first)
    #[command(alias = "rm")]
    Delete {
        /// Volume ID or name (will prompt if not provided)
        volume: Option<String>,

        /// Skip confirmation prompt
        #[arg(long, short = 'y')]
        yes: bool,
    },

    /// Attach a volume to a rental
    Attach {
        /// Volume ID or name (will prompt if not provided)
        volume: Option<String>,

        /// Rental name or ID to attach to (will prompt if not provided)
        #[arg(long)]
        rental: Option<String>,
    },

    /// Detach a volume from its current rental
    Detach {
        /// Volume ID or name (will prompt if not provided)
        volume: Option<String>,

        /// Skip confirmation prompt
        #[arg(long, short = 'y')]
        yes: bool,
    },
}

impl Commands {
    /// Check if this command requires authentication
    pub fn requires_auth(&self) -> bool {
        match self {
            // GPU rental commands require authentication
            Commands::Ls { .. }
            | Commands::Up { .. }
            | Commands::CancelStart { .. }
            | Commands::Ps { .. }
            | Commands::Status { .. }
            | Commands::Logs { .. }
            | Commands::Down { .. }
            | Commands::Restart { .. }
            | Commands::Exec { .. }
            | Commands::Ssh { .. }
            | Commands::Cp { .. }
            | Commands::Tokens { .. }
            | Commands::SshKeys { .. }
            | Commands::Provider { .. }
            | Commands::Volumes { .. }
            | Commands::Fund { .. }
            | Commands::Balance => true,

            // Deploy commands: most require auth, except Metadata (public endpoint)
            Commands::Deploy(cmd) => !matches!(cmd.action, Some(DeployAction::Metadata { .. })),

            // Train commands always require auth (no public surface).
            Commands::Train(_) => true,

            // Sandbox commands call the API (the beta gate is checked first).
            Commands::Sandbox(_) => true,

            // Authentication commands don't require auth
            Commands::Login { .. }
            | Commands::Logout
            | Commands::Upgrade { .. }
            | Commands::Skills(_) => false,

            // Test auth command requires authentication
            #[cfg(debug_assertions)]
            Commands::TestAuth { .. } => true,
        }
    }
}

/// Filters for listing GPUs
#[derive(clap::Args, Debug, Clone)]
pub struct ListFilters {
    /// Minimum GPU count
    #[arg(long)]
    pub gpu_min: Option<u32>,

    /// Maximum GPU count
    #[arg(long)]
    pub gpu_max: Option<u32>,

    /// Maximum price per hour
    #[arg(long)]
    pub price_max: Option<f64>,

    /// Minimum memory in GB
    #[arg(long)]
    pub memory_min: Option<u32>,

    /// Filter by country code (e.g., US, UK, DE)
    #[arg(long)]
    pub country: Option<String>,

    /// Filter by interconnect type (e.g., SXM, PCIe)
    #[arg(long)]
    pub interconnect: Option<String>,

    /// Filter by region (geo codes: US, CA, EU, APAC or region substrings)
    #[arg(long)]
    pub region: Option<String>,

    /// Show only spot offerings
    #[arg(long, conflicts_with = "exclude_spot")]
    pub spot: bool,

    /// Exclude spot offerings
    #[arg(long, conflicts_with = "spot")]
    pub exclude_spot: bool,
}

/// Keep caller keys out of diagnostic output that formats parsed commands.
#[derive(Clone)]
pub struct RentalStartKey(pub(crate) String);

impl From<String> for RentalStartKey {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl std::fmt::Debug for RentalStartKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[redacted]")
    }
}

/// Options for provisioning instances
#[derive(clap::Args, Debug, Clone)]
pub struct UpOptions {
    /// Citadel GPU or CPU offering ID from `tplr ls -o wide` or `tplr --json ls`
    #[arg(
        long,
        conflicts_with_all = [
            "target",
            "compute",
            "gpu_count",
            "max_hourly_rate",
            "image",
            "env",
            "ports",
            "cpu_cores",
            "memory_mb",
            "storage_mb",
            "command",
            "country",
            "interconnect",
            "region",
            "spot",
            "exclude_spot"
        ]
    )]
    pub offering_id: Option<String>,

    /// Private sc1- start key. Reuse the original key and identical parameters on retry.
    #[arg(long, requires_all = ["offering_id", "name"], conflicts_with = "ssh_key")]
    pub idempotency_key: Option<RentalStartKey>,

    /// Registered SSH key ID to pin on a keyed start or replay
    #[arg(long, requires = "idempotency_key", conflicts_with = "ssh_key")]
    pub ssh_public_key_id: Option<String>,

    /// Exact GPU count required
    #[arg(long)]
    pub gpu_count: Option<u32>,

    /// Maximum USD per GPU-hour for community cloud rentals
    #[arg(long)]
    pub max_hourly_rate: Option<f64>,

    /// Docker image to run (Bourse only)
    #[arg(long)]
    pub image: Option<String>,

    /// Environment variables (KEY=VALUE) (Bourse only)
    #[arg(long)]
    pub env: Vec<String>,

    /// Rental name (lowercase letters, digits, dash, underscore; max 64 chars)
    #[arg(long)]
    pub name: Option<String>,

    /// SSH public key file path
    #[arg(long, value_hint = ValueHint::FilePath)]
    pub ssh_key: Option<PathBuf>,

    /// Port mappings (host:container) (Bourse only)
    #[arg(long)]
    pub ports: Vec<String>,

    /// CPU cores (Bourse only)
    #[arg(long)]
    pub cpu_cores: Option<f64>,

    /// Memory in MB (Bourse only)
    #[arg(long)]
    pub memory_mb: Option<i64>,

    /// Storage in MB (Bourse only)
    #[arg(long)]
    pub storage_mb: Option<i64>,

    /// Command to run (Bourse only)
    #[arg(long)]
    pub command: Vec<String>,

    /// Filter by country code (e.g., US, UK, DE)
    #[arg(long)]
    pub country: Option<String>,

    /// Create rental in detached mode (don't auto-connect via SSH)
    #[arg(short = 'd', long)]
    pub detach: bool,

    /// Filter by interconnect type (e.g., SXM, PCIe)
    #[arg(long)]
    pub interconnect: Option<String>,

    /// Filter by region (geo codes: US, CA, EU, APAC or region substrings)
    #[arg(long)]
    pub region: Option<String>,

    /// Prefer spot offerings
    #[arg(long, conflicts_with = "exclude_spot")]
    pub spot: bool,

    /// Exclude spot offerings
    #[arg(long, conflicts_with = "spot")]
    pub exclude_spot: bool,
}

/// Filters for listing active rentals
#[derive(clap::Args, Debug, Clone)]
pub struct PsFilters {
    /// Filter by status (defaults to 'active' if not specified)
    #[arg(long, value_enum)]
    pub status: Option<RentalState>,

    /// Filter by GPU type
    #[arg(long)]
    pub gpu_type: Option<String>,

    /// Minimum GPU count
    #[arg(long)]
    pub min_gpu_count: Option<u32>,

    /// Show rental history instead of active rentals
    #[arg(long)]
    pub history: bool,
}

/// Options for viewing logs
#[derive(clap::Args, Debug, Clone)]
pub struct LogsOptions {
    /// Follow logs in real-time
    #[arg(short, long)]
    pub follow: bool,

    /// Number of lines to tail
    #[arg(long)]
    pub tail: Option<u32>,
}

/// Options for SSH connections
#[derive(clap::Args, Debug, Clone)]
pub struct SshOptions {
    /// Local port forwarding (local_port:remote_host:remote_port)
    #[arg(short = 'L', long)]
    pub local_forward: Vec<String>,

    /// Remote port forwarding (remote_port:local_host:local_port)
    #[arg(short = 'R', long)]
    pub remote_forward: Vec<String>,
}

// ============================================================================
// Deploy Command Definitions
// ============================================================================

/// Deploy command with subcommands and options
#[derive(clap::Parser, Debug, Clone)]
pub struct DeployCommand {
    #[command(subcommand)]
    pub action: Option<DeployAction>,

    /// Source file or Docker image to deploy
    #[arg(value_name = "SOURCE")]
    pub source: Option<String>,

    #[command(flatten)]
    pub naming: NamingOptions,

    #[command(flatten)]
    pub resources: ResourceOptions,

    #[command(flatten)]
    pub gpu: GpuOptions,

    #[command(flatten)]
    pub storage: StorageOptions,

    #[command(flatten)]
    pub topology_spread: TopologySpreadOptions,

    #[command(flatten)]
    pub websocket: WebSocketOptions,

    #[command(flatten)]
    pub health: HealthCheckOptions,

    #[command(flatten)]
    pub networking: NetworkingOptions,

    #[command(flatten)]
    pub lifecycle: LifecycleOptions,

    /// Output as JSON
    #[arg(long, global = true)]
    pub json: bool,

    /// Show detailed deployment phases during progress
    #[arg(long, global = true)]
    pub show_phases: bool,
}

/// Naming and identification options
#[derive(clap::Args, Debug, Clone, Default)]
pub struct NamingOptions {
    /// Deployment name (auto-generated if not specified)
    #[arg(short, long)]
    pub name: Option<String>,

    /// Docker image (default: python:3.11-slim for .py files)
    #[arg(long)]
    pub image: Option<String>,

    /// Number of replicas (default: 1)
    #[arg(long, default_value = "1")]
    pub replicas: u32,
}

/// Resource allocation options (limits and requests)
#[derive(clap::Args, Debug, Clone)]
pub struct ResourceOptions {
    /// CPU limit (e.g., "500m", "2")
    #[arg(long, default_value = "500m")]
    pub cpu: String,

    /// Memory limit (e.g., "512Mi", "2Gi")
    #[arg(long, default_value = "512Mi")]
    pub memory: String,

    /// CPU request (defaults to cpu limit)
    #[arg(long)]
    pub cpu_request: Option<String>,

    /// Memory request (defaults to memory limit)
    #[arg(long)]
    pub memory_request: Option<String>,
}

impl Default for ResourceOptions {
    fn default() -> Self {
        Self {
            cpu: "500m".to_string(),
            memory: "512Mi".to_string(),
            cpu_request: None,
            memory_request: None,
        }
    }
}

/// GPU configuration options
#[derive(clap::Args, Debug, Clone, Default)]
pub struct GpuOptions {
    /// Number of GPUs (1-8)
    #[arg(long)]
    pub gpu: Option<u32>,

    /// GPU model requirements (e.g., "A100", "H100")
    #[arg(long)]
    pub gpu_model: Vec<String>,

    /// Minimum CUDA version (e.g., "12.0")
    #[arg(long)]
    pub cuda_version: Option<String>,

    /// Minimum GPU memory in GB
    #[arg(long)]
    pub gpu_memory_gb: Option<u32>,

    /// GPU vendor (nvidia, amd)
    #[arg(long)]
    pub gpu_vendor: Option<String>,

    /// Node selector labels (format: key=value, can be specified multiple times)
    #[arg(long, value_name = "KEY=VALUE")]
    pub node_selector: Vec<String>,

    /// Preferred node affinity labels (soft constraint, format: key=value)
    #[arg(long, value_name = "KEY=VALUE")]
    pub prefer_node: Vec<String>,

    /// Required node affinity labels (hard constraint, format: key=value)
    #[arg(long, value_name = "KEY=VALUE")]
    pub require_node: Vec<String>,

    /// GPU interconnect type (e.g., SXM, PCIe)
    #[arg(long)]
    pub interconnect: Option<String>,

    /// Region preference (geo codes: US, CA, EU, APAC)
    #[arg(long)]
    pub region: Option<String>,

    /// Prefer spot instances (preferredDuringScheduling)
    #[arg(long, conflicts_with = "exclude_spot")]
    pub spot: bool,

    /// Exclude spot instances (NotIn scheduling)
    #[arg(long, conflicts_with = "spot")]
    pub exclude_spot: bool,
}

/// Storage configuration options
#[derive(clap::Args, Debug, Clone)]
pub struct StorageOptions {
    /// Enable persistent storage
    #[arg(long)]
    pub storage: bool,

    /// Storage mount path (default: /data)
    #[arg(long, default_value = "/data")]
    pub storage_path: String,

    /// Storage cache size in MB (default: 2048)
    #[arg(long, default_value = "2048")]
    pub storage_cache_mb: usize,

    /// Storage sync interval in ms (default: 1000)
    #[arg(long, default_value = "1000")]
    pub storage_sync_ms: u64,
}

impl Default for StorageOptions {
    fn default() -> Self {
        Self {
            storage: false,
            storage_path: "/data".to_string(),
            storage_cache_mb: 2048,
            storage_sync_ms: 1000,
        }
    }
}

/// CLI argument for spread mode
#[derive(Debug, Clone, Copy, ValueEnum, Default)]
pub enum SpreadModeArg {
    /// Best-effort spreading (ScheduleAnyway)
    #[default]
    Preferred,
    /// Strict spreading (DoNotSchedule)
    Required,
    /// One pod per node (pod anti-affinity)
    #[value(name = "unique-nodes", alias = "unique_nodes")]
    UniqueNodes,
}

/// Topology spread configuration options
#[derive(clap::Args, Debug, Clone)]
pub struct TopologySpreadOptions {
    /// Pod spreading mode: preferred, required, or unique-nodes
    /// - preferred: Best-effort spreading (default)
    /// - required: Strict spreading, pods fail to schedule if constraints unsatisfied
    /// - unique-nodes: One pod per node guaranteed (for unique IP requirements)
    #[arg(long, value_name = "MODE")]
    pub spread_mode: Option<SpreadModeArg>,

    /// Shorthand for --spread-mode unique-nodes (one pod per node)
    #[arg(long, conflicts_with = "spread_mode")]
    pub unique_nodes: bool,

    /// Maximum skew for pod spreading (1-10, default: 1)
    /// Only applies to preferred and required modes
    #[arg(long, default_value = "1")]
    pub max_skew: i32,

    /// Topology key for spreading
    /// - kubernetes.io/hostname (default, node-level)
    /// - topology.kubernetes.io/zone (zone-level)
    /// - topology.kubernetes.io/region (region-level)
    #[arg(long, default_value = "kubernetes.io/hostname")]
    pub topology_key: String,
}

impl Default for TopologySpreadOptions {
    fn default() -> Self {
        Self {
            spread_mode: None,
            unique_nodes: false,
            max_skew: 1,
            topology_key: "kubernetes.io/hostname".to_string(),
        }
    }
}

/// WebSocket configuration options
#[derive(clap::Args, Debug, Clone)]
pub struct WebSocketOptions {
    /// Enable WebSocket support for long-lived connections
    #[arg(long)]
    pub websocket: bool,

    /// WebSocket idle timeout in seconds (60-3600, default: 1800)
    #[arg(long, default_value = "1800")]
    pub ws_idle_timeout: u32,
}

impl Default for WebSocketOptions {
    fn default() -> Self {
        Self {
            websocket: false,
            ws_idle_timeout: 1800,
        }
    }
}

/// Health check configuration options
#[derive(clap::Args, Debug, Clone, Default)]
pub struct HealthCheckOptions {
    /// HTTP path for liveness probe
    #[arg(long)]
    pub liveness_path: Option<String>,

    /// HTTP path for readiness probe
    #[arg(long)]
    pub readiness_path: Option<String>,

    /// HTTP path for startup probe (delays liveness/readiness until app is ready)
    #[arg(long)]
    pub startup_path: Option<String>,

    /// Shorthand for all probes (same path)
    #[arg(long)]
    pub health_path: Option<String>,

    /// Port for health probes (defaults to primary container port)
    #[arg(long)]
    pub health_port: Option<u16>,

    /// Initial delay before liveness/readiness probes start (seconds)
    #[arg(long, default_value = "30")]
    pub health_initial_delay: u32,

    /// Probe interval (seconds)
    #[arg(long, default_value = "10")]
    pub health_period: u32,

    /// Probe timeout (seconds)
    #[arg(long, default_value = "5")]
    pub health_timeout: u32,

    /// Failure threshold before restart
    #[arg(long, default_value = "3")]
    pub health_failure_threshold: u32,

    /// Startup probe failure threshold (higher for slow-starting apps)
    #[arg(long, default_value = "30")]
    pub startup_failure_threshold: u32,
}

/// Networking options
#[derive(clap::Args, Debug, Clone)]
pub struct NetworkingOptions {
    /// Container ports (format: PORT[:NAME], e.g., 8000:http, 9090:metrics)
    #[arg(short, long, value_name = "PORT[:NAME]", default_value = "8000")]
    pub port: Vec<String>,

    /// Make deployment private (requires share token for access).
    /// By default, deployments are public.
    #[arg(long)]
    pub private: bool,

    /// Environment variables (KEY=VALUE)
    #[arg(short, long, value_name = "KEY=VALUE")]
    pub env: Vec<String>,

    /// Additional pip packages to install
    #[arg(long, num_args = 1..)]
    pub pip: Vec<String>,

    /// Enroll deployment in public metadata so others can verify what it runs
    #[arg(long)]
    pub public_metadata: bool,
}

impl NetworkingOptions {
    /// Resolve whether deployment should be public.
    /// Default is public unless --private is specified.
    pub fn is_public(&self) -> bool {
        !self.private
    }
}

impl Default for NetworkingOptions {
    fn default() -> Self {
        Self {
            port: vec!["8000".to_string()],
            private: false,
            env: vec![],
            pip: vec![],
            public_metadata: false,
        }
    }
}

/// Lifecycle options
#[derive(clap::Args, Debug, Clone)]
pub struct LifecycleOptions {
    /// Time-to-live in seconds (60-604800, auto-delete after expiry)
    #[arg(long)]
    pub ttl: Option<u32>,

    /// Deployment timeout in seconds
    #[arg(long, default_value = "300")]
    pub timeout: u32,

    /// Don't wait for deployment to be ready
    #[arg(long)]
    pub detach: bool,

    /// Termination grace period in seconds
    #[arg(long, default_value = "30")]
    pub grace_period: u32,

    /// Skip GPU resource correlation validation (use with caution)
    #[arg(long)]
    pub skip_gpu_validation: bool,
}

impl Default for LifecycleOptions {
    fn default() -> Self {
        Self {
            ttl: None,
            timeout: 300,
            detach: false,
            grace_period: 30,
            skip_gpu_validation: false,
        }
    }
}

/// Deploy subcommands
#[derive(Subcommand, Debug, Clone)]
pub enum DeployAction {
    /// List all deployments
    #[command(name = "ls", visible_alias = "list")]
    List {
        /// Output format (default: auto)
        #[arg(short = 'o', long = "output", value_enum)]
        output: Option<OutputFormat>,
    },

    /// Get deployment status
    #[command(name = "status", visible_alias = "get")]
    Status {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
        /// Show share token status for private deployments
        #[arg(long)]
        show_token: bool,
    },

    /// Stream deployment logs
    #[command(name = "logs")]
    Logs {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
        /// Follow log output
        #[arg(short, long)]
        follow: bool,
        /// Number of lines to show from end
        #[arg(long)]
        tail: Option<u32>,
    },

    /// Delete a deployment
    #[command(name = "delete", visible_alias = "rm")]
    Delete {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
        /// Skip confirmation
        #[arg(short, long)]
        yes: bool,
    },

    /// Scale deployment replicas
    #[command(name = "scale")]
    Scale {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
        /// Number of replicas
        #[arg(long)]
        replicas: u32,
    },

    /// Restart a deployment (rolling restart)
    #[command(name = "restart")]
    Restart {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
    },

    /// Manage share tokens for private deployments
    #[command(name = "share-token")]
    ShareToken {
        #[command(subcommand)]
        action: ShareTokenAction,
    },

    /// Manage public metadata enrollment, which lets others verify what a deployment runs
    #[command(name = "enroll-metadata")]
    EnrollMetadata {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
        /// Enable public metadata enrollment
        #[arg(long)]
        enable: bool,
        /// Disable public metadata enrollment
        #[arg(long, conflicts_with = "enable")]
        disable: bool,
    },

    /// View public metadata for a deployment (no authentication required)
    #[command(name = "metadata")]
    Metadata {
        /// Instance name to look up
        name: String,
    },

    /// Deploy vLLM inference server
    #[command(name = "vllm")]
    Vllm {
        /// HuggingFace model ID (default: Qwen/Qwen3-0.6B)
        model: Option<String>,

        #[command(flatten)]
        common: TemplateCommonOptions,

        #[command(flatten)]
        vllm: VllmOptions,
    },

    /// Deploy SGLang inference server
    #[command(name = "sglang")]
    Sglang {
        /// HuggingFace model ID (default: Qwen/Qwen2.5-0.5B-Instruct)
        model: Option<String>,

        #[command(flatten)]
        common: TemplateCommonOptions,

        #[command(flatten)]
        sglang: SglangOptions,
    },

    /// Deploy Tau agent
    #[command(name = "tau")]
    Tau {
        #[command(flatten)]
        common: TemplateCommonOptions,

        #[command(flatten)]
        tau: TauOptions,
    },
}

/// Share token management actions
#[derive(Subcommand, Debug, Clone)]
pub enum ShareTokenAction {
    /// Regenerate share token (creates new token, invalidates previous)
    #[command(name = "regenerate", visible_alias = "create")]
    Regenerate {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
    },

    /// Check if share token exists for a deployment
    #[command(name = "status")]
    Status {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,
    },

    /// Revoke share token (deployment becomes inaccessible via share URL)
    #[command(name = "revoke", visible_alias = "delete")]
    Revoke {
        /// Deployment name (interactive selection if omitted)
        name: Option<String>,

        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

/// Common options for deployment templates (vLLM, SGLang, etc.)
#[derive(clap::Args, Debug, Clone, Default)]
pub struct TemplateCommonOptions {
    /// Deployment name (auto-generated if not specified)
    #[arg(short, long)]
    pub name: Option<String>,

    /// Number of GPUs (auto-detected if not specified)
    #[arg(long)]
    pub gpu: Option<u32>,

    /// GPU model requirements (e.g., "A100", "H100")
    #[arg(long)]
    pub gpu_model: Vec<String>,

    /// Memory allocation (default: 16Gi)
    #[arg(long, default_value = "16Gi")]
    pub memory: String,

    /// Disable persistent storage cache
    #[arg(long)]
    pub no_storage: bool,

    /// Time-to-live in seconds
    #[arg(long)]
    pub ttl: Option<u32>,

    /// Deployment timeout in seconds
    #[arg(long, default_value = "600")]
    pub timeout: u32,

    /// Environment variables (KEY=VALUE)
    #[arg(short, long, value_name = "KEY=VALUE")]
    pub env: Vec<String>,

    /// Don't wait for deployment to be ready
    #[arg(long)]
    pub detach: bool,

    /// Output as JSON
    #[arg(long)]
    pub json: bool,
}

/// vLLM-specific deployment options
#[derive(clap::Args, Debug, Clone, Default)]
pub struct VllmOptions {
    /// Tensor parallel size (number of GPUs for parallelism)
    #[arg(long)]
    pub tensor_parallel_size: Option<u32>,

    /// Maximum model length (sequence length)
    #[arg(long)]
    pub max_model_len: Option<u32>,

    /// Model dtype (auto, float16, bfloat16, float32)
    #[arg(long)]
    pub dtype: Option<String>,

    /// Quantization method (awq, gptq, squeezellm, fp8)
    #[arg(long)]
    pub quantization: Option<String>,

    /// OpenAI API model name
    #[arg(long)]
    pub served_model_name: Option<String>,

    /// API key for authentication
    #[arg(long)]
    pub api_key: Option<String>,

    /// GPU memory utilization (0.0-1.0)
    #[arg(long)]
    pub gpu_memory_utilization: Option<f32>,

    /// Disable CUDA graphs (use eager mode)
    #[arg(long)]
    pub enforce_eager: bool,

    /// Trust remote code from HuggingFace
    #[arg(long)]
    pub trust_remote_code: bool,
}

/// SGLang-specific deployment options
#[derive(clap::Args, Debug, Clone, Default)]
pub struct SglangOptions {
    /// Tensor parallel size (number of GPUs for parallelism)
    #[arg(long)]
    pub tensor_parallel_size: Option<u32>,

    /// Maximum context length
    #[arg(long)]
    pub context_length: Option<u32>,

    /// Quantization method
    #[arg(long)]
    pub quantization: Option<String>,

    /// Static memory fraction (0.0-1.0)
    #[arg(long)]
    pub mem_fraction_static: Option<f32>,

    /// Trust remote code from HuggingFace
    #[arg(long)]
    pub trust_remote_code: bool,
}

/// Tau-specific deployment options
#[derive(clap::Args, Debug, Clone)]
pub struct TauOptions {
    /// Telegram bot token (from `@BotFather`)
    #[arg(
        long,
        value_name = "TOKEN",
        env = "TAU_BOT_TOKEN",
        hide_env_values = true
    )]
    pub bot_token: Option<String>,

    /// Chutes API token for Tau's LLM + voice backend
    #[arg(
        long,
        value_name = "TOKEN",
        env = "CHUTES_API_TOKEN",
        hide_env_values = true
    )]
    pub chutes_api_token: Option<String>,

    /// Chat model override for Tau (maps to TAU_CHAT_MODEL)
    #[arg(long, value_name = "MODEL", env = "TAU_CHAT_MODEL")]
    pub chat_model: Option<String>,
}

// ============================================================================
// Distributed Training Command Definitions (SDK arch § 10)
//
// `tplr train ...` -- sibling to `tplr deploy ...` for distributed
// (NCCL collective) UDs. The shape mirrors SDK arch § 10 1:1.
//
// Deliberately absent: `tplr train preflight` and
// `tplr nccl-baseline`. Per SDK arch § 7 / § 10, bench data is per-UD
// (`tplr train up --bench on-start` followed by
// `tplr train bench <name>`); cross-tenant aggregated bench queries
// would violate the platform's tenancy invariant. Phase 5b lock-down test:
// `cargo test test_train_subcommands_no_preflight_or_baseline`.
// ============================================================================

/// `tplr train ...` umbrella command.
#[derive(clap::Parser, Debug, Clone)]
pub struct TrainCommand {
    #[command(subcommand)]
    pub action: TrainAction,

    /// Output as JSON (some subcommands).
    #[arg(long, global = true)]
    pub json: bool,
}

/// World-size triple parser: `min:target:max`. Example: `4:8:16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldSizeTriple {
    pub min: u32,
    pub target: u32,
    pub max: u32,
}

impl std::str::FromStr for WorldSizeTriple {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() != 3 {
            return Err(format!(
                "expected `min:target:max` (3 colon-separated u32s), got {:?}",
                s
            ));
        }
        let min: u32 = parts[0]
            .parse()
            .map_err(|e| format!("invalid min: {}", e))?;
        let target: u32 = parts[1]
            .parse()
            .map_err(|e| format!("invalid target: {}", e))?;
        let max: u32 = parts[2]
            .parse()
            .map_err(|e| format!("invalid max: {}", e))?;
        if min == 0 {
            return Err("worldSize.min must be >= 1".to_string());
        }
        if target < min {
            return Err(format!(
                "worldSize.target ({}) must be >= min ({})",
                target, min
            ));
        }
        if max < target {
            return Err(format!(
                "worldSize.max ({}) must be >= target ({})",
                max, target
            ));
        }
        Ok(Self { min, target, max })
    }
}

/// Topology spread strategies. Mirror SDK arch § 4.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum TrainTopologySpread {
    Pack,
    ProviderAware,
    RegionAware,
    None,
}

/// Bench mode for `train up --bench`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum TrainBenchMode {
    Off,
    OnStart,
}

/// Rendezvous backend for `train up --rendezvous-backend`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum TrainRendezvousBackend {
    EtcdV2,
    C10d,
    Static,
}

// `Up` carries enough flags to push the variant past the
// large-enum-variant default budget. The CLI parses `TrainAction` exactly
// once per invocation, so the size delta is not a hot-path concern; the
// boxing alternative would require touching every match arm with no
// runtime benefit.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand, Debug, Clone)]
pub enum TrainAction {
    // BYO-launcher only; source shipping is an SDK feature (SDK arch § 5 / § 10).
    /// Launch a distributed training run.
    ///
    /// The CLI runs your own launcher: pass `--command`, which runs with
    /// `sh -c`. To ship a local Python function instead, use the Python
    /// SDK's `@tplr.distributed` decorator.
    Up {
        /// Deployment name.
        name: String,

        /// World size triple `min:target:max`. Example: `4:8:16`.
        #[arg(long, value_name = "MIN:TARGET:MAX")]
        world_size: WorldSizeTriple,

        /// Your launcher command, run with `sh -c`. Example: `--command 'torchrun --rdzv-backend=etcd-v2
        /// --rdzv-endpoint=$TPLR_RDZV_ENDPOINT ... /workspace/train.py'`.
        /// The image is expected to contain the script.
        #[arg(long, value_name = "BASH_ONELINER")]
        command: String,

        /// GPUs per rank pod (default 1; set higher for NVLink ranks).
        #[arg(long, default_value = "1")]
        gpu_count: u32,

        /// GPU model(s). Repeatable. Example: `--gpu-model H100`.
        #[arg(long = "gpu-model")]
        gpu_models: Vec<String>,

        /// Minimum GPU VRAM in GB.
        #[arg(long)]
        min_gpu_memory_gb: Option<u32>,

        /// Container image. Default: pytorch + cuda runtime.
        #[arg(long, default_value = "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime")]
        image: String,

        /// CPU per rank pod.
        #[arg(long, default_value = "8")]
        cpu: String,

        /// Memory per rank pod.
        #[arg(long, default_value = "32Gi")]
        memory: String,

        /// Provider include list (comma-separated).
        /// Example: `--provider hyperstack,verda`.
        #[arg(long, value_delimiter = ',')]
        provider: Vec<String>,

        /// Provider exclude list (comma-separated).
        #[arg(long = "exclude-provider", value_delimiter = ',')]
        exclude_provider: Vec<String>,

        /// Topology spread strategy.
        #[arg(long, value_enum, default_value_t = TrainTopologySpread::ProviderAware)]
        topology_spread: TrainTopologySpread,

        /// NCCL env var (`KEY=VALUE`). Repeatable.
        /// Your values override the platform defaults.
        #[arg(long = "nccl-env")]
        nccl_env: Vec<String>,

        // SDK arch § 7.
        /// NCCL bench probe. `on-start` runs a 2-rank NCCL probe alongside
        /// the workers; `off` skips it. The probe counts against your rank
        /// budget.
        #[arg(long, value_enum, default_value_t = TrainBenchMode::Off)]
        bench: TrainBenchMode,

        /// Rendezvous backend. Default `etcd-v2` (the only backend with
        /// full elasticity).
        #[arg(long, value_enum, default_value_t = TrainRendezvousBackend::EtcdV2)]
        rendezvous_backend: TrainRendezvousBackend,

        /// Auto-delete after N seconds (default 24 hours).
        /// Training runs cost money while they exist, so they are deleted
        /// unless you ask otherwise. Pass `--ttl-seconds 0` to keep the run
        /// until you delete it.
        #[arg(long, default_value = "86400")]
        ttl_seconds: u32,
    },

    /// List distributed training deployments.
    Ls,

    /// Show active distributed training jobs.
    Ps,

    /// Change the target number of ranks for a running training run.
    Scale {
        /// Deployment name.
        name: String,

        /// New target number of ranks, between the run's `min` and `max`.
        #[arg(long)]
        target: u32,
    },

    // Per-rank filtering waits on the `/deployments/{name}/logs` endpoint
    // (Phase 6 backend follow-up).
    /// Show logs for a training run.
    ///
    /// Logs from all ranks are merged; filtering by rank is not supported yet.
    Logs {
        /// Deployment name.
        name: String,

        /// Tail the last N lines.
        #[arg(long)]
        tail: Option<u32>,

        /// Follow log output.
        #[arg(long, short)]
        follow: bool,
    },

    /// Show scheduling and lifecycle events for a training run.
    Events {
        /// Deployment name.
        name: String,
    },

    // Reads `status.distributed.bench.result` (SDK arch § 7); there is no
    // shared cluster-wide bench cache by design.
    /// Show the NCCL bench probe result for a training run.
    ///
    /// Available when the run was started with `--bench on-start`.
    Bench {
        /// Deployment name.
        name: String,
    },

    // Owner references cascade to the StatefulSet, rendezvous, bench Job,
    // NetworkPolicies and ConfigMap.
    /// Delete a training run and everything it created.
    Down {
        /// Deployment name.
        name: String,
    },
}

#[cfg(test)]
mod train_command_tests {
    use super::*;
    use crate::cli::args::Args;
    use clap::error::ErrorKind;
    use clap::{CommandFactory, Parser};
    use std::str::FromStr;

    #[test]
    fn deployment_templates_keep_supported_commands() {
        let command = DeployAction::augment_subcommands(clap::Command::new("deploy"));
        let names: Vec<&str> = command
            .get_subcommands()
            .map(|item| item.get_name())
            .collect();
        for required in ["vllm", "sglang", "tau"] {
            assert!(names.contains(&required), "missing {required} template");
        }
    }

    #[test]
    fn exec_parses_optional_timeout_seconds() {
        let args = Args::try_parse_from([
            "basilica",
            "exec",
            "sleep 10",
            "--target",
            "rental-1",
            "--timeout",
            "7",
        ])
        .unwrap();

        match args.command {
            Commands::Exec {
                command,
                target,
                timeout,
            } => {
                assert_eq!(command, "sleep 10");
                assert_eq!(target.as_deref(), Some("rental-1"));
                assert_eq!(timeout, Some(7));
            }
            other => panic!("expected exec command, got {other:?}"),
        }
    }

    #[test]
    fn exec_has_no_timeout_by_default() {
        let args = Args::try_parse_from(["tplr", "exec", "sleep 10"]).unwrap();

        match args.command {
            Commands::Exec { timeout, .. } => assert_eq!(timeout, None),
            other => panic!("expected exec command, got {other:?}"),
        }
    }

    #[test]
    fn exec_timeout_help_includes_connection_setup() {
        let mut command = Args::command();
        let exec = command.find_subcommand_mut("exec").unwrap();
        let help = exec.render_long_help().to_string();

        assert!(help.contains("including connection setup"));
    }

    #[test]
    fn list_output_format_resolves_json_alias_and_conflicts() {
        assert_eq!(
            ResolvedOutput::resolve(false, None),
            Ok(ResolvedOutput::Auto)
        );
        assert_eq!(
            ResolvedOutput::resolve(false, Some(OutputFormat::Auto)),
            Ok(ResolvedOutput::Auto)
        );
        assert_eq!(
            ResolvedOutput::resolve(false, Some(OutputFormat::Json)),
            Ok(ResolvedOutput::Json)
        );
        assert_eq!(
            ResolvedOutput::resolve(true, Some(OutputFormat::Json)),
            Ok(ResolvedOutput::Json)
        );
        assert!(ResolvedOutput::resolve(true, Some(OutputFormat::Auto)).is_err());
        assert!(ResolvedOutput::resolve(true, Some(OutputFormat::Compact)).is_err());
        assert!(ResolvedOutput::resolve(true, Some(OutputFormat::Wide)).is_err());
    }

    #[test]
    fn list_commands_parse_all_output_formats() {
        for value in ["auto", "compact", "wide", "json"] {
            Args::try_parse_from(["tplr", "ls", "-o", value]).unwrap();
            Args::try_parse_from(["tplr", "ps", "--output", value]).unwrap();
            Args::try_parse_from(["tplr", "tokens", "list", "-o", value]).unwrap();
            Args::try_parse_from(["tplr", "fund", "list", "-o", value]).unwrap();
            Args::try_parse_from(["tplr", "volumes", "list", "-o", value]).unwrap();
            Args::try_parse_from(["tplr", "summon", "ls", "-o", value]).unwrap();
        }
    }

    #[test]
    fn output_flag_is_rejected_on_non_list_commands() {
        let error = Args::try_parse_from(["tplr", "status", "rental", "-o", "wide"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnknownArgument);
    }

    #[test]
    fn global_json_conflicts_with_disagreeing_summon_output() {
        let args = Args::try_parse_from(["tplr", "--json", "summon", "ls", "--output", "compact"])
            .unwrap();
        let Commands::Deploy(command) = args.command else {
            panic!("expected deploy command");
        };
        let Some(DeployAction::List { output }) = command.action else {
            panic!("expected deploy list action");
        };
        assert!(ResolvedOutput::resolve(args.json || command.json, output).is_err());
    }

    #[test]
    fn global_json_accepts_implicit_auto_but_conflicts_with_explicit_auto() {
        let args = Args::try_parse_from(["tplr", "--json", "ls"]).unwrap();
        let Commands::Ls { output, .. } = args.command else {
            panic!("expected ls command");
        };
        assert_eq!(
            ResolvedOutput::resolve(args.json, output),
            Ok(ResolvedOutput::Json)
        );

        let args = Args::try_parse_from(["tplr", "--json", "ls", "-o", "auto"]).unwrap();
        let Commands::Ls { output, .. } = args.command else {
            panic!("expected ls command");
        };
        assert!(ResolvedOutput::resolve(args.json, output).is_err());
    }

    // -----------------------------------------------------------------
    // WorldSizeTriple parser.
    // -----------------------------------------------------------------

    #[test]
    fn world_size_triple_parses_valid_input() {
        let ws: WorldSizeTriple = "4:8:16".parse().unwrap();
        assert_eq!(
            ws,
            WorldSizeTriple {
                min: 4,
                target: 8,
                max: 16
            }
        );

        let ws: WorldSizeTriple = "1:1:1".parse().unwrap();
        assert_eq!(
            ws,
            WorldSizeTriple {
                min: 1,
                target: 1,
                max: 1
            }
        );
    }

    #[test]
    fn world_size_triple_rejects_min_zero() {
        let err = WorldSizeTriple::from_str("0:1:2").unwrap_err();
        assert!(err.contains("min must be >= 1"));
    }

    #[test]
    fn world_size_triple_rejects_target_below_min() {
        let err = WorldSizeTriple::from_str("4:2:8").unwrap_err();
        assert!(err.contains("target"));
        assert!(err.contains("min"));
    }

    #[test]
    fn world_size_triple_rejects_max_below_target() {
        let err = WorldSizeTriple::from_str("2:8:4").unwrap_err();
        assert!(err.contains("max"));
        assert!(err.contains("target"));
    }

    #[test]
    fn world_size_triple_rejects_wrong_arity() {
        assert!(WorldSizeTriple::from_str("4:8").is_err());
        assert!(WorldSizeTriple::from_str("4:8:16:32").is_err());
        assert!(WorldSizeTriple::from_str("4-8-16").is_err());
    }

    #[test]
    fn world_size_triple_rejects_non_numeric() {
        assert!(WorldSizeTriple::from_str("a:b:c").is_err());
        assert!(WorldSizeTriple::from_str("4:eight:16").is_err());
    }

    #[test]
    fn up_offering_id_conflicts_with_compute() {
        let err = Args::try_parse_from([
            "basilica",
            "up",
            "--offering-id",
            "off_123",
            "--compute",
            "bourse",
            "--name",
            "test",
            "--detach",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn up_offering_id_conflicts_with_selection_filters() {
        let err = Args::try_parse_from([
            "basilica",
            "up",
            "a100",
            "--offering-id",
            "off_123",
            "--gpu-count",
            "1",
            "--spot",
            "--name",
            "test",
            "--detach",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn up_offering_id_conflicts_with_bourse_options() {
        let err = Args::try_parse_from([
            "basilica",
            "up",
            "--offering-id",
            "off_123",
            "--image",
            "ubuntu:22.04",
            "--ports",
            "8080:80",
            "--name",
            "test",
            "--detach",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn up_offering_id_allows_name_and_detach() {
        Args::try_parse_from([
            "basilica",
            "up",
            "--offering-id",
            "off_123",
            "--name",
            "test",
            "--detach",
        ])
        .unwrap();
    }

    // -----------------------------------------------------------------
    // Subcommand presence -- LOAD-BEARING for SDK arch § 7 / § 10.
    //
    // `tplr train preflight` and `tplr nccl-baseline` must not
    // be reachable through clap. A future agent restoring either as a
    // Rust-side CLI command will fail this assertion. This is the CLI
    // counterpart to the Python `test_basilica_client_has_no_preflight`
    // assertion in test_distributed.py.
    // -----------------------------------------------------------------

    #[test]
    fn train_subcommands_no_preflight_or_baseline() {
        // `TrainAction` is a Subcommand-derive (not Parser), so the
        // CommandFactory trait isn't auto-implemented. We mount it under
        // a dummy parent and inspect the resulting clap::Command tree.
        let parent = clap::Command::new("train");
        let cmd = TrainAction::augment_subcommands(parent);
        let names: Vec<&str> = cmd.get_subcommands().map(|sc| sc.get_name()).collect();

        // Sanity: the subcommands we DO want are present.
        for required in ["up", "ls", "ps", "scale", "logs", "events", "down", "bench"] {
            assert!(
                names.contains(&required),
                "expected `train {}` subcommand, got {:?}",
                required,
                names,
            );
        }

        // CRITICAL: the SDK arch § 7 / § 10 prohibitions.
        assert!(
            !names.contains(&"preflight"),
            "`tplr train preflight` was removed in SDK arch § 10. Restoring \
             it implies a cross-tenant aggregated bench cache, which violates \
             the platform's tenancy invariant. Per-UD bench is via \
             `tplr train up --bench on-start` + `tplr train bench <name>`."
        );
        assert!(
            !names.contains(&"nccl-baseline"),
            "`tplr train nccl-baseline` was removed for the same SDK arch § 7 \
             reason as preflight."
        );
    }

    #[test]
    fn train_top_level_command_no_nccl_baseline() {
        // The top-level Commands enum must not have a `NcclBaseline` variant
        // either (it would surface as `tplr nccl-baseline ...`).
        let parent = clap::Command::new("tplr");
        let cmd = Commands::augment_subcommands(parent);
        let names: Vec<&str> = cmd.get_subcommands().map(|sc| sc.get_name()).collect();
        assert!(
            !names.contains(&"nccl-baseline"),
            "top-level `tplr nccl-baseline` was removed in SDK arch § 10"
        );
        // Sanity: the `train` subcommand IS at the top level.
        assert!(names.contains(&"train"));
    }
}

#[cfg(test)]
mod fund_command_tests {
    use super::*;
    use crate::cli::args::Args;
    use clap::{CommandFactory, Parser};

    #[test]
    fn fund_help_offers_card_only() {
        let mut root = Args::command();
        let top_help = root.render_long_help().to_string().to_lowercase();
        let fund = root.find_subcommand_mut("fund").expect("fund subcommand");
        let fund_help = fund.render_long_help().to_string().to_lowercase();
        let list_help = fund
            .find_subcommand_mut("list")
            .expect("fund list subcommand")
            .render_long_help()
            .to_string()
            .to_lowercase();

        for help in [&top_help, &fund_help, &list_help] {
            assert!(!help.contains("tao"), "help mentions tao:\n{help}");
            assert!(
                !help.contains("bittensor"),
                "help mentions bittensor:\n{help}"
            );
        }
        assert!(fund_help.contains("--usd"));
        assert!(fund_help.contains("card"));
    }

    #[test]
    fn fund_no_longer_accepts_tao() {
        assert!(Args::try_parse_from(["tplr", "fund", "--tao"]).is_err());
    }

    #[test]
    fn fund_usd_parses() {
        let args = Args::try_parse_from(["tplr", "fund", "--usd", "25"]).unwrap();
        match args.command {
            Commands::Fund { usd, .. } => {
                assert_eq!(usd, Some(25));
            }
            other => panic!("expected fund command, got {other:?}"),
        }
    }
}
