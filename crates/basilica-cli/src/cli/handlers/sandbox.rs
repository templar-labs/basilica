//! `tplr sandbox ...` (beta).
//!
//! UI only: the REST calls and the data-plane protocol live in
//! `basilica_sdk::sandbox`. Tokens are minted on demand from the user's
//! normal login and never appear on argv; the data plane is reached only at
//! `<sandbox id>.<configured sandbox domain>` with TLS verification.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use basilica_sdk::sandbox::{
    phase_str, CreateSandboxRequest, CreateTokenRequest, ExecEvent, ExecHandle, ExecOp, Exited,
    SandboxError, SandboxNetwork, SandboxPhase, SandboxProfile, SandboxResponse, SandboxSession,
    SessionOptions, Signal, TokenScope, DEFAULT_FILE_CHUNK_BYTES, MAX_EXEC_TIMEOUT_SECONDS,
    SUBPROTOCOL, SUBPROTOCOLS,
};
use basilica_sdk::{ApiError, SandboxErrorCode, TemplarClient};
use color_eyre::eyre::eyre;
use console::style;
use tabled::settings::Style;
use tabled::{Table, Tabled};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

use crate::cli::commands::{
    SandboxAction, SandboxCommand, SandboxCreateArgs, SandboxExecArgs, SandboxNetworkArg,
    SandboxProfileArg, SandboxScopeArg,
};
use crate::client::create_client;
use crate::config::CliConfig;
use crate::error::{CliError, Result};

/// Runtime gate for the beta command (legacy name `BASILICA_EXPERIMENTAL_SANDBOX`).
pub const SANDBOX_FLAG_ENV: &str = "TPLR_EXPERIMENTAL_SANDBOX";
/// Overrides `sandbox.domain` in the CLI config (legacy name `BASILICA_SANDBOX_DOMAIN`).
pub const SANDBOX_DOMAIN_ENV: &str = "TPLR_SANDBOX_DOMAIN";

/// How long exec/shell/cp wait for a pending sandbox to start.
const START_WAIT: Duration = Duration::from_secs(180);
/// The server's exec timeout when none is given.
const DEFAULT_EXEC_TIMEOUT_SECS: u32 = 600;
/// A second Ctrl+C within this long of the first kills the remote command.
const KILL_ESCALATION_WINDOW: Duration = Duration::from_secs(2);
/// Bytes per local stdin read forwarded to the sandbox.
const STDIN_READ_BYTES: usize = 64 * 1024;

pub(crate) fn flag_set(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Whether the sandbox beta is enabled (`TPLR_EXPERIMENTAL_SANDBOX=1`).
pub fn sandbox_enabled() -> bool {
    flag_set(basilica_sdk::env::var(SANDBOX_FLAG_ENV).as_deref())
}

fn internal(message: impl std::fmt::Display) -> CliError {
    CliError::Internal(eyre!("{message}"))
}

/// Turn control-plane errors into actionable CLI errors.
fn api_error(error: ApiError) -> CliError {
    match error {
        ApiError::Authorization { .. } => CliError::MissingPrerequisite {
            field: "sandbox scopes".into(),
            hint: format!(
                "Your login lacks the sandbox scopes. Run `tplr logout` and then \
                 `tplr login` with {SANDBOX_FLAG_ENV}=1 set, or use an API token \
                 that has sandboxes:read and sandboxes:write."
            ),
        },
        ApiError::InsufficientBalance { message } => CliError::MissingPrerequisite {
            field: "balance".into(),
            hint: format!("{message}. Add credits with `tplr fund --usd <amount>`."),
        },
        ApiError::Sandbox {
            code: SandboxErrorCode::SandboxesDisabled,
            ..
        } => CliError::MissingPrerequisite {
            field: "sandboxes".into(),
            hint: "Sandboxes are not enabled for this account or API deployment.".into(),
        },
        other => CliError::Api(other),
    }
}

/// How to run work longer than one connection allows.
fn detached_hint(id: &str) -> String {
    format!(
        "run it detached and poll for the result: tplr sandbox exec {id} --shell \
         'nohup CMD > /tmp/out.log 2>&1 &', then tplr sandbox exec {id} -- cat /tmp/out.log"
    )
}

/// Refuse an exec timeout no sandbox connection can carry, before connecting.
fn check_exec_timeout(id: &str, timeout: Option<u32>) -> Result<()> {
    match timeout {
        Some(secs) if secs > MAX_EXEC_TIMEOUT_SECONDS => Err(CliError::MissingInput {
            field: "timeout".into(),
            hint: format!(
                "--timeout {secs} is longer than the {MAX_EXEC_TIMEOUT_SECONDS} s one sandbox \
                 connection lasts (token lifetime plus grace). Use --timeout \
                 {MAX_EXEC_TIMEOUT_SECONDS} or less, or {}.",
                detached_hint(id)
            ),
        }),
        _ => Ok(()),
    }
}

fn session_error(error: SandboxError) -> CliError {
    match error {
        SandboxError::Api(e) => api_error(e),
        SandboxError::Unauthorized { status } => internal(format!(
            "the sandbox rejected the token (HTTP {status}); tokens may have been revoked \
             or the sandbox may be gone"
        )),
        other => internal(other),
    }
}

/// The configured data-plane domain, required before any token is sent.
fn sandbox_domain(config: &CliConfig) -> Result<String> {
    basilica_sdk::env::var(SANDBOX_DOMAIN_ENV)
        .filter(|v| !v.trim().is_empty())
        .or_else(|| config.sandbox.domain.clone())
        .ok_or_else(|| CliError::MissingPrerequisite {
            field: "sandbox domain".into(),
            hint: format!(
                "Set the sandbox data-plane domain for this deployment: {SANDBOX_DOMAIN_ENV}=<domain> \
                 or `domain = \"<domain>\"` under [sandbox] in the CLI config."
            ),
        })
}

fn check_id(id: &str) -> Result<()> {
    if basilica_sdk::sandbox::is_valid_sandbox_id(id) {
        Ok(())
    } else {
        Err(internal(format!(
            "invalid sandbox id {id:?}: expected sb- followed by 16 lowercase hex digits"
        )))
    }
}

/// Parse `KEY=VALUE`.
pub(crate) fn parse_env_pair(pair: &str) -> Result<(String, String)> {
    let (key, value) = pair
        .split_once('=')
        .ok_or_else(|| internal(format!("expected KEY=VALUE, got {pair:?}")))?;
    let key = key.trim();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(internal(format!(
            "invalid environment variable name {key:?}"
        )));
    }
    Ok((key.to_string(), value.to_string()))
}

/// Parse an env file: `KEY=VALUE` lines, blank lines and `#` comments
/// ignored, an optional `export ` prefix accepted.
pub(crate) fn parse_env_file(content: &str) -> Result<BTreeMap<String, String>> {
    let mut env = BTreeMap::new();
    for (n, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let (k, v) =
            parse_env_pair(line).map_err(|e| internal(format!("env file line {}: {e}", n + 1)))?;
        env.insert(k, v);
    }
    Ok(env)
}

/// One side of `sandbox cp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CpPath {
    Local(PathBuf),
    Remote { id: String, path: String },
}

/// `sb-<16 hex>:/path` is remote; anything else is local.
pub(crate) fn parse_cp_path(spec: &str) -> CpPath {
    if let Some((id, path)) = spec.split_once(':') {
        if basilica_sdk::sandbox::is_valid_sandbox_id(id) && !path.is_empty() {
            return CpPath::Remote {
                id: id.to_string(),
                path: path.to_string(),
            };
        }
    }
    CpPath::Local(PathBuf::from(spec))
}

/// Shell-style exit status for an exec result.
pub(crate) fn exit_status(exited: &Exited) -> i32 {
    if exited.timed_out {
        return 124;
    }
    if let Some(code) = exited.code {
        return code;
    }
    let signal = match exited.signal.as_deref() {
        Some("HUP") => 1,
        Some("INT") => 2,
        Some("KILL") => 9,
        Some("TERM") => 15,
        _ => return 1,
    };
    128 + signal
}

pub async fn handle_sandbox(cmd: SandboxCommand, json: bool, config: &CliConfig) -> Result<()> {
    if !sandbox_enabled() {
        return Err(CliError::MissingPrerequisite {
            field: "sandbox beta".into(),
            hint: format!(
                "Sandboxes are in beta. Set {SANDBOX_FLAG_ENV}=1 to use `tplr sandbox`, \
                 then run `tplr logout` and `tplr login` so your login includes the \
                 sandbox scopes."
            ),
        });
    }
    let client = Arc::new(create_client(config).await?);
    match cmd.action {
        SandboxAction::Create(args) => create(&client, *args, json).await,
        SandboxAction::List { job_id } => list(&client, job_id.as_deref(), json).await,
        SandboxAction::Status { id } => status(&client, &id, json).await,
        SandboxAction::Delete { ids, job_id, yes } => {
            delete(&client, ids, job_id.as_deref(), yes, json).await
        }
        SandboxAction::Exec(args) => exec(client, *args, json, config).await,
        SandboxAction::Shell { id, shell, cwd } => {
            interactive_shell(client, &id, shell, cwd, config).await
        }
        SandboxAction::Cp {
            source,
            destination,
        } => copy(client, &source, &destination, json, config).await,
        SandboxAction::Token {
            id,
            scope,
            ttl,
            revoke,
        } => token(&client, &id, scope, ttl, revoke, json).await,
    }
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value).map_err(internal)?);
    Ok(())
}

fn print_sandbox(sandbox: &SandboxResponse) {
    let row = |k: &str, v: String| println!("{:<14}{v}", format!("{k}:"));
    row("ID", sandbox.id.clone());
    row("Phase", phase_str(sandbox.phase).to_string());
    row("Profile", sandbox.profile.to_string());
    row("Image", sandbox.image.clone());
    row(
        "Resources",
        format!(
            "cpu {} / memory {} / disk {}",
            sandbox.cpu, sandbox.memory, sandbox.ephemeral_storage
        ),
    );
    row("Network", sandbox.network.to_string());
    row("Host", sandbox.host.clone());
    row("Created", sandbox.created_at.to_rfc3339());
    if let Some(started) = sandbox.started_at {
        row("Started", started.to_rfc3339());
    }
    row("Expires", sandbox.expires_at.to_rfc3339());
    match sandbox.idle_timeout_seconds {
        Some(idle) => row("Idle timeout", format!("{idle}s")),
        None => row("Idle timeout", "disabled".into()),
    }
    if let Some(job) = &sandbox.job_id {
        row("Job", job.clone());
    }
    if let Some(reason) = &sandbox.reason {
        row("Reason", reason.clone());
    }
    if let Some(message) = &sandbox.message {
        row("Message", message.clone());
    }
}

fn build_create_request(args: &SandboxCreateArgs) -> Result<CreateSandboxRequest> {
    let mut env = match &args.env_file {
        Some(path) => {
            let content = std::fs::read_to_string(path)
                .map_err(|e| internal(format!("cannot read {}: {e}", path.display())))?;
            parse_env_file(&content)?
        }
        None => BTreeMap::new(),
    };
    for pair in &args.env {
        let (k, v) = parse_env_pair(pair)?;
        env.insert(k, v);
    }
    if let Some(blocked) = env
        .keys()
        .find(|k| basilica_sdk::sandbox::env_name_blocked(k.as_str()))
    {
        return Err(internal(format!(
            "environment variable {blocked} is reserved by the platform and cannot be set"
        )));
    }
    Ok(CreateSandboxRequest {
        profile: args.profile.map(|p| match p {
            SandboxProfileArg::Agent => SandboxProfile::Agent,
            SandboxProfileArg::Rl => SandboxProfile::Rl,
        }),
        image: args.image.clone(),
        cpu: args.cpu.clone(),
        memory: args.memory.clone(),
        ephemeral_storage: args.disk.clone(),
        ttl_seconds: args.ttl,
        idle_timeout_seconds: if args.no_idle_timeout {
            Some(None)
        } else {
            args.idle_timeout.map(Some)
        },
        network: args.network.map(|n| match n {
            SandboxNetworkArg::None => SandboxNetwork::None,
            SandboxNetworkArg::Mirror => SandboxNetwork::Mirror,
            SandboxNetworkArg::Internet => SandboxNetwork::Internet,
        }),
        env: (!env.is_empty()).then_some(env),
        job_id: args.job_id.clone(),
    })
}

/// A created sandbox that did not start keeps existing (and billing): the
/// error carries its id so the caller can delete it.
fn not_ready(id: &str, error: ApiError) -> CliError {
    CliError::SandboxNotReady {
        id: id.to_string(),
        message: api_error(error).to_string(),
    }
}

async fn create(client: &TemplarClient, args: SandboxCreateArgs, json: bool) -> Result<()> {
    let request = build_create_request(&args)?;
    let created = client
        .create_sandbox(&request, args.idempotency_key.as_deref())
        .await
        .map_err(api_error)?;
    // The create response carries a convenience token; the CLI never prints
    // it and mints a fresh one when it needs the data plane.
    let mut sandbox = created.sandbox;
    drop(created.token);
    if args.wait && sandbox.phase != SandboxPhase::Running {
        if !json {
            eprintln!("Waiting for {} to start...", sandbox.id);
        }
        sandbox = client
            .wait_for_sandbox_running(
                &sandbox.id,
                Duration::from_secs(args.wait_timeout),
                Duration::from_secs(1),
            )
            .await
            .map_err(|e| not_ready(&sandbox.id, e))?;
    }
    if json {
        return print_json(&sandbox);
    }
    println!(
        "{} sandbox {} ({})",
        style("Created").green().bold(),
        style(&sandbox.id).bold(),
        phase_str(sandbox.phase)
    );
    println!(
        "It is billed until deleted or until it expires at {}.",
        sandbox.expires_at.to_rfc3339()
    );
    println!();
    println!("  tplr sandbox exec {} -- <command>", sandbox.id);
    println!("  tplr sandbox shell {}", sandbox.id);
    println!("  tplr sandbox delete {}", sandbox.id);
    Ok(())
}

#[derive(Tabled)]
struct SandboxRow {
    #[tabled(rename = "ID")]
    id: String,
    #[tabled(rename = "PHASE")]
    phase: String,
    #[tabled(rename = "PROFILE")]
    profile: String,
    #[tabled(rename = "CPU")]
    cpu: String,
    #[tabled(rename = "MEMORY")]
    memory: String,
    #[tabled(rename = "EXPIRES")]
    expires: String,
    #[tabled(rename = "JOB")]
    job: String,
}

async fn list(client: &TemplarClient, job_id: Option<&str>, json: bool) -> Result<()> {
    let sandboxes = client.list_all_sandboxes(job_id).await.map_err(api_error)?;
    if json {
        return print_json(&sandboxes);
    }
    if sandboxes.is_empty() {
        println!("No sandboxes.");
        return Ok(());
    }
    let rows = sandboxes.iter().map(|s| SandboxRow {
        id: s.id.clone(),
        phase: phase_str(s.phase).to_string(),
        profile: s.profile.to_string(),
        cpu: s.cpu.clone(),
        memory: s.memory.clone(),
        expires: s.expires_at.format("%Y-%m-%d %H:%M:%SZ").to_string(),
        job: s.job_id.clone().unwrap_or_default(),
    });
    let mut table = Table::new(rows);
    table.with(Style::modern());
    println!("{table}");
    Ok(())
}

async fn status(client: &TemplarClient, id: &str, json: bool) -> Result<()> {
    check_id(id)?;
    let sandbox = client.get_sandbox(id).await.map_err(api_error)?;
    if json {
        return print_json(&sandbox);
    }
    print_sandbox(&sandbox);
    Ok(())
}

async fn delete(
    client: &TemplarClient,
    ids: Vec<String>,
    job_id: Option<&str>,
    yes: bool,
    json: bool,
) -> Result<()> {
    for id in &ids {
        check_id(id)?;
    }
    if !yes {
        let target = match job_id {
            Some(job) => format!("every sandbox of job {job}"),
            None => ids.join(", "),
        };
        let confirmed = crate::interactive::gate::ask_confirm(
            "confirm_delete",
            &format!("Delete {target}?"),
            false,
            "Pass --yes to delete without a prompt.",
        )?;
        if !confirmed {
            println!("Cancelled.");
            return Ok(());
        }
    }
    if let Some(job) = job_id {
        let deleted = client
            .delete_sandboxes_by_job(job)
            .await
            .map_err(api_error)?;
        if json {
            return print_json(&deleted);
        }
        println!("Deleting {} sandbox(es) of job {job}.", deleted.deleted);
        return Ok(());
    }
    for id in &ids {
        client.delete_sandbox(id).await.map_err(api_error)?;
    }
    if json {
        return print_json(&serde_json::json!({ "deleted": ids }));
    }
    for id in &ids {
        println!("Deleting {id}.");
    }
    Ok(())
}

/// Wait for the sandbox to run, then open a session.
async fn connect(
    client: Arc<TemplarClient>,
    id: &str,
    config: &CliConfig,
) -> Result<(SandboxSession, SandboxResponse)> {
    check_id(id)?;
    let options = SessionOptions::new(&sandbox_domain(config)?).map_err(session_error)?;
    let mut sandbox = client.get_sandbox(id).await.map_err(api_error)?;
    if matches!(
        sandbox.phase,
        SandboxPhase::Pending | SandboxPhase::Starting | SandboxPhase::Unknown
    ) {
        eprintln!("Waiting for {id} to start...");
        sandbox = client
            .wait_for_sandbox_running(id, START_WAIT, Duration::from_secs(1))
            .await
            .map_err(api_error)?;
    } else if sandbox.phase != SandboxPhase::Running {
        return Err(internal(format!(
            "sandbox {id} is {} and cannot run commands",
            phase_str(sandbox.phase)
        )));
    }
    let session = SandboxSession::connect(client, id, options)
        .await
        .map_err(session_error)?;
    Ok((session, sandbox))
}

/// Seconds until the sandbox expires, the longest a command can usefully run.
fn remaining_ttl(sandbox: &SandboxResponse) -> Option<u32> {
    let secs = (sandbox.expires_at - chrono::Utc::now()).num_seconds();
    u32::try_from(secs).ok().filter(|s| *s > 0)
}

/// An interactive shell lives until the sandbox expires, but no longer than
/// one connection can carry it.
fn shell_timeout(remaining_ttl: Option<u32>) -> u32 {
    remaining_ttl
        .unwrap_or(MAX_EXEC_TIMEOUT_SECONDS)
        .min(MAX_EXEC_TIMEOUT_SECONDS)
}

#[derive(serde::Serialize)]
struct ExecJson {
    stdout: String,
    stderr: String,
    exit_code: Option<i32>,
    signal: Option<String>,
    timed_out: bool,
    truncated: bool,
    duration_ms: u64,
}

async fn exec(
    client: Arc<TemplarClient>,
    args: SandboxExecArgs,
    json: bool,
    config: &CliConfig,
) -> Result<()> {
    let mut env = BTreeMap::new();
    for pair in &args.env {
        let (k, v) = parse_env_pair(pair)?;
        env.insert(k, v);
    }
    check_exec_timeout(&args.id, args.timeout)?;
    let (session, _) = connect(client, &args.id, config).await?;
    let op = ExecOp {
        cmd: args.shell.is_none().then(|| args.command.clone()),
        shell: args.shell.clone(),
        cwd: args.cwd.clone(),
        env: (!env.is_empty()).then_some(env),
        stdin: Some(args.forward_stdin),
        timeout_s: args.timeout,
        max_output_bytes: None,
        merge_output: None,
    };
    let requested = args.timeout.unwrap_or(DEFAULT_EXEC_TIMEOUT_SECS);
    let outcome = async {
        let handle = session.exec(op).await.map_err(session_error)?;
        if handle.timeout_s() < requested && !json {
            eprintln!(
                "{}",
                style(format!(
                    "note: timeout shortened to {} s, the time left on this sandbox connection",
                    handle.timeout_s()
                ))
                .yellow()
            );
        }
        stream_exec(handle, args.forward_stdin, json).await
    }
    .await;
    session.close().await;
    let exited = outcome?;
    if exited.truncated && !json {
        eprintln!(
            "{}",
            style("warning: output exceeded the limit; the middle was dropped").yellow()
        );
    }
    finish(&exited)
}

fn finish(exited: &Exited) -> Result<()> {
    let code = exit_status(exited);
    if code == 0 {
        return Ok(());
    }
    let message = if exited.timed_out {
        Some("command timed out".to_string())
    } else {
        exited
            .signal
            .as_ref()
            .map(|s| format!("command killed by SIG{s}"))
    };
    Err(CliError::CommandExit { code, message })
}

/// Which signal a Ctrl+C sends: INT, or KILL when it comes within
/// [`KILL_ESCALATION_WINDOW`] of the previous one.
#[derive(Debug, Default)]
pub(crate) struct InterruptEscalation {
    last_interrupt: Option<Instant>,
}

impl InterruptEscalation {
    pub(crate) fn on_interrupt(&mut self, now: Instant) -> Signal {
        match self.last_interrupt {
            Some(last) if now.saturating_duration_since(last) <= KILL_ESCALATION_WINDOW => {
                self.last_interrupt = None;
                Signal::Kill
            }
            _ => {
                self.last_interrupt = Some(now);
                Signal::Int
            }
        }
    }
}

/// Read `reader` on a dedicated OS thread and hand its chunks to the
/// returned channel, which closes at end of input or on a read error.
///
/// The thread is detached on purpose: `tokio::io::stdin` reads on the
/// runtime's blocking pool, and the runtime waits for that read when it
/// shuts down, so the CLI would hang after the remote command finished until
/// the user pressed Enter. A detached thread ends with the process.
pub(crate) fn spawn_stdin_reader<R>(mut reader: R) -> Result<mpsc::Receiver<Vec<u8>>>
where
    R: Read + Send + 'static,
{
    let (tx, rx) = mpsc::channel(4);
    std::thread::Builder::new()
        .name("sandbox-stdin".into())
        .spawn(move || {
            let mut buf = vec![0u8; STDIN_READ_BYTES];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => return,
                    Ok(n) => {
                        if tx.blocking_send(buf[..n].to_vec()).is_err() {
                            return;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => return,
                }
            }
        })
        .map_err(|e| internal(format!("cannot read local stdin: {e}")))?;
    Ok(rx)
}

/// Stream a started exec's output to the local stdout/stderr (or collect it
/// for `--json`). Ctrl+C sends INT to the remote process; a second Ctrl+C
/// within two seconds sends KILL.
async fn stream_exec(mut handle: ExecHandle, forward_stdin: bool, json: bool) -> Result<Exited> {
    let controller = handle.controller();
    let feeder = if forward_stdin {
        let mut chunks = spawn_stdin_reader(std::io::stdin())?;
        let controller = controller.clone();
        Some(tokio::spawn(async move {
            while let Some(chunk) = chunks.recv().await {
                if controller.write_stdin(&chunk).await.is_err() {
                    return;
                }
            }
            let _ = controller.close_stdin().await;
        }))
    } else {
        None
    };

    let mut stdout = tokio::io::stdout();
    let mut stderr = tokio::io::stderr();
    let (mut out_buf, mut err_buf) = (Vec::new(), Vec::new());
    let mut interrupts = InterruptEscalation::default();
    let result = loop {
        tokio::select! {
            event = handle.next_event() => match event.map_err(session_error)? {
                Some(ExecEvent::Started { .. }) => {}
                Some(ExecEvent::Stdout(data)) | Some(ExecEvent::Output(data)) => {
                    if json {
                        out_buf.extend(data);
                    } else {
                        stdout.write_all(&data).await.map_err(internal)?;
                        stdout.flush().await.map_err(internal)?;
                    }
                }
                Some(ExecEvent::Stderr(data)) => {
                    if json {
                        err_buf.extend(data);
                    } else {
                        stderr.write_all(&data).await.map_err(internal)?;
                        stderr.flush().await.map_err(internal)?;
                    }
                }
                Some(ExecEvent::Exited(exited)) => break exited,
                None => {
                    return Err(internal("the sandbox ended the command without an exit status"))
                }
            },
            _ = tokio::signal::ctrl_c() => {
                let signal = interrupts.on_interrupt(Instant::now());
                if let Err(e) = controller.signal(signal).await {
                    eprintln!("could not signal the remote command: {e}");
                }
            }
        }
    };
    if let Some(feeder) = feeder {
        feeder.abort();
    }
    if json {
        let report = ExecJson {
            stdout: String::from_utf8_lossy(&out_buf).into_owned(),
            stderr: String::from_utf8_lossy(&err_buf).into_owned(),
            exit_code: result.code,
            signal: result.signal.clone(),
            timed_out: result.timed_out,
            truncated: result.truncated,
            duration_ms: result.duration_ms,
        };
        print_json(&report)?;
    }
    Ok(result)
}

async fn interactive_shell(
    client: Arc<TemplarClient>,
    id: &str,
    shell: String,
    cwd: Option<String>,
    config: &CliConfig,
) -> Result<()> {
    let (session, sandbox) = connect(client, id, config).await?;
    let op = ExecOp {
        cmd: Some(vec![shell, "-i".to_string()]),
        cwd,
        stdin: Some(true),
        timeout_s: Some(shell_timeout(remaining_ttl(&sandbox))),
        ..Default::default()
    };
    let outcome = async {
        let handle = session.exec(op).await.map_err(session_error)?;
        eprintln!(
            "{}",
            style(format!(
                "Connected to {id}. This is a line-based shell without a TTY: full-screen \
                 programs will not work. Ctrl+C interrupts the running command (twice within \
                 2 s kills it); Ctrl+D or `exit` leaves."
            ))
            .dim()
        );
        eprintln!(
            "{}",
            style(format!(
                "The shell ends after {} s: one sandbox connection lasts at most {} s. For \
                 longer work, {}.",
                handle.timeout_s(),
                MAX_EXEC_TIMEOUT_SECONDS,
                detached_hint(id)
            ))
            .dim()
        );
        stream_exec(handle, true, false).await
    }
    .await;
    session.close().await;
    finish(&outcome?)
}

async fn copy(
    client: Arc<TemplarClient>,
    source: &str,
    destination: &str,
    json: bool,
    config: &CliConfig,
) -> Result<()> {
    let (bytes, id) = match (parse_cp_path(source), parse_cp_path(destination)) {
        (CpPath::Local(local), CpPath::Remote { id, path }) => {
            let (session, _) = connect(client, &id, config).await?;
            let result = upload(&session, &local, &path).await;
            session.close().await;
            (result?, id)
        }
        (CpPath::Remote { id, path }, CpPath::Local(local)) => {
            let (session, _) = connect(client, &id, config).await?;
            let result = download(&session, &path, &local).await;
            session.close().await;
            (result?, id)
        }
        (CpPath::Remote { .. }, CpPath::Remote { .. }) => {
            return Err(internal("copy between two sandboxes is not supported"))
        }
        (CpPath::Local(_), CpPath::Local(_)) => {
            return Err(internal(
                "one side must be a sandbox path such as sb-0123456789abcdef:/workspace/file",
            ))
        }
    };
    if json {
        return print_json(&serde_json::json!({ "sandbox": id, "bytes": bytes }));
    }
    println!("Copied {bytes} bytes.");
    Ok(())
}

fn file_name(path: &Path) -> Result<String> {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| internal(format!("{} has no file name", path.display())))
}

async fn upload(session: &SandboxSession, local: &Path, remote: &str) -> Result<u64> {
    let metadata = tokio::fs::metadata(local)
        .await
        .map_err(|e| internal(format!("cannot read {}: {e}", local.display())))?;
    if !metadata.is_file() {
        return Err(internal(format!(
            "{} is not a regular file; sandbox cp copies single files",
            local.display()
        )));
    }
    let remote = if remote.ends_with('/') {
        format!("{remote}{}", file_name(local)?)
    } else {
        remote.to_string()
    };
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        Some(metadata.permissions().mode() & 0o777)
    };
    #[cfg(not(unix))]
    let mode = None;

    let mut file = tokio::fs::File::open(local).await.map_err(internal)?;
    let mut buf = vec![0u8; DEFAULT_FILE_CHUNK_BYTES as usize];
    let mut total = 0u64;
    let mut first = true;
    loop {
        let mut filled = 0;
        while filled < buf.len() {
            let n = file.read(&mut buf[filled..]).await.map_err(internal)?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if first {
            session
                .write_file(&remote, &buf[..filled], mode)
                .await
                .map_err(session_error)?;
            first = false;
        } else if filled > 0 {
            session
                .append_file(&remote, &buf[..filled])
                .await
                .map_err(session_error)?;
        }
        total += filled as u64;
        if filled < buf.len() {
            return Ok(total);
        }
    }
}

async fn download(session: &SandboxSession, remote: &str, local: &Path) -> Result<u64> {
    let local = if local.is_dir() {
        local.join(file_name(Path::new(remote))?)
    } else {
        local.to_path_buf()
    };
    download_to(&local, DEFAULT_FILE_CHUNK_BYTES, |offset| {
        session.read_file_range(remote, offset, DEFAULT_FILE_CHUNK_BYTES)
    })
    .await
}

/// A file being downloaded next to its destination. Removed on drop unless
/// [`PartialFile::commit`] renamed it over the destination.
struct PartialFile {
    path: PathBuf,
    committed: bool,
}

impl PartialFile {
    /// Create `.<name>.<unique>.partial` in `destination`'s directory, so the
    /// final rename stays on one file system.
    async fn create(destination: &Path) -> Result<(Self, tokio::fs::File)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = file_name(destination)?;
        let dir = match destination.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        loop {
            let unique = format!(
                "{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let path = dir.join(format!(".{name}.{unique}.partial"));
            match tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .await
            {
                Ok(file) => {
                    return Ok((
                        Self {
                            path,
                            committed: false,
                        },
                        file,
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(internal(format!(
                        "cannot create a file in {}: {e}",
                        dir.display()
                    )))
                }
            }
        }
    }

    /// Replace `destination` with the finished file, keeping the permissions
    /// of a file it replaces.
    async fn commit(mut self, destination: &Path) -> Result<()> {
        if let Ok(existing) = tokio::fs::metadata(destination).await {
            if existing.is_file() {
                tokio::fs::set_permissions(&self.path, existing.permissions())
                    .await
                    .map_err(internal)?;
            }
        }
        tokio::fs::rename(&self.path, destination)
            .await
            .map_err(|e| internal(format!("cannot write {}: {e}", destination.display())))?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for PartialFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Download into `local` with `read_chunk(offset)`, which returns at most
/// `chunk_bytes` bytes. The data goes to a temporary file that replaces
/// `local` only once the last chunk arrived, so a failed copy leaves an
/// existing `local` untouched.
async fn download_to<F, Fut>(local: &Path, chunk_bytes: u64, mut read_chunk: F) -> Result<u64>
where
    F: FnMut(u64) -> Fut,
    Fut: Future<Output = std::result::Result<Vec<u8>, SandboxError>>,
{
    let (partial, mut file) = PartialFile::create(local).await?;
    let mut offset = 0u64;
    loop {
        let chunk = read_chunk(offset).await.map_err(session_error)?;
        file.write_all(&chunk).await.map_err(internal)?;
        offset += chunk.len() as u64;
        if (chunk.len() as u64) < chunk_bytes {
            break;
        }
    }
    file.flush().await.map_err(internal)?;
    file.sync_all().await.map_err(internal)?;
    drop(file);
    partial.commit(local).await?;
    Ok(offset)
}

async fn token(
    client: &TemplarClient,
    id: &str,
    scopes: Vec<SandboxScopeArg>,
    ttl: Option<u32>,
    revoke: bool,
    json: bool,
) -> Result<()> {
    check_id(id)?;
    if revoke {
        client.revoke_sandbox_tokens(id).await.map_err(api_error)?;
        if json {
            return print_json(&serde_json::json!({ "revoked": id }));
        }
        println!("Revoked every token issued for {id}.");
        return Ok(());
    }
    let request = CreateTokenRequest {
        scopes: (!scopes.is_empty()).then(|| {
            scopes
                .iter()
                .map(|s| match s {
                    SandboxScopeArg::Exec => TokenScope::Exec,
                    SandboxScopeArg::FsRead => TokenScope::FsRead,
                    SandboxScopeArg::FsWrite => TokenScope::FsWrite,
                    SandboxScopeArg::Transfer => TokenScope::Transfer,
                })
                .collect()
        }),
        ttl_seconds: ttl,
    };
    let grant = client
        .create_sandbox_token(id, &request)
        .await
        .map_err(api_error)?;
    if json {
        return print_json(&serde_json::json!({
            "token": grant.token.expose_secret(),
            "expires_at": grant.token.expires_at(),
            "host": grant.host,
            "url": format!("wss://{}/v1/ws", grant.host),
            // Every server accepts the original name; `subprotocols` lists
            // both names in the order a client should offer them.
            "subprotocol": SUBPROTOCOL,
            "subprotocols": SUBPROTOCOLS,
        }));
    }
    // The token alone on stdout (for `$(...)`); guidance on stderr.
    let mut out = std::io::stdout();
    writeln!(out, "{}", grant.token.expose_secret()).map_err(internal)?;
    eprintln!(
        "Token for wss://{}/v1/ws, expires {}. Send it in the WebSocket subprotocol offer \
         `{}, bearer.<token>`; never put it in a URL. Treat it as a password.",
        grant.host,
        grant.token.expires_at().to_rfc3339(),
        SUBPROTOCOLS.join(", ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::commands::Commands;
    use crate::cli::Args;
    use clap::Parser;

    /// Sets (or clears, with `None`) environment variables for one test and
    /// restores them on drop.
    struct EnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let saved = vars
                .iter()
                .map(|(name, value)| {
                    let previous = std::env::var_os(name);
                    match value {
                        Some(v) => std::env::set_var(name, v),
                        None => std::env::remove_var(name),
                    }
                    (*name, previous)
                })
                .collect();
            Self(saved)
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (name, previous) in &self.0 {
                match previous {
                    Some(v) => std::env::set_var(name, v),
                    None => std::env::remove_var(name),
                }
            }
        }
    }

    #[test]
    #[serial_test::serial]
    fn sandbox_flag_reads_tplr_then_the_legacy_name() {
        let _env = EnvGuard::set(&[
            ("TPLR_EXPERIMENTAL_SANDBOX", None),
            ("BASILICA_EXPERIMENTAL_SANDBOX", Some("1")),
        ]);
        assert!(sandbox_enabled(), "legacy BASILICA_ name still enables");
        drop(_env);

        let _env = EnvGuard::set(&[
            ("TPLR_EXPERIMENTAL_SANDBOX", Some("0")),
            ("BASILICA_EXPERIMENTAL_SANDBOX", Some("1")),
        ]);
        assert!(!sandbox_enabled(), "TPLR_ wins when both are set");
        drop(_env);

        let _env = EnvGuard::set(&[
            ("TPLR_EXPERIMENTAL_SANDBOX", Some("1")),
            ("BASILICA_EXPERIMENTAL_SANDBOX", None),
        ]);
        assert!(sandbox_enabled());
    }

    #[test]
    #[serial_test::serial]
    fn sandbox_domain_env_prefers_tplr_and_falls_back_to_basilica() {
        let config = CliConfig::default();
        let _env = EnvGuard::set(&[
            ("TPLR_SANDBOX_DOMAIN", Some("new.example")),
            ("BASILICA_SANDBOX_DOMAIN", Some("old.example")),
        ]);
        assert_eq!(sandbox_domain(&config).unwrap(), "new.example");
        drop(_env);

        let _env = EnvGuard::set(&[
            ("TPLR_SANDBOX_DOMAIN", None),
            ("BASILICA_SANDBOX_DOMAIN", Some("old.example")),
        ]);
        assert_eq!(sandbox_domain(&config).unwrap(), "old.example");
    }

    fn parse(args: &[&str]) -> SandboxAction {
        let mut argv = vec!["tplr", "sandbox"];
        argv.extend_from_slice(args);
        match Args::try_parse_from(argv).unwrap().command {
            Commands::Sandbox(cmd) => cmd.action,
            other => panic!("not a sandbox command: {other:?}"),
        }
    }

    const ID: &str = "sb-0123456789abcdef";

    #[test]
    fn flag_values() {
        for on in ["1", "true", "TRUE", " yes ", "on"] {
            assert!(flag_set(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some("no")] {
            assert!(!flag_set(off), "{off:?}");
        }
    }

    #[test]
    fn sandbox_is_hidden_but_parses_with_its_alias() {
        use clap::CommandFactory;
        let mut command = Args::command();
        let hidden = command
            .get_subcommands()
            .find(|c| c.get_name() == "sandbox")
            .unwrap()
            .is_hide_set();
        assert!(hidden);
        assert!(!command.render_long_help().to_string().contains("sandbox"));
        assert!(matches!(
            Args::try_parse_from(["tplr", "sb", "list"])
                .unwrap()
                .command,
            Commands::Sandbox(_)
        ));
    }

    #[test]
    fn create_parses_every_option() {
        let SandboxAction::Create(args) = parse(&[
            "create",
            "--profile",
            "agent",
            "--image",
            "img@sha256:00",
            "--cpu",
            "2",
            "--memory",
            "4Gi",
            "--disk",
            "10Gi",
            "--ttl",
            "600",
            "--no-idle-timeout",
            "--network",
            "none",
            "-e",
            "A=1",
            "--env",
            "B=x=y",
            "--job-id",
            "job-1",
            "--idempotency-key",
            "k1",
            "--wait",
            "--wait-timeout",
            "30",
        ]) else {
            panic!("not create")
        };
        let request = build_create_request(&args).unwrap();
        assert_eq!(request.profile, Some(SandboxProfile::Agent));
        assert_eq!(request.ephemeral_storage.as_deref(), Some("10Gi"));
        assert_eq!(request.idle_timeout_seconds, Some(None));
        assert_eq!(request.network, Some(SandboxNetwork::None));
        let env = request.env.unwrap();
        assert_eq!(env["A"], "1");
        assert_eq!(env["B"], "x=y");
        assert_eq!(args.idempotency_key.as_deref(), Some("k1"));
        assert_eq!(args.wait_timeout, 30);

        let SandboxAction::Create(args) = parse(&["create", "--idle-timeout", "120"]) else {
            panic!("not create")
        };
        let request = build_create_request(&args).unwrap();
        assert_eq!(request.idle_timeout_seconds, Some(Some(120)));
        assert_eq!(request.env, None);

        let err = Args::try_parse_from([
            "basilica",
            "sandbox",
            "create",
            "--idle-timeout",
            "1",
            "--no-idle-timeout",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn create_rejects_reserved_env_names() {
        for name in [
            "BASILICA_X",
            "AWS_REGION",
            "PATH",
            "LD_PRELOAD",
            "SANDBOX_ID",
        ] {
            let SandboxAction::Create(args) = parse(&["create", "-e", &format!("{name}=1")]) else {
                panic!("not create")
            };
            assert!(build_create_request(&args).is_err(), "{name}");
        }
    }

    #[test]
    fn exec_takes_argv_verbatim_or_a_shell_string() {
        let SandboxAction::Exec(args) =
            parse(&["exec", ID, "--", "python", "-c", "print(1)", "--flag"])
        else {
            panic!("not exec")
        };
        assert_eq!(args.id, ID);
        assert_eq!(args.command, ["python", "-c", "print(1)", "--flag"]);
        assert_eq!(args.shell, None);

        let SandboxAction::Exec(args) = parse(&[
            "exec",
            ID,
            "--cwd",
            "/tmp",
            "-e",
            "K=V",
            "--timeout",
            "30",
            "--stdin",
            "ls",
            "-la",
        ]) else {
            panic!("not exec")
        };
        assert_eq!(args.command, ["ls", "-la"]);
        assert_eq!(args.cwd.as_deref(), Some("/tmp"));
        assert_eq!(args.timeout, Some(30));
        assert!(args.forward_stdin);

        let SandboxAction::Exec(args) = parse(&["exec", ID, "--shell", "echo $HOME | wc -c"])
        else {
            panic!("not exec")
        };
        assert_eq!(args.shell.as_deref(), Some("echo $HOME | wc -c"));
        assert!(args.command.is_empty());

        assert!(Args::try_parse_from(["tplr", "sandbox", "exec", ID]).is_err());
        assert!(
            Args::try_parse_from(["tplr", "sandbox", "exec", ID, "--shell", "x", "ls"]).is_err()
        );
    }

    #[test]
    fn delete_by_ids_or_job() {
        let SandboxAction::Delete { ids, job_id, yes } = parse(&["rm", ID, "-y"]) else {
            panic!("not delete")
        };
        assert_eq!((ids, job_id, yes), (vec![ID.to_string()], None, true));
        let SandboxAction::Delete { ids, job_id, .. } = parse(&["delete", "--job-id", "j"]) else {
            panic!("not delete")
        };
        assert!(ids.is_empty());
        assert_eq!(job_id.as_deref(), Some("j"));
        assert!(Args::try_parse_from(["tplr", "sandbox", "delete"]).is_err());
        assert!(Args::try_parse_from(["tplr", "sandbox", "delete", ID, "--job-id", "j"]).is_err());
    }

    #[test]
    fn token_scopes_and_revoke() {
        let SandboxAction::Token {
            scope, ttl, revoke, ..
        } = parse(&["token", ID, "--scope", "exec,fs:read", "--ttl", "300"])
        else {
            panic!("not token")
        };
        assert_eq!(scope, [SandboxScopeArg::Exec, SandboxScopeArg::FsRead]);
        assert_eq!(ttl, Some(300));
        assert!(!revoke);
        assert!(Args::try_parse_from([
            "basilica", "sandbox", "token", ID, "--revoke", "--ttl", "5"
        ])
        .is_err());
        // There is no flag that takes a secret.
        assert!(Args::try_parse_from(["tplr", "sandbox", "token", ID, "--secret", "x"]).is_err());
    }

    #[test]
    fn shell_and_cp_and_status_parse() {
        let SandboxAction::Shell { id, shell, cwd } = parse(&["shell", ID]) else {
            panic!("not shell")
        };
        assert_eq!((id.as_str(), shell.as_str(), cwd), (ID, "/bin/sh", None));
        let SandboxAction::Cp {
            source,
            destination,
        } = parse(&["cp", "./a.txt", &format!("{ID}:/workspace/")])
        else {
            panic!("not cp")
        };
        assert_eq!(parse_cp_path(&source), CpPath::Local("./a.txt".into()));
        assert_eq!(
            parse_cp_path(&destination),
            CpPath::Remote {
                id: ID.into(),
                path: "/workspace/".into()
            }
        );
        assert!(matches!(
            parse(&["status", ID]),
            SandboxAction::Status { .. }
        ));
        assert!(matches!(
            parse(&["ls", "--job-id", "j"]),
            SandboxAction::List { .. }
        ));
    }

    #[test]
    fn cp_paths() {
        assert_eq!(parse_cp_path("C:/x"), CpPath::Local("C:/x".into()));
        assert_eq!(parse_cp_path("host:/x"), CpPath::Local("host:/x".into()));
        assert_eq!(
            parse_cp_path(&format!("{ID}:")),
            CpPath::Local(format!("{ID}:").into())
        );
        assert_eq!(
            parse_cp_path(&format!("{ID}:rel/x")),
            CpPath::Remote {
                id: ID.into(),
                path: "rel/x".into()
            }
        );
    }

    #[test]
    fn env_parsing() {
        let env = parse_env_file("# c\n\nA=1\nexport B = two\nC==\n").unwrap();
        assert_eq!(env["A"], "1");
        assert_eq!(env["B"], " two");
        assert_eq!(env["C"], "=");
        assert!(parse_env_file("NOEQUALS\n").is_err());
        assert!(parse_env_pair("BAD-NAME=1").is_err());
        assert!(parse_env_pair("=1").is_err());
    }

    #[test]
    fn exit_status_follows_shell_conventions() {
        let exited = |code, signal: Option<&str>, timed_out| Exited {
            code,
            signal: signal.map(str::to_string),
            timed_out,
            truncated: false,
            duration_ms: 0,
        };
        assert_eq!(exit_status(&exited(Some(0), None, false)), 0);
        assert_eq!(exit_status(&exited(Some(3), None, false)), 3);
        assert_eq!(exit_status(&exited(None, Some("KILL"), false)), 137);
        assert_eq!(exit_status(&exited(None, Some("INT"), false)), 130);
        assert_eq!(exit_status(&exited(None, Some("KILL"), true)), 124);
        assert_eq!(exit_status(&exited(None, Some("USR1"), false)), 1);
        assert!(finish(&exited(Some(0), None, false)).is_ok());
        assert!(matches!(
            finish(&exited(Some(2), None, false)),
            Err(CliError::CommandExit { code: 2, .. })
        ));
    }

    #[test]
    fn errors_point_at_the_fix() {
        assert!(matches!(
            api_error(ApiError::Authorization {
                message: "Access forbidden".into()
            }),
            CliError::MissingPrerequisite { ref field, .. } if field == "sandbox scopes"
        ));
        assert!(matches!(
            api_error(ApiError::InsufficientBalance {
                message: "low".into()
            }),
            CliError::MissingPrerequisite { ref field, .. } if field == "balance"
        ));
        assert!(matches!(
            api_error(ApiError::Sandbox {
                status: 404,
                code: SandboxErrorCode::SandboxesDisabled,
                message: "off".into(),
                request_id: "r".into()
            }),
            CliError::MissingPrerequisite { ref field, .. } if field == "sandboxes"
        ));
    }

    #[test]
    fn a_second_ctrl_c_kills_only_when_it_follows_quickly() {
        let mut esc = InterruptEscalation::default();
        let t0 = Instant::now();
        assert_eq!(esc.on_interrupt(t0), Signal::Int);
        assert_eq!(
            esc.on_interrupt(t0 + Duration::from_millis(1_500)),
            Signal::Kill
        );
        // After a kill, the next Ctrl+C starts over.
        assert_eq!(esc.on_interrupt(t0 + Duration::from_secs(2)), Signal::Int);
        // A Ctrl+C long after the previous one interrupts again.
        let later = t0 + Duration::from_secs(60);
        assert_eq!(esc.on_interrupt(later), Signal::Int);
        assert_eq!(
            esc.on_interrupt(later + Duration::from_secs(3)),
            Signal::Int
        );
        assert_eq!(
            esc.on_interrupt(later + Duration::from_secs(4)),
            Signal::Kill
        );
    }

    #[test]
    fn stdin_is_forwarded_in_chunks_until_eof() {
        let data: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let received = runtime.block_on(async {
            let mut rx = spawn_stdin_reader(std::io::Cursor::new(data.clone())).unwrap();
            let mut out = Vec::new();
            while let Some(chunk) = rx.recv().await {
                assert!(chunk.len() <= STDIN_READ_BYTES);
                out.extend(chunk);
            }
            out
        });
        assert_eq!(received, data);
    }

    /// Regression: with `tokio::io::stdin`, a read still waiting on the
    /// terminal kept the runtime (and so the CLI) from exiting after the
    /// remote command finished.
    #[test]
    fn a_blocked_stdin_read_does_not_hold_up_runtime_shutdown() {
        struct Blocked(std::sync::mpsc::Receiver<()>);
        impl Read for Blocked {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                let _ = self.0.recv();
                Ok(0)
            }
        }
        let (unblock, blocked) = std::sync::mpsc::channel::<()>();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let _chunks = spawn_stdin_reader(Blocked(blocked)).unwrap();
            tokio::task::yield_now().await;
        });
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(runtime);
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "runtime shutdown waited for a blocked stdin read"
        );
        drop(unblock);
    }

    #[test]
    fn exec_timeouts_longer_than_a_connection_are_refused_up_front() {
        assert!(check_exec_timeout(ID, None).is_ok());
        assert!(check_exec_timeout(ID, Some(MAX_EXEC_TIMEOUT_SECONDS)).is_ok());
        let err = check_exec_timeout(ID, Some(MAX_EXEC_TIMEOUT_SECONDS + 1)).unwrap_err();
        let CliError::MissingInput { field, hint } = err else {
            panic!("not a usage error: {err}")
        };
        assert_eq!(field, "timeout");
        assert!(hint.contains("nohup"), "{hint}");
        assert!(hint.contains(ID), "{hint}");
    }

    #[test]
    fn the_shell_lives_at_most_one_connection() {
        assert_eq!(shell_timeout(Some(120)), 120);
        assert_eq!(shell_timeout(Some(3_600)), MAX_EXEC_TIMEOUT_SECONDS);
        assert_eq!(shell_timeout(None), MAX_EXEC_TIMEOUT_SECONDS);
    }

    #[test]
    fn a_failed_wait_keeps_the_sandbox_id() {
        let err = not_ready(ID, ApiError::Timeout);
        assert!(
            matches!(&err, CliError::SandboxNotReady { id, .. } if id == ID),
            "{err}"
        );
        assert!(err.to_string().contains(ID));
    }

    fn chunks(
        parts: Vec<std::result::Result<Vec<u8>, SandboxError>>,
    ) -> impl FnMut(u64) -> std::future::Ready<std::result::Result<Vec<u8>, SandboxError>> {
        let mut parts = parts.into_iter();
        move |_offset| std::future::ready(parts.next().expect("no more chunks"))
    }

    fn dir_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[tokio::test]
    async fn a_download_replaces_the_file_only_when_complete() {
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("out.json");
        std::fs::write(&local, b"previous").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&local, std::fs::Permissions::from_mode(0o640)).unwrap();
        }

        let bytes = download_to(
            &local,
            4,
            chunks(vec![Ok(b"abcd".to_vec()), Ok(b"ef".to_vec())]),
        )
        .await
        .unwrap();
        assert_eq!(bytes, 6);
        assert_eq!(std::fs::read(&local).unwrap(), b"abcdef");
        assert_eq!(dir_entries(dir.path()), ["out.json"]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&local).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o640);
        }
    }

    #[tokio::test]
    async fn a_failed_download_leaves_the_existing_file_and_no_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("out.json");
        std::fs::write(&local, b"previous").unwrap();

        let err = download_to(
            &local,
            4,
            chunks(vec![
                Ok(b"abcd".to_vec()),
                Err(SandboxError::Timeout("the next chunk")),
            ]),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
        assert_eq!(std::fs::read(&local).unwrap(), b"previous");
        assert_eq!(dir_entries(dir.path()), ["out.json"]);

        // A new file is not created at all when the copy fails.
        let fresh = dir.path().join("new.bin");
        download_to(&fresh, 4, chunks(vec![Err(SandboxError::Closed)]))
            .await
            .unwrap_err();
        assert!(!fresh.exists());
        assert_eq!(dir_entries(dir.path()), ["out.json"]);
    }

    #[test]
    #[serial_test::serial]
    fn domain_comes_from_config_when_env_is_unset() {
        // The env override is exercised by the binary; here only the config path.
        if basilica_sdk::env::is_set(SANDBOX_DOMAIN_ENV) {
            return;
        }
        let mut config = CliConfig::default();
        assert!(matches!(
            sandbox_domain(&config),
            Err(CliError::MissingPrerequisite { .. })
        ));
        config.sandbox.domain = Some("sandbox.example.com".into());
        assert_eq!(sandbox_domain(&config).unwrap(), "sandbox.example.com");
    }
}
