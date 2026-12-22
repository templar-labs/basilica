//! `basilica provider ...`: register as a Bourse provider, manage nodes, read
//! earnings and manage the payout address.
//!
//! Payout-address changes need a wallet signature: the CLI prints the EIP-4361
//! message for `wallet challenge` and sends the signature you produce with your
//! own wallet in `wallet set`. It never holds a private key.

use crate::cli::commands::{ProviderAction, ProviderNodeAction, ProviderWalletAction};
use crate::error::CliError;
use crate::output::{json_output, print_success};
use basilica_common::bourse::{NodeLifecycle, PayoutChallengePurpose};
use basilica_sdk::bourse::{
    BindPayoutAddressRequest, BourseNodeDetail, CreateNodeRequest, CreateProviderRequest,
};
use basilica_sdk::BasilicaClient;
use chrono::{DateTime, Utc};
use console::style;
use std::path::Path;

/// Runtime gate for the command, and for the login scopes it needs
pub const PROVIDER_FLAG_ENV: &str = "BASILICA_EXPERIMENTAL_PROVIDER";

/// Whether provider commands are enabled (`BASILICA_EXPERIMENTAL_PROVIDER=1`)
pub fn provider_enabled() -> bool {
    super::sandbox::flag_set(std::env::var(PROVIDER_FLAG_ENV).ok().as_deref())
}

/// Refuse provider commands until the Bourse opens
pub fn require_enabled() -> Result<(), CliError> {
    if provider_enabled() {
        return Ok(());
    }
    Err(CliError::MissingPrerequisite {
        field: "Bourse provider access".into(),
        hint: format!(
            "The Bourse is not open to providers yet. If you were invited, set \
             {PROVIDER_FLAG_ENV}=1, then run `basilica logout` and `basilica login` so \
             your login includes the provider scopes."
        ),
    })
}

fn invalid(message: impl Into<String>) -> CliError {
    CliError::Internal(color_eyre::eyre::eyre!(message.into()))
}

/// The `authorized_keys` lines of a node, or why there are none: a retired node
/// has no setup lines, and while the verifier's CA keys are unreachable the API
/// returns none, which must not look like an empty success
fn setup_lines(detail: &BourseNodeDetail) -> Result<&[String], CliError> {
    if detail.setup_unavailable {
        return Err(invalid(
            "Setup lines are temporarily unavailable; retry later",
        ));
    }
    if detail.node.lifecycle == NodeLifecycle::Retired {
        return Err(invalid("The node is retired and has no setup lines"));
    }
    Ok(&detail.authorized_keys_lines)
}

fn parse_time(label: &str, value: &Option<String>) -> Result<Option<DateTime<Utc>>, CliError> {
    value
        .as_deref()
        .map(|v| {
            DateTime::parse_from_rfc3339(v)
                .map(|t| t.with_timezone(&Utc))
                .map_err(|e| invalid(format!("--{label} must be an RFC 3339 time: {e}")))
        })
        .transpose()
}

fn read_host_keys(path: &Path) -> Result<Vec<String>, CliError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| invalid(format!("cannot read {}: {e}", path.display())))?;
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect();
    if lines.is_empty() {
        return Err(invalid(format!(
            "{} holds no host public keys (copy /etc/ssh/ssh_host_*_key.pub from the node)",
            path.display()
        )));
    }
    Ok(lines)
}

/// The hint shown when the API refuses a Bourse call for lack of scope
pub const RELOGIN_HINT: &str = "Your login lacks the Bourse provider scopes. Run \
     `basilica logout` and `basilica login` with BASILICA_EXPERIMENTAL_PROVIDER=1 set, then retry.";

/// Whether the error is the scope middleware refusing the call, which means
/// the session was issued before the provider scopes existed. That refusal is
/// a 403 with an empty body, which the SDK reports as "Access forbidden". Every
/// other 403 (a blocked country, a suspended provider, a refused address)
/// carries its own message and gets no re-login hint.
fn is_scope_refusal(error: &CliError) -> bool {
    matches!(
        error,
        CliError::Api(basilica_sdk::error::ApiError::Authorization { message })
            if message == "Access forbidden"
    )
}

pub async fn handle_provider(
    client: &BasilicaClient,
    action: &ProviderAction,
    json: bool,
) -> Result<(), CliError> {
    let result = run_provider(client, action, json).await;
    if let Err(error) = &result {
        if is_scope_refusal(error) {
            eprintln!("{}", style(RELOGIN_HINT).yellow());
        }
    }
    result
}

async fn run_provider(
    client: &BasilicaClient,
    action: &ProviderAction,
    json: bool,
) -> Result<(), CliError> {
    match action {
        ProviderAction::Register {
            display_name,
            contact_email,
            country_code,
            terms_version,
        } => {
            let profile = client
                .create_bourse_provider(&CreateProviderRequest {
                    display_name: display_name.clone(),
                    contact_email: contact_email.clone(),
                    country_code: country_code.to_ascii_uppercase(),
                    terms_version: terms_version.clone(),
                })
                .await?;
            if json {
                return Ok(json_output(&profile)?);
            }
            print_success(&format!(
                "Provider {} is {}",
                profile.display_name, profile.status
            ));
        }
        ProviderAction::Show => {
            let profile = client.get_bourse_provider().await?;
            if json {
                return Ok(json_output(&profile)?);
            }
            println!(
                "{} ({})",
                style(&profile.display_name).bold(),
                profile.status
            );
            println!("  Account:  {}", profile.user_id);
            println!("  Country:  {}", profile.country_code);
            println!("  Terms:    {}", profile.terms_version);
            if let Some(reason) = &profile.status_reason {
                println!("  Reason:   {reason}");
            }
        }
        ProviderAction::Node { action } => handle_node(client, action, json).await?,
        ProviderAction::Earnings { from, to } => {
            let statements = client
                .get_bourse_earnings(parse_time("from", from)?, parse_time("to", to)?)
                .await?;
            if json {
                return Ok(json_output(&statements)?);
            }
            if statements.is_empty() {
                println!("No settled earnings in this range.");
            }
            for s in &statements {
                println!(
                    "{} to {}",
                    s.epoch_start.format("%Y-%m-%d %H:%M"),
                    s.epoch_end.format("%Y-%m-%d %H:%M"),
                );
                for line in &s.lines {
                    println!("  {:<4} {:<12} ${}", line.kind, line.category, line.usd);
                }
            }
        }
        ProviderAction::Wallet { action } => handle_wallet(client, action, json).await?,
        ProviderAction::Payouts => {
            let payouts = client.get_bourse_payouts().await?;
            if json {
                return Ok(json_output(&payouts)?);
            }
            let s = &payouts.summary;
            println!("{}", style("Balance (USD)").bold());
            println!("  Earned:     {}", s.earned_usd);
            println!("  Vested:     {}", s.vested_usd);
            println!("  Unvested:   {}", s.unvested_usd);
            println!("  Forfeited:  {}", s.forfeited_usd);
            println!("  Paid:       {}", s.paid_usd);
            println!("  Available:  {}", s.available_usd);
            println!("  Capped:     {}", s.capped_usd);
            println!("  Held:       {}", s.held_usd);
            if !s.payouts_enabled {
                println!("{}", style("Payouts are not enabled yet.").yellow());
            }
            for p in &payouts.payouts {
                println!(
                    "  {} {:<16} {} {}",
                    p.created_at.format("%Y-%m-%d"),
                    p.kind,
                    p.amount_usd,
                    p.tx_hash.as_deref().unwrap_or("")
                );
            }
        }
    }
    Ok(())
}

async fn handle_node(
    client: &BasilicaClient,
    action: &ProviderNodeAction,
    json: bool,
) -> Result<(), CliError> {
    match action {
        ProviderNodeAction::Add {
            ip,
            port,
            user,
            price_cents,
            host_keys_file,
        } => {
            let response = client
                .create_bourse_node(&CreateNodeRequest {
                    ssh_ip: ip.clone(),
                    ssh_port: *port,
                    ssh_user: user.clone(),
                    price_per_gpu_hour_cents: *price_cents,
                    host_key_lines: read_host_keys(host_keys_file)?,
                })
                .await?;
            if json {
                return Ok(json_output(&response)?);
            }
            print_success(&format!("Node {} added", response.node.node_id));
            println!("{}", response.setup_instructions);
            for line in &response.authorized_keys_lines {
                println!("{line}");
            }
        }
        ProviderNodeAction::List => {
            let nodes = client.list_bourse_nodes().await?;
            if json {
                return Ok(json_output(&nodes)?);
            }
            for detail in &nodes {
                let n = &detail.node;
                println!(
                    "{}  {}:{}  {}  {}",
                    n.node_id, n.ssh_ip, n.ssh_port, n.lifecycle, n.verification_state
                );
            }
        }
        ProviderNodeAction::Show { node_id } => {
            let detail = client.get_bourse_node(node_id).await?;
            if json {
                return Ok(json_output(&detail)?);
            }
            let n = &detail.node;
            println!("{}  {}:{}", n.node_id, n.ssh_ip, n.ssh_port);
            println!("  Lifecycle:    {}", n.lifecycle);
            println!(
                "  Set up:       {}",
                if n.address_claimed { "yes" } else { "no" }
            );
            println!("  Verification: {}", n.verification_state);
            if let Some(reason) = &n.verification_reason {
                println!("  Reason:       {reason}");
            }
            if let (Some(model), Some(count)) = (&n.gpu_model, n.gpu_count) {
                println!("  GPUs:         {count} x {model}");
            }
            for fingerprint in &n.host_key_fingerprints {
                println!("  Host key:     {fingerprint}");
            }
            if detail.setup_unavailable {
                println!("  Setup lines:  temporarily unavailable; retry later");
            }
        }
        ProviderNodeAction::SetPrice {
            node_id,
            price_cents,
        } => {
            let node = client.set_bourse_node_price(node_id, *price_cents).await?;
            if json {
                return Ok(json_output(&node)?);
            }
            print_success(&format!(
                "Node {} now costs {} cents per GPU-hour",
                node.node_id, node.price_per_gpu_hour_cents
            ));
        }
        ProviderNodeAction::SetHostKeys {
            node_id,
            host_keys_file,
        } => {
            let node = client
                .set_bourse_node_host_keys(node_id, &read_host_keys(host_keys_file)?)
                .await?;
            if json {
                return Ok(json_output(&node)?);
            }
            print_success("Host keys replaced; the node will be verified again");
        }
        ProviderNodeAction::Retire { node_id } => {
            let node = client.retire_bourse_node(node_id).await?;
            if json {
                return Ok(json_output(&node)?);
            }
            print_success("Node is draining and retires after its last rental");
        }
        ProviderNodeAction::SetupLines { node_id } => {
            let detail = client.get_bourse_node(node_id).await?;
            for line in setup_lines(&detail)? {
                println!("{line}");
            }
        }
        ProviderNodeAction::Probe { node_id } => {
            let node = client.request_bourse_node_probe(node_id).await?;
            if json {
                return Ok(json_output(&node)?);
            }
            print_success("Probe request recorded");
            println!(
                "Basilica restarts probing at its next directory sync, within a few minutes. \
                 The node shows awaiting_setup until a probe succeeds."
            );
        }
    }
    Ok(())
}

async fn handle_wallet(
    client: &BasilicaClient,
    action: &ProviderWalletAction,
    json: bool,
) -> Result<(), CliError> {
    match action {
        ProviderWalletAction::Challenge {
            address,
            purpose,
            change_to,
        } => {
            let purpose = purpose
                .parse::<PayoutChallengePurpose>()
                .map_err(|e| invalid(e.to_string()))?;
            let challenge = client
                .bourse_payout_address_challenge(address, purpose, change_to.as_deref())
                .await?;
            if json {
                return Ok(json_output(&challenge)?);
            }
            println!("{}", challenge.message);
            println!();
            println!("Nonce: {}", challenge.nonce);
            println!("Sign the message above with personal_sign, then run `basilica provider wallet set`.");
        }
        ProviderWalletAction::Set {
            address,
            nonce,
            signature,
            cosign_nonce,
            cosign_signature,
        } => {
            let profile = client
                .set_bourse_payout_address(&BindPayoutAddressRequest {
                    address: address.clone(),
                    nonce: nonce.clone(),
                    signature: signature.clone(),
                    cosign_nonce: cosign_nonce.clone(),
                    cosign_signature: cosign_signature.clone(),
                })
                .await?;
            if json {
                return Ok(json_output(&profile)?);
            }
            print_success("Payout address recorded; it takes effect after its waiting period");
        }
        ProviderWalletAction::Show => {
            let payouts = client.get_bourse_payouts().await?;
            if json {
                return Ok(json_output(&payouts.address)?);
            }
            match payouts.address {
                Some(a) => {
                    println!(
                        "Effective: {}",
                        a.effective_address.as_deref().unwrap_or("none")
                    );
                    if let Some(pending) = &a.pending_address {
                        println!("Pending:   {pending}");
                    }
                    if a.frozen {
                        println!("{}", style("Payouts are frozen.").yellow());
                    }
                }
                None => println!("No payout address."),
            }
        }
        ProviderWalletAction::Freeze => {
            client.freeze_bourse_payout_address().await?;
            print_success("Payouts are frozen until you unfreeze with a fresh challenge");
        }
        ProviderWalletAction::Unfreeze { nonce, signature } => {
            client
                .unfreeze_bourse_payout_address(nonce, signature)
                .await?;
            print_success("Payouts resumed");
        }
        ProviderWalletAction::CancelPending => {
            client.cancel_pending_bourse_payout_address().await?;
            print_success("Pending payout address change cancelled");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node_detail(
        lifecycle: NodeLifecycle,
        unavailable: bool,
        lines: &[&str],
    ) -> BourseNodeDetail {
        serde_json::from_value(serde_json::json!({
            "node_id": uuid::Uuid::nil(),
            "ssh_ip": "203.0.113.7",
            "ssh_port": 22,
            "ssh_user": "basilica",
            "price_per_gpu_hour_cents": 100,
            "lifecycle": lifecycle,
            "verification_state": "awaiting_setup",
            "verification_reason": null,
            "gpu_model": null,
            "gpu_count": null,
            "address_claimed": false,
            "host_key_fingerprints": [],
            "last_verified_at": null,
            "created_at": "2026-01-01T00:00:00Z",
            "authorized_keys_lines": lines,
            "setup_unavailable": unavailable,
        }))
        .unwrap()
    }

    #[test]
    fn setup_lines_never_succeed_silently_without_lines() {
        let ok = node_detail(NodeLifecycle::Active, false, &["line-1"]);
        assert_eq!(setup_lines(&ok).unwrap(), ["line-1".to_string()]);
        let unavailable = node_detail(NodeLifecycle::Active, true, &[]);
        assert!(setup_lines(&unavailable)
            .unwrap_err()
            .to_string()
            .contains("retry later"));
        let retired = node_detail(NodeLifecycle::Retired, false, &[]);
        assert!(setup_lines(&retired)
            .unwrap_err()
            .to_string()
            .contains("retired"));
    }

    #[test]
    fn provider_is_hidden_but_parses() {
        use crate::cli::Args;
        use clap::{CommandFactory, Parser};
        let mut command = Args::command();
        let hidden = command
            .get_subcommands()
            .find(|c| c.get_name() == "provider")
            .unwrap()
            .is_hide_set();
        assert!(hidden);
        assert!(!command.render_long_help().to_string().contains("provider "));
        assert!(Args::try_parse_from(["basilica", "provider", "show"]).is_ok());
    }

    #[test]
    fn only_an_authorization_refusal_prints_the_relogin_hint() {
        let refused = CliError::Api(basilica_sdk::error::ApiError::Authorization {
            message: "Access forbidden".into(),
        });
        assert!(is_scope_refusal(&refused));
        let other = CliError::Api(basilica_sdk::error::ApiError::Authorization {
            message: "Registration is not available in your country".into(),
        });
        assert!(!is_scope_refusal(&other));
        let missing = CliError::Api(basilica_sdk::error::ApiError::NotFound {
            resource: "node".into(),
        });
        assert!(!is_scope_refusal(&missing));
        assert!(RELOGIN_HINT.contains("login"));
        assert!(RELOGIN_HINT.contains(PROVIDER_FLAG_ENV));
    }

    #[test]
    fn host_key_files_skip_comments_and_blank_lines_and_must_hold_a_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(
            &path,
            "# from the node\n\nssh-ed25519 AAAA host\n  ssh-rsa BBBB  \n",
        )
        .unwrap();
        assert_eq!(
            read_host_keys(&path).unwrap(),
            vec![
                "ssh-ed25519 AAAA host".to_string(),
                "ssh-rsa BBBB".to_string()
            ]
        );
        std::fs::write(&path, "# nothing\n\n").unwrap();
        assert!(read_host_keys(&path).is_err());
        assert!(read_host_keys(&dir.path().join("absent")).is_err());
    }
}
