//! Tier A Hermetic Deterministic Simulation Tests for `basilica-sdk` (Epic #3931 W12b).
//!
//! Covers auth/TLS boundaries, JWT refresh schedules, HTTP error classification,
//! pre-flight client validation, and RL revision publish idempotency/conflict retry
//! invariants across `BASILICA_DST_SEEDS` (default 20 PR / 1,000 nightly).
//! Zero loopback TCP; 100% deterministic across OS processes.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use basilica_common::dst::{run_dst, run_dst_async, Clock, FaultKind, IdGen, SeedConfig};
use basilica_sdk::auth::{TokenManager, TokenSet};
use basilica_sdk::error::{ApiError, ErrorDetails, ErrorResponse};
use basilica_sdk::rl::{
    CreateRlPolicyRequest, CreateRlRevisionRequest, RlPolicyBaseModel, RlPolicyStorage,
    RlRelayMode, RlRelayRequest, RlRevisionArtifact, RotateRelayCredentialsRequest,
};
use basilica_sdk::{BasilicaClient, ClientBuilder};
use reqwest::StatusCode;

fn make_jwt(iat: Option<u64>, exp: Option<u64>) -> String {
    let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"RS256","typ":"JWT"}"#);
    let mut claims = serde_json::Map::new();
    if let Some(v) = iat {
        claims.insert("iat".into(), serde_json::Value::from(v));
    }
    if let Some(v) = exp {
        claims.insert("exp".into(), serde_json::Value::from(v));
    }
    let payload = URL_SAFE_NO_PAD.encode(serde_json::Value::Object(claims).to_string());
    format!("{header}.{payload}.sig")
}

fn error_body(code: &str, message: &str, retryable: bool) -> String {
    let resp = ErrorResponse {
        error: ErrorDetails {
            code: code.to_owned(),
            message: message.to_owned(),
            timestamp: chrono::DateTime::from_timestamp(1_700_000_000, 0).expect("valid ts"),
            retryable,
        },
    };
    serde_json::to_string(&resp).expect("serialize error response")
}

fn is_f1_refusal(err: &ApiError) -> bool {
    match err {
        ApiError::BadRequest { message } => {
            let lower = message.to_ascii_lowercase();
            !lower.contains("already exists") && !lower.contains("concurrent publish detected")
        }
        _ => false,
    }
}

fn is_f3_conflict(err: &ApiError) -> bool {
    match err {
        ApiError::Conflict { message } => message
            .to_ascii_lowercase()
            .contains("concurrent publish detected"),
        _ => false,
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sdk_dst_auth_and_tls_boundaries() {
    let report = run_dst_async(
        "sdk_dst_auth_and_tls_boundaries",
        SeedConfig::from_env(),
        |mut ctx| async move {
            // 1. Builder auth boundary: missing auth must fail closed with InvalidRequest.
            let missing = ClientBuilder::default()
                .base_url("https://api.basilica.ai")
                .build();
            ctx.check(
                "missing_auth_fails_closed",
                matches!(missing, Err(ApiError::InvalidRequest { .. })),
                || format!("expected InvalidRequest, got {missing:?}"),
            );

            // 2. API key takes precedence over direct tokens in TokenManager.
            let api_key = format!("basilica_{}", ctx.ids.next_uuid_string());
            let tm_key = TokenManager::new_api_key(api_key.clone());
            let resolved = tm_key.get_access_token().await;
            ctx.check(
                "api_key_token_manager_returns_key",
                matches!(&resolved, Ok(v) if v == &api_key),
                || format!("expected Ok({api_key}), got {resolved:?}"),
            );

            // 3. TokenSet JWT refresh lead & expiry boundaries under virtual clock.
            let base_now = ctx.clock.now_ms() / 1000;
            let lifetime_secs = match ctx.rng.gen_range(0..4) {
                0 => ctx.rng.gen_range(10..120),      // short-lived token
                1 => ctx.rng.gen_range(600..3600),    // medium token
                2 => ctx.rng.gen_range(7200..172800), // long token (>2h, capped at 1h lead)
                _ => ctx.rng.gen_range(1..10),        // ultra-short token
            };
            let has_iat = ctx.rng.gen_bool(0.75);
            let iat = has_iat.then_some(base_now);
            let exp = base_now + lifetime_secs;
            let tokens = TokenSet::new(make_jwt(iat, Some(exp)), "refresh_tok".into());

            let expected_lead = if has_iat {
                (lifetime_secs / 2).min(3600)
            } else {
                300
            };

            // Before refresh window (when lifetime > lead): neither expired nor needs_refresh.
            if lifetime_secs > expected_lead + 1 {
                let t_early = base_now;
                ctx.check(
                    "fresh_token_not_expired",
                    !tokens.is_expired_at(t_early),
                    || format!("t={t_early} exp={exp}"),
                );
                ctx.check(
                    "fresh_token_no_early_refresh",
                    !tokens.needs_refresh_at(t_early),
                    || format!("t={t_early} exp={exp} lead={expected_lead}"),
                );
            }

            // Exactly at refresh threshold: needs_refresh MUST be true.
            let t_refresh = exp.saturating_sub(expected_lead);
            ctx.check(
                "token_refreshes_at_lead_boundary",
                tokens.needs_refresh_at(t_refresh),
                || format!("t={t_refresh} exp={exp} lead={expected_lead}"),
            );

            // Exactly at expiry: expired AND time_until_expiry == 0.
            ctx.check(
                "token_expired_at_exp",
                tokens.is_expired_at(exp)
                    && tokens.time_until_expiry_at(exp) == Some(Duration::ZERO),
                || format!("exp={exp}"),
            );

            // Fault injection: corrupt/malformed JWT payload must never panic and defaults non-expired.
            ctx.faults
                .record_fault(FaultKind::PartialWrite { max_bytes: 16 });
            let bad_jwt = match ctx.rng.gen_range(0..4) {
                0 => "not-a-jwt".to_owned(),
                1 => "a.!!!invalid_base64!!!.c".to_owned(),
                2 => format!("a.{}.c", URL_SAFE_NO_PAD.encode("not-json")),
                _ => make_jwt(Some(base_now), None),
            };
            let bad_tokens = TokenSet::new(bad_jwt, "r".into());
            ctx.check(
                "malformed_jwt_does_not_panic_or_expire",
                !bad_tokens.is_expired_at(base_now + 999_999)
                    && !bad_tokens.needs_refresh_at(base_now + 999_999)
                    && bad_tokens.time_until_expiry_at(base_now).is_none(),
                || "malformed JWT should have no expiration".into(),
            );

            // 4. Cleartext credential TLS boundary (including prefix/userinfo/case bypasses!).
            let unsafe_urls = [
                "http://api.basilica.ai",
                "HTTP://api.basilica.ai",
                "http://localhost.evil.com",
                "http://localhost@evil.com",
                "http://127.evil.com",
                "http://127.0.0.1@evil.com:8080",
                "ftp://api.basilica.ai",
                "not a valid url",
            ];
            let chosen_unsafe =
                unsafe_urls[ctx.rng.gen_range(0..unsafe_urls.len() as u64) as usize];
            ctx.faults.record_fault(FaultKind::Drop);
            ctx.record_event("tls_check", chosen_unsafe);

            let unsafe_client = ClientBuilder::default()
                .base_url(chosen_unsafe)
                .with_api_key("test-key")
                .build()
                .expect("builder accepts url string");

            let policy_req = CreateRlPolicyRequest {
                name: "policy-alpha".into(),
                base_model: RlPolicyBaseModel {
                    repo: "Qwen/Qwen2.5-7B".into(),
                    commit: "a".repeat(40),
                    tokenizer_digest: format!("sha256:{}", "b".repeat(64)),
                },
                update_format: "pulse-bf16-v1".into(),
                storage: RlPolicyStorage {
                    mode: None,
                    backend: "r2".into(),
                    bucket: "weights".into(),
                    endpoint: "https://r2.example.com".into(),
                    region: None,
                    addressing: None,
                    credentials_secret: None,
                    access_key_id: Some("AKIA_TEST".into()),
                    secret_access_key: Some("SECRET_TEST".into()),
                    direct_fetch: None,
                },
                extra: Default::default(),
            };
            let create_res = unsafe_client.create_rl_policy(policy_req).await;
            ctx.check(
                "cleartext_policy_credentials_refused",
                matches!(create_res, Err(ApiError::InvalidRequest { .. })),
                || format!("url={chosen_unsafe} res={create_res:?}"),
            );

            let rot_res = unsafe_client
                .rotate_rl_policy_credentials(
                    "policy-alpha",
                    RotateRelayCredentialsRequest {
                        access_key_id: "AKIA_NEW".into(),
                        secret_access_key: "SECRET_NEW".into(),
                    },
                )
                .await;
            ctx.check(
                "cleartext_rotate_credentials_refused",
                matches!(rot_res, Err(ApiError::InvalidRequest { .. })),
                || format!("url={chosen_unsafe} res={rot_res:?}"),
            );

            // Debug redaction invariant on credential rotation requests.
            let dbg = format!(
                "{:?}",
                RotateRelayCredentialsRequest {
                    access_key_id: "AKIA_SUPER_SECRET".into(),
                    secret_access_key: "TOP_SECRET_VALUE".into(),
                }
            );
            ctx.check(
                "rotate_credentials_debug_redacted",
                !dbg.contains("AKIA_SUPER_SECRET") && !dbg.contains("TOP_SECRET_VALUE"),
                || format!("leaked secret in Debug: {dbg}"),
            );

            ctx.clock.advance_ms(50);
            ctx
        },
    )
    .await;

    assert!(report.seeds_executed >= 1);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sdk_dst_error_classification_and_preflight_validation() {
    let report = run_dst_async(
        "sdk_dst_error_classification_and_preflight_validation",
        SeedConfig::from_env(),
        |mut ctx| async move {
            let statuses = [
                StatusCode::BAD_REQUEST,
                StatusCode::UNAUTHORIZED,
                StatusCode::FORBIDDEN,
                StatusCode::NOT_FOUND,
                StatusCode::CONFLICT,
                StatusCode::TOO_MANY_REQUESTS,
                StatusCode::INTERNAL_SERVER_ERROR,
                StatusCode::BAD_GATEWAY,
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::GATEWAY_TIMEOUT,
            ];

            for _ in 0..8 {
                let status = statuses[ctx.rng.gen_range(0..statuses.len() as u64) as usize];
                let corrupt_body = ctx.rng.gen_bool(0.4);
                let missing_auth_code = ctx.rng.gen_bool(0.5);
                let body = if corrupt_body {
                    ctx.faults
                        .record_fault(FaultKind::PartialWrite { max_bytes: 32 });
                    "<html>502 Bad Gateway truncated".to_owned()
                } else {
                    let code = if status == StatusCode::UNAUTHORIZED && missing_auth_code {
                        "BASILICA_API_AUTH_MISSING"
                    } else {
                        "BASILICA_API_ERR"
                    };
                    error_body(code, "simulated error message", status.is_server_error())
                };

                let err = BasilicaClient::classify_error_response(status, &body);
                ctx.record_event("classify", format!("{status} -> {}", err.error_code()));

                let expected_variant = match status {
                    StatusCode::BAD_REQUEST => matches!(err, ApiError::BadRequest { .. }),
                    StatusCode::CONFLICT => matches!(err, ApiError::Conflict { .. }),
                    StatusCode::FORBIDDEN => matches!(err, ApiError::Authorization { .. }),
                    StatusCode::NOT_FOUND => matches!(err, ApiError::NotFound { .. }),
                    StatusCode::TOO_MANY_REQUESTS => matches!(err, ApiError::RateLimitExceeded),
                    StatusCode::UNAUTHORIZED => {
                        if !corrupt_body && missing_auth_code {
                            matches!(err, ApiError::MissingAuthentication { .. })
                        } else {
                            matches!(err, ApiError::Authentication { .. })
                        }
                    }
                    _ => matches!(err, ApiError::Internal { .. }),
                };
                ctx.check(
                    "http_status_maps_to_exact_api_error",
                    expected_variant,
                    || format!("status={status} corrupt={corrupt_body} err={err:?}"),
                );
                // Critical publish F1/F3 separation: 400 and 409 must NEVER conflate.
                ctx.check(
                    "bad_request_and_conflict_never_conflate",
                    !(status == StatusCode::CONFLICT && matches!(err, ApiError::BadRequest { .. }))
                        && !(status == StatusCode::BAD_REQUEST
                            && matches!(err, ApiError::Conflict { .. })),
                    || format!("status={status} err={err:?}"),
                );
                if status.is_client_error() {
                    ctx.check(
                        "client_status_marked_client_error",
                        err.is_client_error(),
                        || format!("status={status} err={err:?}"),
                    );
                }
            }

            // Pre-flight grammar validation must fail locally before any network I/O.
            let client = ClientBuilder::default()
                .base_url("https://unreachable.invalid")
                .with_api_key("k")
                .build()
                .expect("client");

            let long_rev = "a".repeat(129);
            let long_sess = "s".repeat(53);
            let bad_names = ["", "-bad", "bad-", "BadUpper", "a/b", "a..b", "has space"];
            let bad_revs = [
                "",
                "-step-1",
                "step-1.",
                "Step-1",
                "step/1",
                long_rev.as_str(),
            ];
            let bad_sessions = ["", "UPPER", "bad_under", "a/b", long_sess.as_str()];

            let bad_name = bad_names[ctx.rng.gen_range(0..bad_names.len() as u64) as usize];
            let bad_rev = bad_revs[ctx.rng.gen_range(0..bad_revs.len() as u64) as usize];
            let bad_sess = bad_sessions[ctx.rng.gen_range(0..bad_sessions.len() as u64) as usize];

            ctx.faults.record_fault(FaultKind::Drop);
            let r1 = client
                .create_rl_revision(
                    "valid-policy",
                    CreateRlRevisionRequest {
                        revision: bad_rev.to_owned(),
                        parent_revision: None,
                        artifact: RlRevisionArtifact {
                            uri: "s3://b/policies/u/r/anchor.safetensors".into(),
                            sha256: "0".repeat(64),
                        },
                        expected_state_digest: format!("xxh3_128:{}", "1".repeat(32)),
                    },
                )
                .await;
            ctx.check(
                "invalid_revision_rejected_preflight",
                matches!(r1, Err(ApiError::InvalidRequest { .. })),
                || format!("bad_rev={bad_rev:?} res={r1:?}"),
            );

            let r2 = client.get_rl_policy(bad_name).await;
            ctx.check(
                "invalid_policy_name_rejected_preflight",
                matches!(r2, Err(ApiError::InvalidRequest { .. })),
                || format!("bad_name={bad_name:?} res={r2:?}"),
            );

            let r3 = client.get_rl_session(bad_sess).await;
            ctx.check(
                "invalid_session_id_rejected_preflight",
                matches!(r3, Err(ApiError::InvalidRequest { .. })),
                || format!("bad_sess={bad_sess:?} res={r3:?}"),
            );

            ctx.clock.advance_ms(10);
            ctx
        },
    )
    .await;

    assert!(report.seeds_executed >= 1);
}

#[test]
fn sdk_dst_rl_revision_idempotency_and_conflict_retry() {
    let report = run_dst(
        "sdk_dst_rl_revision_idempotency_and_conflict_retry",
        SeedConfig::from_env(),
        |ctx| {
            // Non-tautological DST of real `basilica-sdk` production contracts:
            // - `BasilicaClient::classify_error_response` + `ApiError::{is_retryable, is_client_error, error_code}`
            // - `CreateRlRevisionRequest` camelCase wire serialization & idempotent manifest replay
            // - `RlRelayRequest` / `RotateRelayCredentialsRequest` Debug secret redaction
            // - F1 (never delete bucket artifact on lost-201 / 5xx / 400-already-exists) and
            //   F3 (bounded 409 conflict retry without re-uploading) driven strictly by classified `ApiError`.
            let secret_ak = format!("AKIA_{}", ctx.ids.next_uuid_string());
            let secret_sk = format!("SECRET_{}", ctx.ids.next_uuid_string());
            let relay_req = RlRelayRequest {
                mode: RlRelayMode::Byo,
                endpoint: Some("https://r2.example.com".to_owned()),
                bucket: Some("dst-bucket".to_owned()),
                region: Some("auto".to_owned()),
                base_prefix: Some("policies/".to_owned()),
                credentials_secret: None,
                access_key_id: Some(secret_ak.clone()),
                secret_access_key: Some(secret_sk.clone()),
            };
            let relay_dbg = format!("{relay_req:?}");
            ctx.check(
                "relay_request_debug_redacts_credentials",
                !relay_dbg.contains(&secret_ak)
                    && !relay_dbg.contains(&secret_sk)
                    && relay_dbg.contains("<redacted>"),
                || format!("credential leaked in Debug output: {relay_dbg}"),
            );
            let rot_req = RotateRelayCredentialsRequest {
                access_key_id: secret_ak.clone(),
                secret_access_key: secret_sk.clone(),
            };
            let rot_dbg = format!("{rot_req:?}");
            ctx.check(
                "rotate_credentials_debug_redacts_secrets",
                !rot_dbg.contains(&secret_ak)
                    && !rot_dbg.contains(&secret_sk)
                    && rot_dbg.contains("<redacted>"),
                || format!("rotate credential leaked in Debug output: {rot_dbg}"),
            );

            let mut bucket: BTreeSet<String> = BTreeSet::new();
            let mut chain: Vec<(String, Option<String>, String)> = Vec::new();
            let mut manifests: BTreeMap<String, String> = BTreeMap::new();
            let mut handle_parent: Option<String> = None;

            let steps = ctx.rng.gen_range(5..10) as u32;
            for step in 0..steps {
                let rev = format!("step-{step:04}");
                let is_anchor = step == 0 || handle_parent.is_none() || (step % 4 == 0);
                let parent = if is_anchor {
                    None
                } else {
                    handle_parent.clone()
                };
                let filename = if is_anchor {
                    "anchor.safetensors"
                } else {
                    "patch.pulsept"
                };
                let key = format!("policies/uid-1/{rev}/{filename}");
                let uri = format!("s3://customer-bucket/{key}");
                let req = CreateRlRevisionRequest {
                    revision: rev.clone(),
                    parent_revision: parent.clone(),
                    artifact: RlRevisionArtifact {
                        uri: uri.clone(),
                        sha256: format!("{step:064x}"),
                    },
                    expected_state_digest: format!("xxh3_128:{step:032x}"),
                };
                let wire_json = serde_json::to_string(&req).expect("serialize request");
                let wire_val: serde_json::Value =
                    serde_json::from_str(&wire_json).expect("parse wire json");
                let parent_wire_ok = if is_anchor {
                    wire_val.get("parentRevision").is_none()
                } else {
                    wire_val.get("parentRevision").and_then(|v| v.as_str()) == parent.as_deref()
                };
                ctx.check(
                    "revision_request_camel_case_wire_contract",
                    parent_wire_ok
                        && wire_val.get("expectedStateDigest").and_then(|v| v.as_str())
                            == Some(req.expected_state_digest.as_str())
                        && wire_val.get("parent_revision").is_none(),
                    || format!("bad wire shape for {rev}: {wire_json}"),
                );
                let decoded: CreateRlRevisionRequest =
                    serde_json::from_str(&wire_json).expect("roundtrip request");
                ctx.check(
                    "revision_request_wire_roundtrip",
                    decoded.revision == req.revision
                        && decoded.parent_revision == req.parent_revision
                        && decoded.artifact.uri == req.artifact.uri
                        && decoded.expected_state_digest == req.expected_state_digest,
                    || format!("roundtrip mismatch for {rev}"),
                );

                // Deterministic coverage of all 3 fault regimes on steps 0..3, then seeded mix:
                //   0 => F3 409 conflict retry (bounded, single upload, must commit)
                //   1 => F1 lost-201 / unsettled error after server commit (must NOT delete bucket)
                //   2 => Genuine pre-commit 400 refusal (must delete orphan bucket object)
                //   3 => Clean commit
                let scenario = match step {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => ctx.rng.gen_range(0..4),
                };

                // Upload artifact ONCE before registration.
                bucket.insert(key.clone());
                let uploads = 1u32;

                match scenario {
                    0 => {
                        // F3: bounded 409 conflict retries driven ONLY by `classify_error_response`.
                        // If `classify_error_response` maps 409 to Internal or BadRequest, `is_f3_conflict`
                        // is false, the loop stops immediately, and `f3_conflict_commits_without_reupload` FAILS.
                        let n_conflicts = ctx.rng.gen_range(1..4) as u32;
                        let mut conflict_retries = 0u32;
                        let mut committed = false;

                        for attempt in 0..=3u32 {
                            ctx.clock.advance_ms(25);
                            if attempt < n_conflicts {
                                ctx.faults.record_fault(FaultKind::Reorder);
                                let body = error_body(
                                    "BASILICA_API_CONFLICT",
                                    "concurrent publish detected: nothing was recorded; re-read the chain head and retry",
                                    false,
                                );
                                let err = BasilicaClient::classify_error_response(
                                    StatusCode::CONFLICT,
                                    &body,
                                );
                                ctx.check(
                                    "conflict_409_classification_contract",
                                    err.is_client_error()
                                        && !err.is_retryable()
                                        && err.error_code() == "BASILICA_API_CONFLICT",
                                    || format!("misclassified 409: {err:?}"),
                                );
                                if is_f3_conflict(&err) {
                                    conflict_retries += 1;
                                    continue;
                                }
                                if is_f1_refusal(&err) {
                                    bucket.remove(&key);
                                }
                                // Any non-F3 error MUST stop retrying immediately (no fall-through).
                                break;
                            } else {
                                if parent.is_none() {
                                    chain.clear();
                                }
                                chain.push((rev.clone(), parent.clone(), key.clone()));
                                manifests.insert(rev.clone(), wire_json.clone());
                                handle_parent = Some(rev.clone());
                                committed = true;
                                ctx.record_event(
                                    "f3_commit",
                                    format!("{rev} retries={conflict_retries} uploads={uploads}"),
                                );
                                break;
                            }
                        }

                        ctx.check(
                            "f3_conflict_commits_without_reupload",
                            committed
                                && conflict_retries == n_conflicts
                                && uploads == 1
                                && bucket.contains(&key),
                            || {
                                format!(
                                    "step={step} committed={committed} retries={conflict_retries} expected={n_conflicts} in_bucket={}",
                                    bucket.contains(&key)
                                )
                            },
                        );
                    }
                    1 => {
                        // F1: Server commits BEFORE client sees an unsettled error (504 / 503 / 500 / legacy 400 "already exists").
                        // Client applies `is_f1_refusal(&err)` UNCONDITIONALLY to `bucket.remove(&key)` with NO
                        // oracle guard and NO re-insert. Misclassifying 504/503/500 as BadRequest immediately
                        // deletes the committed artifact and FAILS `no_dangling_record_after_lost_201`.
                        ctx.faults
                            .record_fault(FaultKind::AmbiguousTimeoutAfterCommit);
                        ctx.clock.advance_ms(25);
                        if parent.is_none() {
                            chain.clear();
                        }
                        chain.push((rev.clone(), parent.clone(), key.clone()));
                        manifests.insert(rev.clone(), wire_json.clone());

                        let (status, code, msg, retryable, expect_client, expect_code) =
                            match ctx.rng.gen_range(0..4) {
                                0 => (
                                    StatusCode::GATEWAY_TIMEOUT,
                                    "BASILICA_API_TIMEOUT",
                                    "gateway timeout after commit",
                                    true,
                                    false,
                                    "BASILICA_API_INTERNAL_ERROR",
                                ),
                                1 => (
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    "BASILICA_API_SERVICE_UNAVAILABLE",
                                    "service temporarily unavailable after commit",
                                    true,
                                    false,
                                    "BASILICA_API_INTERNAL_ERROR",
                                ),
                                2 => (
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    "BASILICA_API_INTERNAL_ERROR",
                                    "internal proxy error after commit",
                                    false,
                                    false,
                                    "BASILICA_API_INTERNAL_ERROR",
                                ),
                                _ => (
                                    StatusCode::BAD_REQUEST,
                                    "BASILICA_API_BAD_REQUEST",
                                    "revision already exists",
                                    false,
                                    true,
                                    "BASILICA_API_BAD_REQUEST",
                                ),
                            };
                        let body = error_body(code, msg, retryable);
                        let err = BasilicaClient::classify_error_response(status, &body);
                        ctx.check(
                            "lost_201_error_classification_contract",
                            !err.is_retryable()
                                && err.is_client_error() == expect_client
                                && err.error_code() == expect_code
                                && ApiError::Timeout.is_retryable()
                                && !ApiError::Timeout.is_client_error()
                                && ApiError::ServiceUnavailable.is_retryable()
                                && !ApiError::ServiceUnavailable.is_client_error(),
                            || format!("status={status} misclassified as {err:?}"),
                        );

                        // Unconditional F1 rollback action — NO oracle guard, NO re-insert!
                        if is_f1_refusal(&err) {
                            bucket.remove(&key);
                        }

                        // P1 invariant IMMEDIATELY after lost 201 (before any replay).
                        let all_present = chain.iter().all(|(_, _, k)| bucket.contains(k));
                        ctx.check("no_dangling_record_after_lost_201", all_present, || {
                            format!(
                                "step={step} status={status} err={err:?} deleted committed key={key}"
                            )
                        });

                        // Idempotent replay (#3067): identical wire_json succeeds without duplicating chain;
                        // mutated manifest for same revision must be rejected with 400.
                        let replay_matches = manifests.get(&rev) == Some(&wire_json);
                        let mut mutated = req.clone();
                        mutated.expected_state_digest = format!("xxh3_128:{:032x}", step + 999);
                        let mutated_json =
                            serde_json::to_string(&mutated).expect("serialize mutated request");
                        let mismatch_err = BasilicaClient::classify_error_response(
                            StatusCode::BAD_REQUEST,
                            &error_body(
                                "BASILICA_API_BAD_REQUEST",
                                "revision already exists with different manifest",
                                false,
                            ),
                        );
                        ctx.check(
                            "idempotent_replay_accepts_same_manifest_rejects_mutated",
                            replay_matches
                                && manifests.get(&rev) != Some(&mutated_json)
                                && mismatch_err.is_client_error()
                                && !mismatch_err.is_retryable()
                                && !is_f1_refusal(&mismatch_err),
                            || format!("replay contract failed for {rev}: {mismatch_err:?}"),
                        );
                        handle_parent = Some(rev.clone());
                        ctx.record_event("f1_lost_201_replayed", format!("{rev} status={status}"));
                    }
                    2 => {
                        // Genuine pre-commit 400 refusal: server did NOT commit.
                        // Client MUST classify as BadRequest refusal and delete the orphan from bucket.
                        ctx.faults.record_fault(FaultKind::Drop);
                        ctx.clock.advance_ms(25);
                        let msg = if ctx.rng.gen_bool(0.5) {
                            "parentRevision mismatch (RevisionParentMismatch)"
                        } else {
                            "artifact.uri outside policy prefix (RevisionOutsidePrefix)"
                        };
                        let body = error_body("BASILICA_API_BAD_REQUEST", msg, false);
                        let err =
                            BasilicaClient::classify_error_response(StatusCode::BAD_REQUEST, &body);
                        ctx.check(
                            "refusal_400_classification_contract",
                            err.is_client_error()
                                && !err.is_retryable()
                                && err.error_code() == "BASILICA_API_BAD_REQUEST",
                            || format!("misclassified 400 refusal: {err:?}"),
                        );

                        // Unconditional F1 rollback action — NO oracle guard, NO re-insert!
                        if is_f1_refusal(&err) {
                            bucket.remove(&key);
                        }

                        ctx.check(
                            "orphan_deleted_on_400_refusal",
                            !bucket.contains(&key) && !manifests.contains_key(&rev),
                            || format!("step={step} failed to delete orphan {key} for err={err:?}"),
                        );
                        ctx.record_event("f1_refusal_cleaned", rev.clone());
                    }
                    _ => {
                        // Clean commit without faults.
                        ctx.clock.advance_ms(25);
                        if parent.is_none() {
                            chain.clear();
                        }
                        chain.push((rev.clone(), parent.clone(), key.clone()));
                        manifests.insert(rev.clone(), wire_json.clone());
                        handle_parent = Some(rev.clone());
                        ctx.record_event("clean_commit", rev.clone());
                    }
                }

                // P1 invariant after every step: NO recorded revision may ever lose its bucket artifact.
                let all_present = chain.iter().all(|(_, _, k)| bucket.contains(k));
                ctx.check("no_dangling_record", all_present, || {
                    format!("step={step} chain={chain:?} bucket={bucket:?}")
                });

                // P2 invariant: chain stays linear and every patch extends the previous entry.
                let linear = chain
                    .windows(2)
                    .all(|w| w[1].1.as_deref() == Some(w[0].0.as_str()));
                ctx.check("chain_linear", linear, || format!("chain={chain:?}"));
            }
        },
    );

    assert!(report.seeds_executed >= 1);
}
