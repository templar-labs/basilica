//! Session tests against an in-process fake: one axum server plays both the
//! API's token endpoint and the exec-agent's `/v1/ws`, speaking the
//! protocol types from `basilica_protocol::sandbox::wire`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::ws::{CloseFrame, Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use basilica_protocol::sandbox::wire::{
    select_subprotocol, DirEntry, Event, EventKind, Exited, FileKind, FileStat, Op, Request,
    MAX_CONCURRENT_OPS, SUBPROTOCOL,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::mpsc;

use super::*;
use crate::sandbox::SandboxToken;
use crate::ClientBuilder;

const ID: &str = "sb-0123456789abcdef";
const DOMAIN: &str = "sandbox.test";

/// What the fake recorded about one WebSocket upgrade request.
#[derive(Debug, Clone)]
struct Upgrade {
    uri: String,
    host: Option<String>,
    protocols: Option<String>,
    authorization: Option<String>,
}

/// How the fake answers `reauth`.
const REAUTH_ACCEPT: u8 = 0;
/// Like a server that predates `reauth`: `bad_request`.
const REAUTH_UNSUPPORTED: u8 = 1;
const REAUTH_REJECT: u8 = 2;

#[derive(Default)]
struct Fake {
    host_override: Mutex<Option<String>>,
    token_ttl_seconds: AtomicU64,
    tokens_issued: AtomicU64,
    /// Expiry of every token the fake API issued.
    token_expiry: Mutex<HashMap<String, chrono::DateTime<Utc>>>,
    reject_tokens: AtomicBool,
    /// Off (the default), the fake knows only `basilica.sandbox.v1`, like a
    /// server built before the Templar name; on, it also knows
    /// `tplr.sandbox.v1` and selects it when offered, like a current server.
    knows_tplr_subprotocol: AtomicBool,
    /// The subprotocol the fake selected, per upgrade.
    selected: Mutex<Vec<&'static str>>,
    reauth_mode: AtomicU8,
    /// Tokens presented in `reauth` ops.
    reauth_tokens: Mutex<Vec<String>>,
    /// When non-zero, the fake closes a connection with 4001 this many ms
    /// after its token's expiry, like the real server (with a shorter grace).
    expiry_grace_ms: AtomicU64,
    expiry_closes: AtomicUsize,
    upgrades: Mutex<Vec<Upgrade>>,
    ops_seen: Mutex<Vec<Op>>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    files: Mutex<HashMap<String, Vec<u8>>>,
}

impl Fake {
    /// When a connection resting on `token` must close, if expiry is
    /// enforced.
    fn close_deadline(&self, token: &str) -> Option<tokio::time::Instant> {
        let grace = self.expiry_grace_ms.load(Ordering::SeqCst);
        if grace == 0 {
            return None;
        }
        let expires_at = *self.token_expiry.lock().unwrap().get(token)?;
        let left = (expires_at - Utc::now()).to_std().unwrap_or(Duration::ZERO);
        Some(tokio::time::Instant::now() + left + Duration::from_millis(grace))
    }

    fn host(&self) -> String {
        self.host_override
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| format!("{ID}.{DOMAIN}"))
    }
}

async fn token_endpoint(State(fake): State<Arc<Fake>>, Path(id): Path<String>) -> Response {
    assert_eq!(id, ID);
    let n = fake.tokens_issued.fetch_add(1, Ordering::SeqCst) + 1;
    let ttl = match fake.token_ttl_seconds.load(Ordering::SeqCst) {
        0 => 900,
        ttl => ttl as i64,
    };
    let token = format!("tok-{n}");
    let expires_at = Utc::now() + chrono::Duration::seconds(ttl);
    fake.token_expiry
        .lock()
        .unwrap()
        .insert(token.clone(), expires_at);
    Json(json!({
        "token": token,
        "expires_at": expires_at,
        "host": fake.host(),
    }))
    .into_response()
}

async fn ws_endpoint(
    State(fake): State<Arc<Fake>>,
    uri: Uri,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let upgrade = Upgrade {
        uri: uri.to_string(),
        host: header("host"),
        protocols: header("sec-websocket-protocol"),
        authorization: header("authorization"),
    };
    fake.upgrades.lock().unwrap().push(upgrade.clone());
    let bearer_ok = upgrade
        .protocols
        .as_deref()
        .is_some_and(|p| p.split(',').any(|e| e.trim().starts_with("bearer.tok-")));
    if fake.reject_tokens.load(Ordering::SeqCst) || !bearer_ok {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let token = upgrade
        .protocols
        .as_deref()
        .and_then(|p| p.split(',').find_map(|e| e.trim().strip_prefix("bearer.")))
        .unwrap_or_default()
        .to_string();
    let selected = if fake.knows_tplr_subprotocol.load(Ordering::SeqCst) {
        select_subprotocol(upgrade.protocols.as_deref()).unwrap_or(SUBPROTOCOL)
    } else {
        SUBPROTOCOL
    };
    fake.selected.lock().unwrap().push(selected);
    ws.protocols([selected])
        .on_upgrade(move |socket| agent(socket, fake, token))
}

fn b64(data: &[u8]) -> String {
    BASE64.encode(data)
}

fn exited(code: i32) -> EventKind {
    EventKind::Exited(Exited {
        code: Some(code),
        signal: None,
        timed_out: false,
        truncated: false,
        duration_ms: 1,
    })
}

/// The fake exec-agent. Commands it understands:
/// - `echo ARGS...`: stdout `ARGS\n` (one event per arg), stderr `warn`, exit 0.
/// - `sleep MS OUT CODE`: after MS, stdout OUT, exit CODE.
/// - `cat`: echoes stdin to stdout until eof, then exits 0.
/// - `missing`: `error not_found`.
/// - `drop4001`: closes the connection with code 4001.
/// - shell `exit N`: stderr `boom`, exit N.
///
/// `reauth` is answered per [`Fake::reauth_mode`]; an accepted one moves the
/// connection's close deadline (when expiry is enforced).
async fn agent(socket: WebSocket, fake: Arc<Fake>, token: String) {
    let (mut sink, mut stream) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<WsMessage>();
    let writer = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            let close = matches!(msg, WsMessage::Close(_));
            if sink.send(msg).await.is_err() || close {
                break;
            }
        }
    });
    let send = {
        let out_tx = out_tx.clone();
        move |id: &str, event: EventKind| {
            let text = serde_json::to_string(&Event::new(id, event)).unwrap();
            let _ = out_tx.send(WsMessage::text(text));
        }
    };
    let mut stdin_routes: HashMap<String, mpsc::UnboundedSender<(Vec<u8>, bool)>> = HashMap::new();
    let mut deadline = fake.close_deadline(&token);

    loop {
        let msg = tokio::select! {
            msg = stream.next() => match msg {
                Some(Ok(msg)) => msg,
                _ => break,
            },
            _ = async {
                match deadline {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            } => {
                fake.expiry_closes.fetch_add(1, Ordering::SeqCst);
                let _ = out_tx.send(WsMessage::Close(Some(CloseFrame {
                    code: CLOSE_TOKEN_EXPIRED,
                    reason: "token expired".into(),
                })));
                break;
            }
        };
        let WsMessage::Text(text) = msg else { continue };
        let request: Request = serde_json::from_str(text.as_str()).unwrap();
        fake.ops_seen.lock().unwrap().push(request.op.clone());
        let id = request.id;
        match request.op {
            Op::Exec(exec) => {
                let now = fake.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                fake.max_in_flight.fetch_max(now, Ordering::SeqCst);
                if now > MAX_CONCURRENT_OPS {
                    fake.in_flight.fetch_sub(1, Ordering::SeqCst);
                    send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::TooManyOps,
                            message: "too many ops".into(),
                        },
                    );
                    continue;
                }
                let cmd = exec.cmd.clone().unwrap_or_default();
                let fake2 = Arc::clone(&fake);
                let send2 = send.clone();
                let done = move || {
                    fake2.in_flight.fetch_sub(1, Ordering::SeqCst);
                };
                if let Some(shell) = exec.shell {
                    let code: i32 = shell.trim_start_matches("exit ").parse().unwrap();
                    send(&id, EventKind::Started { pid: 7 });
                    send(&id, EventKind::Stderr { data: b64(b"boom") });
                    done();
                    send(&id, exited(code));
                    continue;
                }
                match cmd[0].as_str() {
                    "echo" => {
                        send(&id, EventKind::Started { pid: 42 });
                        let args = &cmd[1..];
                        for (i, arg) in args.iter().enumerate() {
                            let sep = if i + 1 == args.len() { "\n" } else { " " };
                            send(
                                &id,
                                EventKind::Stdout {
                                    data: b64(format!("{arg}{sep}").as_bytes()),
                                },
                            );
                        }
                        send(&id, EventKind::Stderr { data: b64(b"warn") });
                        done();
                        send(&id, exited(0));
                    }
                    "sleep" => {
                        let ms: u64 = cmd[1].parse().unwrap();
                        let out = cmd[2].clone();
                        let code: i32 = cmd[3].parse().unwrap();
                        tokio::spawn(async move {
                            send2(&id, EventKind::Started { pid: 9 });
                            tokio::time::sleep(Duration::from_millis(ms)).await;
                            send2(
                                &id,
                                EventKind::Stdout {
                                    data: b64(out.as_bytes()),
                                },
                            );
                            done();
                            send2(&id, exited(code));
                        });
                    }
                    "cat" => {
                        let (tx, mut rx) = mpsc::unbounded_channel::<(Vec<u8>, bool)>();
                        stdin_routes.insert(id.clone(), tx);
                        tokio::spawn(async move {
                            send2(&id, EventKind::Started { pid: 11 });
                            while let Some((data, eof)) = rx.recv().await {
                                if !data.is_empty() {
                                    send2(&id, EventKind::Stdout { data: b64(&data) });
                                }
                                if eof {
                                    break;
                                }
                            }
                            done();
                            send2(&id, exited(0));
                        });
                    }
                    "missing" => {
                        done();
                        send(
                            &id,
                            EventKind::Error {
                                code: WireErrorCode::NotFound,
                                message: "no such command".into(),
                            },
                        );
                    }
                    "drop4001" => {
                        done();
                        let _ = out_tx.send(WsMessage::Close(Some(CloseFrame {
                            code: CLOSE_TOKEN_EXPIRED,
                            reason: "token expired".into(),
                        })));
                        break;
                    }
                    other => panic!("fake agent: unknown command {other}"),
                }
            }
            Op::Stdin(stdin) => {
                let data = BASE64.decode(stdin.data).unwrap();
                match stdin_routes.get(&stdin.target) {
                    Some(tx) => {
                        let _ = tx.send((data, stdin.eof == Some(true)));
                        send(&id, EventKind::Ok {});
                    }
                    None => send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::NotFound,
                            message: "no such exec".into(),
                        },
                    ),
                }
            }
            Op::Signal(_) | Op::Cancel(_) => send(&id, EventKind::Ok {}),
            Op::ReadFile(read) => {
                let files = fake.files.lock().unwrap();
                let Some(content) = files.get(&read.path) else {
                    send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::NotFound,
                            message: read.path.clone(),
                        },
                    );
                    continue;
                };
                let start = (read.offset.unwrap_or(0) as usize).min(content.len());
                let end = read
                    .length
                    .map_or(content.len(), |l| (start + l as usize).min(content.len()));
                // Several small `file` events per answer, like a streaming agent.
                let slice = &content[start..end];
                let mut chunks: Vec<&[u8]> = slice.chunks(3).collect();
                if chunks.is_empty() {
                    chunks.push(&[]);
                }
                let last = chunks.len() - 1;
                for (i, chunk) in chunks.into_iter().enumerate() {
                    send(
                        &id,
                        EventKind::File {
                            data: b64(chunk),
                            eof: i == last,
                        },
                    );
                }
            }
            Op::WriteFile(write) => {
                let data = BASE64.decode(write.data).unwrap();
                let mut files = fake.files.lock().unwrap();
                let entry = files.entry(write.path).or_default();
                if write.append != Some(true) {
                    entry.clear();
                }
                entry.extend(data);
                send(&id, EventKind::Ok {});
            }
            Op::Stat(stat) => {
                let size = fake.files.lock().unwrap().get(&stat.path).map(Vec::len);
                match size {
                    Some(size) => send(
                        &id,
                        EventKind::Stat(FileStat {
                            kind: FileKind::File,
                            size: size as u64,
                            mode: 0o100644,
                            mtime: 1_700_000_000,
                        }),
                    ),
                    None => send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::NotFound,
                            message: stat.path,
                        },
                    ),
                }
            }
            Op::ListDir(_) => {
                let mut names: Vec<String> = fake.files.lock().unwrap().keys().cloned().collect();
                names.sort();
                let entries = names
                    .into_iter()
                    .map(|name| DirEntry {
                        name,
                        kind: FileKind::File,
                        size: 0,
                        mode: 0o100644,
                        mtime: 1,
                    })
                    .collect();
                send(&id, EventKind::Dir { entries });
            }
            Op::Mkdir(_) | Op::Remove(_) | Op::Rename(_) => send(&id, EventKind::Ok {}),
            Op::Transfer(_) => {
                send(&id, EventKind::TransferProgress { bytes: 5 });
                send(&id, EventKind::TransferProgress { bytes: 10 });
                send(&id, EventKind::Ok {});
            }
            Op::Reauth(reauth) => {
                if let Err(e) = reauth.validate() {
                    send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::BadRequest,
                            message: e.to_string(),
                        },
                    );
                    continue;
                }
                fake.reauth_tokens
                    .lock()
                    .unwrap()
                    .push(reauth.token.clone());
                let known = fake
                    .token_expiry
                    .lock()
                    .unwrap()
                    .contains_key(&reauth.token);
                match fake.reauth_mode.load(Ordering::SeqCst) {
                    REAUTH_ACCEPT if known => {
                        if let (Some(current), Some(renewed)) =
                            (deadline, fake.close_deadline(&reauth.token))
                        {
                            deadline = Some(current.max(renewed));
                        }
                        send(&id, EventKind::Ok {});
                    }
                    REAUTH_UNSUPPORTED => send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::BadRequest,
                            message: "invalid request: unknown variant `reauth`".into(),
                        },
                    ),
                    _ => send(
                        &id,
                        EventKind::Error {
                            code: WireErrorCode::Unauthorized,
                            message: "reauth token rejected".into(),
                        },
                    ),
                }
            }
            Op::Ping {} => {
                // An event type this client does not know comes first and
                // must be ignored.
                let _ = out_tx.send(WsMessage::text(format!(
                    r#"{{"id":"{id}","event":{{"type":"future_event","x":1}}}}"#
                )));
                send(
                    &id,
                    EventKind::Pong {
                        server_time: 1_700_000_000_000,
                    },
                );
            }
        }
    }
    drop(out_tx);
    let _ = writer.await;
}

async fn presign_endpoint(Path(id): Path<String>, Json(body): Json<serde_json::Value>) -> Response {
    assert_eq!(id, ID);
    assert!(body["key"].as_str().is_some());
    Json(json!({
        "url": "https://objects.test/o?sig=1",
        "method": if body["direction"] == "upload" { "PUT" } else { "GET" },
        "headers": {},
        "expires_at": Utc::now() + chrono::Duration::seconds(300),
    }))
    .into_response()
}

struct Harness {
    fake: Arc<Fake>,
    addr: SocketAddr,
    client: Arc<TemplarClient>,
}

async fn harness() -> Harness {
    let fake = Arc::new(Fake::default());
    let app = Router::new()
        .route("/v1/sandboxes/{id}/token", post(token_endpoint))
        .route("/v1/sandboxes/{id}/presign", post(presign_endpoint))
        .route("/v1/ws", get(ws_endpoint))
        .with_state(Arc::clone(&fake));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = ClientBuilder::default()
        .base_url(format!("http://{addr}"))
        .with_api_key("basilica_test")
        .build()
        .unwrap();
    Harness {
        fake,
        addr,
        client: Arc::new(client),
    }
}

impl Harness {
    fn options(&self) -> SessionOptions {
        SessionOptions::new(DOMAIN)
            .unwrap()
            .insecure_loopback_endpoint(self.addr)
            .unwrap()
    }

    async fn session(&self) -> SandboxSession {
        SandboxSession::connect(Arc::clone(&self.client), ID, self.options())
            .await
            .unwrap()
    }

    fn upgrades(&self) -> Vec<Upgrade> {
        self.fake.upgrades.lock().unwrap().clone()
    }
}

fn argv(args: &[&str]) -> ExecOp {
    ExecOp {
        cmd: Some(args.iter().map(|s| s.to_string()).collect()),
        ..Default::default()
    }
}

#[tokio::test]
async fn streaming_exec_yields_events_in_order() {
    let h = harness().await;
    let session = h.session().await;
    let mut exec = session
        .exec(argv(&["echo", "hello", "world"]))
        .await
        .unwrap();
    let mut events = Vec::new();
    while let Some(event) = exec.next_event().await.unwrap() {
        events.push(event);
    }
    assert_eq!(
        events,
        vec![
            ExecEvent::Started { pid: 42 },
            ExecEvent::Stdout(b"hello ".to_vec()),
            ExecEvent::Stdout(b"world\n".to_vec()),
            ExecEvent::Stderr(b"warn".to_vec()),
            ExecEvent::Exited(Exited {
                code: Some(0),
                signal: None,
                timed_out: false,
                truncated: false,
                duration_ms: 1,
            }),
        ]
    );
    assert!(exec.next_event().await.unwrap().is_none());

    let out = session
        .run(ExecOp {
            shell: Some("exit 3".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(out.exit_code(), Some(3));
    assert_eq!(out.stderr, b"boom");
    assert!(!out.success());

    let err = session.run_command(["missing"]).await.unwrap_err();
    assert_eq!(err.op_code(), Some(WireErrorCode::NotFound), "{err}");
}

#[tokio::test]
async fn concurrent_ops_are_routed_by_id() {
    let h = harness().await;
    let session = h.session().await;
    let slow = session.run_command(["sleep", "300", "slow", "1"]);
    let fast = session.run_command(["sleep", "10", "fast", "2"]);
    let file = async {
        session
            .write_file("/w/a.txt", b"abcdefgh", Some(0o600))
            .await?;
        session.read_file("/w/a.txt").await
    };
    let (slow, fast, file) = tokio::join!(slow, fast, file);
    let (slow, fast) = (slow.unwrap(), fast.unwrap());
    assert_eq!(
        (slow.stdout.as_slice(), slow.exit_code()),
        (&b"slow"[..], Some(1))
    );
    assert_eq!(
        (fast.stdout.as_slice(), fast.exit_code()),
        (&b"fast"[..], Some(2))
    );
    assert_eq!(file.unwrap(), b"abcdefgh");
    assert_eq!(h.upgrades().len(), 1, "one connection carries all ops");
}

#[tokio::test]
async fn the_client_keeps_at_most_sixteen_ops_in_flight() {
    let h = harness().await;
    let session = h.session().await;
    let runs = (0..40).map(|i| {
        let session = session.clone();
        async move {
            session
                .run_command(["sleep", "20", &i.to_string(), "0"])
                .await
        }
    });
    let results = futures_util::future::join_all(runs).await;
    for (i, result) in results.into_iter().enumerate() {
        assert_eq!(result.unwrap().stdout, i.to_string().as_bytes());
    }
    let max = h.fake.max_in_flight.load(Ordering::SeqCst);
    assert!(max <= MAX_CONCURRENT_OPS, "{max} ops in flight");
    assert!(max > 1, "ops ran concurrently");
}

#[tokio::test]
async fn stdin_signal_and_cancel_target_the_exec() {
    let h = harness().await;
    let session = h.session().await;
    let mut exec = session
        .exec(ExecOp {
            cmd: Some(vec!["cat".into()]),
            stdin: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        exec.next_event().await.unwrap(),
        Some(ExecEvent::Started { pid: 11 })
    );
    exec.write_stdin(b"ping\n").await.unwrap();
    assert_eq!(
        exec.next_event().await.unwrap(),
        Some(ExecEvent::Stdout(b"ping\n".to_vec()))
    );
    exec.signal(Signal::Int).await.unwrap();
    // The controller works from another task while this one reads events.
    let controller = exec.controller();
    let feeder = tokio::spawn(async move {
        controller.write_stdin(b"more").await?;
        controller.close_stdin().await
    });
    let out = exec.wait().await.unwrap();
    feeder.await.unwrap().unwrap();
    assert_eq!(out.stdout, b"more");
    assert!(out.success());

    let ops = h.fake.ops_seen.lock().unwrap().clone();
    let exec_id = "1";
    assert!(ops.iter().any(|op| matches!(op,
        Op::Signal(s) if s.target == exec_id && s.signal == Signal::Int)));
    assert!(ops.iter().any(|op| matches!(op,
        Op::Stdin(s) if s.target == exec_id && s.eof == Some(true))));
}

#[tokio::test]
async fn dropping_an_unfinished_exec_cancels_it() {
    let h = harness().await;
    let session = h.session().await;
    let exec = session
        .exec(ExecOp {
            cmd: Some(vec!["cat".into()]),
            stdin: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    let target = exec.id().to_string();
    drop(exec);
    session.ping().await.unwrap();
    let ops = h.fake.ops_seen.lock().unwrap().clone();
    assert!(
        ops.iter()
            .any(|op| matches!(op, Op::Cancel(c) if c.target == target)),
        "{ops:?}"
    );
}

#[tokio::test]
async fn file_ops_and_unknown_events_are_handled() {
    let h = harness().await;
    let session = h.session().await;
    session.write_file("/w/empty", b"", None).await.unwrap();
    assert_eq!(session.read_file("/w/empty").await.unwrap(), b"");
    session
        .write_file("/w/x", b"0123456789", None)
        .await
        .unwrap();
    session.append_file("/w/x", b"ab").await.unwrap();
    assert_eq!(session.read_file_range("/w/x", 8, 3).await.unwrap(), b"89a");
    assert_eq!(session.stat("/w/x").await.unwrap().size, 12);
    let names: Vec<String> = session
        .list_dir("/w")
        .await
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert_eq!(names, ["/w/empty", "/w/x"]);
    session.mkdir("/w/d", true).await.unwrap();
    session.rename("/w/x", "/w/y").await.unwrap();
    session.remove("/w/d", true).await.unwrap();
    let err = session.read_file("/nope").await.unwrap_err();
    assert_eq!(err.op_code(), Some(WireErrorCode::NotFound));
    // The fake sends an unknown event type before every pong.
    assert_eq!(session.ping().await.unwrap(), 1_700_000_000_000);
}

#[tokio::test]
async fn transfers_presign_through_the_api_then_run_on_the_agent() {
    let h = harness().await;
    let session = h.session().await;
    session
        .write_file("/w/out.bin", b"0123456789", None)
        .await
        .unwrap();
    assert_eq!(
        session
            .upload_to_object_store("/w/out.bin", "runs/1/out.bin")
            .await
            .unwrap(),
        10
    );
    assert_eq!(
        session
            .download_from_object_store("runs/1/in.bin", "/w/in.bin")
            .await
            .unwrap(),
        10
    );
    let ops = h.fake.ops_seen.lock().unwrap().clone();
    let transfers: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            Op::Transfer(t) => Some((t.direction, t.method.clone(), t.url.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        transfers,
        vec![
            (
                TransferDirection::Upload,
                "PUT".to_string(),
                "https://objects.test/o?sig=1".to_string()
            ),
            (
                TransferDirection::Download,
                "GET".to_string(),
                "https://objects.test/o?sig=1".to_string()
            ),
        ]
    );
}

#[tokio::test]
async fn close_4001_fails_in_flight_ops_and_the_next_op_reconnects_with_a_new_token() {
    let h = harness().await;
    let session = h.session().await;
    let in_flight = session
        .exec(ExecOp {
            cmd: Some(vec!["cat".into()]),
            stdin: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    let err = session.run_command(["drop4001"]).await.unwrap_err();
    match &err {
        SandboxError::Disconnected(info) => assert!(info.is_token_expired(), "{info}"),
        other => panic!("unexpected {other:?}"),
    }
    let err = in_flight.wait().await.unwrap_err();
    assert!(
        matches!(err, SandboxError::Disconnected(ref i) if i.is_token_expired()),
        "{err}"
    );

    let out = session.run_command(["echo", "again"]).await.unwrap();
    assert_eq!(out.stdout, b"again\n");
    assert_eq!(session.connections_opened(), 2);
    assert_eq!(h.fake.tokens_issued.load(Ordering::SeqCst), 2);
    let upgrades = h.upgrades();
    assert_eq!(
        upgrades[1].protocols.as_deref(),
        Some("tplr.sandbox.v1, basilica.sandbox.v1, bearer.tok-2")
    );
}

#[tokio::test]
async fn without_reauth_tokens_are_refreshed_on_a_new_connection_and_old_ops_finish() {
    let h = harness().await;
    h.fake
        .reauth_mode
        .store(REAUTH_UNSUPPORTED, Ordering::SeqCst);
    h.fake.token_ttl_seconds.store(3, Ordering::SeqCst);
    // A 2.5 s margin on a 3 s token: refreshed halfway, at about 1.5 s.
    let options = h
        .options()
        .refresh_margin(Duration::from_millis(2_500))
        .keepalive_interval(Duration::from_millis(200));
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, options)
        .await
        .unwrap();
    // Started on the first connection; must survive the switch.
    let long = session
        .exec(argv(&["sleep", "2500", "done", "0"]))
        .await
        .unwrap();
    assert_eq!(session.connections_opened(), 1);
    tokio::time::sleep(Duration::from_millis(2_000)).await;
    assert!(
        session.connections_opened() >= 2,
        "refreshed before expiry ({} connections)",
        session.connections_opened()
    );
    assert!(h.fake.tokens_issued.load(Ordering::SeqCst) >= 2);
    let out = long.wait().await.unwrap();
    assert_eq!(out.stdout, b"done");
    session.ping().await.unwrap();
    // It tried in band first, once: the server's answer is remembered.
    assert_eq!(h.fake.reauth_tokens.lock().unwrap().len(), 1);
    assert_eq!(session.reauthentications(), 0);
}

#[tokio::test]
async fn a_new_client_works_with_a_server_that_knows_only_the_original_name() {
    // The fake's default: it selects `basilica.sandbox.v1` from the offer.
    let h = harness().await;
    let session = h.session().await;
    session.ping().await.unwrap();
    assert_eq!(
        h.upgrades()[0].protocols.as_deref(),
        Some("tplr.sandbox.v1, basilica.sandbox.v1, bearer.tok-1")
    );
    assert_eq!(*h.fake.selected.lock().unwrap(), ["basilica.sandbox.v1"]);
}

#[tokio::test]
async fn a_new_client_works_with_a_server_that_selects_the_tplr_name() {
    let h = harness().await;
    h.fake.knows_tplr_subprotocol.store(true, Ordering::SeqCst);
    let session = h.session().await;
    session.ping().await.unwrap();
    let out = session.run_command(["echo", "hi"]).await.unwrap();
    assert_eq!(out.stdout, b"hi\n");
    assert_eq!(*h.fake.selected.lock().unwrap(), ["tplr.sandbox.v1"]);
}

#[tokio::test]
async fn the_token_never_appears_in_the_url_and_travels_as_a_subprotocol() {
    let h = harness().await;
    let session = h.session().await;
    session.ping().await.unwrap();
    let upgrades = h.upgrades();
    assert_eq!(upgrades.len(), 1);
    let upgrade = &upgrades[0];
    assert_eq!(upgrade.uri, "/v1/ws");
    assert!(!upgrade.uri.contains("tok-"));
    assert_eq!(
        upgrade.protocols.as_deref(),
        Some("tplr.sandbox.v1, basilica.sandbox.v1, bearer.tok-1")
    );
    assert_eq!(upgrade.authorization, None);
    assert_eq!(upgrade.host.as_deref(), Some(&*format!("{ID}.{DOMAIN}")));
}

#[tokio::test]
async fn a_foreign_host_is_refused_before_any_credential_is_sent() {
    for foreign in [
        format!("{ID}.evil.test"),
        format!("{ID}.{DOMAIN}.evil.test"),
        format!("sb-ffffffffffffffff.{DOMAIN}"),
        format!("{ID}.{DOMAIN}:8443"),
    ] {
        let h = harness().await;
        *h.fake.host_override.lock().unwrap() = Some(foreign.clone());
        let err = SandboxSession::connect(Arc::clone(&h.client), ID, h.options())
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                SandboxError::Host(SandboxHostError::UntrustedHost { .. })
            ),
            "{foreign}: {err}"
        );
        assert!(
            h.upgrades().is_empty(),
            "{foreign}: no connection attempted"
        );
    }
}

#[tokio::test]
async fn a_rejected_token_is_unauthorized() {
    let h = harness().await;
    h.fake.reject_tokens.store(true, Ordering::SeqCst);
    let err = SandboxSession::connect(Arc::clone(&h.client), ID, h.options())
        .await
        .unwrap_err();
    assert!(
        matches!(err, SandboxError::Unauthorized { status: 401 }),
        "{err}"
    );
}

#[tokio::test]
async fn a_fixed_grant_connects_and_reports_expiry() {
    let h = harness().await;
    let grant = TokenGrant {
        token: SandboxToken::new(
            "tok-fixed".into(),
            Utc::now() + chrono::Duration::seconds(300),
        ),
        host: format!("{ID}.{DOMAIN}"),
    };
    let session = SandboxSession::connect_with_grant(grant, ID, h.options(), None)
        .await
        .unwrap();
    session.ping().await.unwrap();
    assert_eq!(h.fake.tokens_issued.load(Ordering::SeqCst), 0);
    assert!(matches!(
        session.refresh_token().await,
        Err(SandboxError::TokenExpired)
    ));
    assert!(matches!(
        session.upload_to_object_store("/a", "b").await,
        Err(SandboxError::InvalidArgument(_)) | Err(SandboxError::Op { .. })
    ));

    let expired = TokenGrant {
        token: SandboxToken::new("tok-old".into(), Utc::now()),
        host: format!("{ID}.{DOMAIN}"),
    };
    assert!(matches!(
        SandboxSession::connect_with_grant(expired, ID, h.options(), None).await,
        Err(SandboxError::TokenExpired)
    ));
}

#[tokio::test]
async fn close_ends_the_session() {
    let h = harness().await;
    let session = h.session().await;
    session.close().await;
    assert!(matches!(session.ping().await, Err(SandboxError::Closed)));
}

#[test]
fn plain_ws_is_only_allowed_to_loopback() {
    let options = SessionOptions::new(DOMAIN).unwrap();
    assert!(options
        .clone()
        .insecure_loopback_endpoint("127.0.0.1:1".parse().unwrap())
        .is_ok());
    assert!(options
        .insecure_loopback_endpoint("10.0.0.1:443".parse().unwrap())
        .is_err());
    assert!(SessionOptions::new("https://sandbox.test").is_err());
}

#[tokio::test]
async fn a_malformed_exec_is_refused_before_sending() {
    let h = harness().await;
    let session = h.session().await;
    let err = session
        .exec(ExecOp {
            cmd: Some(vec!["a".into()]),
            shell: Some("a".into()),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(matches!(err, SandboxError::InvalidArgument(_)), "{err}");
    assert!(h.fake.ops_seen.lock().unwrap().is_empty());
}

fn exec_timeouts_seen(h: &Harness) -> Vec<Option<u32>> {
    h.fake
        .ops_seen
        .lock()
        .unwrap()
        .iter()
        .filter_map(|op| match op {
            Op::Exec(exec) => Some(exec.timeout_s),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_token_shorter_than_the_refresh_margin_does_not_spin() {
    let h = harness().await;
    // Token TTL shorter than the default 60 s refresh margin.
    h.fake.token_ttl_seconds.store(30, Ordering::SeqCst);
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, h.options())
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1_000)).await;
    let issued = h.fake.tokens_issued.load(Ordering::SeqCst);
    assert!(issued < 5, "hot refresh loop: {issued} tokens in 1 s");
    // Refreshed halfway through the token's life, not before.
    assert_eq!(issued, 1);
    assert_eq!(session.connections_opened(), 1);
}

#[tokio::test]
async fn a_very_short_token_is_refreshed_halfway_and_at_most_once_a_second() {
    let h = harness().await;
    h.fake.token_ttl_seconds.store(2, Ordering::SeqCst);
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, h.options())
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(2_600)).await;
    let issued = h.fake.tokens_issued.load(Ordering::SeqCst);
    // Each 2 s token is replaced after about 1 s: two or three refreshes,
    // never a burst.
    assert!((2..=4).contains(&issued), "{issued} tokens in 2.6 s");
    session.ping().await.unwrap();
}

#[tokio::test]
async fn on_a_fixed_token_an_exec_timeout_longer_than_a_connection_fails_before_sending() {
    let h = harness().await;
    let grant = TokenGrant {
        token: SandboxToken::new(
            "tok-fixed".into(),
            Utc::now() + chrono::Duration::seconds(900),
        ),
        host: format!("{ID}.{DOMAIN}"),
    };
    let session = SandboxSession::connect_with_grant(grant, ID, h.options(), None)
        .await
        .unwrap();
    let err = session
        .exec(ExecOp {
            timeout_s: Some(MAX_EXEC_TIMEOUT_SECONDS + 1),
            ..argv(&["echo", "x"])
        })
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            SandboxError::ExecTimeoutTooLong {
                requested_s,
                max_s: MAX_EXEC_TIMEOUT_SECONDS,
            } if requested_s == MAX_EXEC_TIMEOUT_SECONDS + 1
        ),
        "{err}"
    );
    assert!(err.to_string().contains("detached"), "{err}");
    assert!(exec_timeouts_seen(&h).is_empty());
    assert_eq!(session.connections_opened(), 1);
}

#[tokio::test]
async fn exec_timeouts_are_shortened_to_the_time_left_on_the_connection() {
    let h = harness().await;
    // A caller-supplied token cannot be refreshed: its connection has about
    // 100 s + 60 s grace left.
    let grant = TokenGrant {
        token: SandboxToken::new(
            "tok-fixed".into(),
            Utc::now() + chrono::Duration::seconds(100),
        ),
        host: format!("{ID}.{DOMAIN}"),
    };
    let session = SandboxSession::connect_with_grant(grant, ID, h.options(), None)
        .await
        .unwrap();

    let short = session
        .exec(ExecOp {
            timeout_s: Some(30),
            ..argv(&["echo", "a"])
        })
        .await
        .unwrap();
    assert_eq!(short.timeout_s(), 30);
    short.wait().await.unwrap();

    let long = session
        .exec(ExecOp {
            timeout_s: Some(600),
            ..argv(&["echo", "b"])
        })
        .await
        .unwrap();
    let clamped = long.timeout_s();
    assert!((150..=158).contains(&clamped), "clamped to {clamped}");
    long.wait().await.unwrap();

    // No timeout means the server default (600 s), which does not fit either.
    let default = session.exec(argv(&["echo", "c"])).await.unwrap();
    assert!((150..=158).contains(&default.timeout_s()));
    default.wait().await.unwrap();

    let seen = exec_timeouts_seen(&h);
    assert_eq!(seen[0], Some(30));
    assert_eq!(seen[1], Some(clamped));
    assert!(
        seen[2].is_some_and(|t| (150..=158).contains(&t)),
        "{seen:?}"
    );
    assert_eq!(h.fake.tokens_issued.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn without_reauth_an_exec_that_outlasts_the_current_connection_gets_a_fresh_one() {
    let h = harness().await;
    h.fake
        .reauth_mode
        .store(REAUTH_UNSUPPORTED, Ordering::SeqCst);
    // 5 s tokens: a fresh connection carries 65 s.
    h.fake.token_ttl_seconds.store(5, Ordering::SeqCst);
    let options = h.options().refresh_margin(Duration::from_millis(100));
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, options)
        .await
        .unwrap();
    let fits = session
        .exec(ExecOp {
            timeout_s: Some(30),
            ..argv(&["echo", "a"])
        })
        .await
        .unwrap();
    assert_eq!(fits.timeout_s(), 30);
    fits.wait().await.unwrap();
    assert_eq!(session.connections_opened(), 1);

    // About 63.5 s are left now; 62 s plus headroom needs a fresh one.
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    let moved = session
        .exec(ExecOp {
            timeout_s: Some(62),
            ..argv(&["echo", "b"])
        })
        .await
        .unwrap();
    assert_eq!(moved.timeout_s(), 62);
    moved.wait().await.unwrap();
    assert_eq!(session.connections_opened(), 2);
    assert_eq!(exec_timeouts_seen(&h), [Some(30), Some(62)]);

    // More than even a fresh connection carries: shortened, no new token.
    let clamped = session
        .exec(ExecOp {
            timeout_s: Some(300),
            ..argv(&["echo", "c"])
        })
        .await
        .unwrap();
    assert!(clamped.timeout_s() < 65, "{}", clamped.timeout_s());
    clamped.wait().await.unwrap();
    assert_eq!(session.connections_opened(), 2);
}

/// A session whose 2 s tokens the fake enforces (4001 at expiry + 300 ms).
async fn enforced_session(h: &Harness) -> SandboxSession {
    h.fake.token_ttl_seconds.store(2, Ordering::SeqCst);
    h.fake.expiry_grace_ms.store(300, Ordering::SeqCst);
    let options = h
        .options()
        .refresh_margin(Duration::from_secs(1))
        .keepalive_interval(Duration::from_millis(200));
    SandboxSession::connect(Arc::clone(&h.client), ID, options)
        .await
        .unwrap()
}

#[tokio::test]
async fn auto_reauth_keeps_an_exec_alive_past_token_expiry_without_reconnecting() {
    let h = harness().await;
    let session = enforced_session(&h).await;
    // Longer than the 960 s one connection carries without renewal: not
    // refused and not shortened, because the connection is renewed in band.
    let exec = session
        .exec(ExecOp {
            timeout_s: Some(2_000),
            ..argv(&["sleep", "4500", "done", "0"])
        })
        .await
        .unwrap();
    assert_eq!(exec.timeout_s(), 2_000);
    // Runs more than twice the 2 s token lifetime (plus the fake's grace).
    let out = exec.wait().await.unwrap();
    assert_eq!(out.stdout, b"done");
    assert!(out.success());

    assert_eq!(h.fake.expiry_closes.load(Ordering::SeqCst), 0);
    assert_eq!(session.connections_opened(), 1, "no reconnect");
    assert_eq!(h.upgrades().len(), 1);
    assert!(
        session.reauthentications() >= 3,
        "{} reauths",
        session.reauthentications()
    );
    assert_eq!(exec_timeouts_seen(&h), [Some(2_000)]);
    // Every reauth carried a freshly minted token, never the opening one.
    let presented = h.fake.reauth_tokens.lock().unwrap().clone();
    assert!(!presented.contains(&"tok-1".to_string()), "{presented:?}");
    let mut unique = presented.clone();
    unique.dedup();
    assert_eq!(unique, presented);
    // The connection is still usable.
    session.ping().await.unwrap();
}

/// Control for the test above: the same exec on a server without `reauth`
/// dies with its connection at token expiry.
#[tokio::test]
async fn without_reauth_the_same_exec_dies_at_token_expiry() {
    let h = harness().await;
    h.fake
        .reauth_mode
        .store(REAUTH_UNSUPPORTED, Ordering::SeqCst);
    let session = enforced_session(&h).await;
    let exec = session
        .exec(ExecOp {
            timeout_s: Some(2_000),
            ..argv(&["sleep", "4500", "done", "0"])
        })
        .await
        .unwrap();
    // Shortened to what one connection can carry.
    assert!(exec.timeout_s() < 2_000, "{}", exec.timeout_s());
    let err = exec.wait().await.unwrap_err();
    assert!(
        matches!(err, SandboxError::Disconnected(ref info) if info.is_token_expired()),
        "{err}"
    );
    assert!(h.fake.expiry_closes.load(Ordering::SeqCst) >= 1);
    assert_eq!(session.reauthentications(), 0);
}

#[tokio::test]
async fn a_refused_reauth_falls_back_to_a_new_connection_with_fresh_token() {
    let h = harness().await;
    h.fake.reauth_mode.store(REAUTH_REJECT, Ordering::SeqCst);
    h.fake.token_ttl_seconds.store(3, Ordering::SeqCst);
    let options = h.options().refresh_margin(Duration::from_millis(2_500));
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, options)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(2_000)).await;
    assert!(
        session.connections_opened() >= 2,
        "{} connections",
        session.connections_opened()
    );
    assert_eq!(session.reauthentications(), 0);
    // An Unauthorized reauth rejection must NOT reuse the rejected token on
    // the fallback upgrade; it mints a fresh token instead (#4025).
    let presented = h.fake.reauth_tokens.lock().unwrap().clone();
    let upgrades = h.upgrades();
    assert_ne!(
        upgrades[1].protocols.as_deref(),
        Some(&*format!(
            "tplr.sandbox.v1, basilica.sandbox.v1, bearer.{}",
            presented[0]
        )),
        "rejected reauth token must not be reused on the new connection"
    );
    session.ping().await.unwrap();
}

#[tokio::test]
async fn unsupported_reauth_reuses_the_valid_grant_on_fallback() {
    let h = harness().await;
    h.fake
        .reauth_mode
        .store(REAUTH_UNSUPPORTED, Ordering::SeqCst);
    h.fake.token_ttl_seconds.store(3, Ordering::SeqCst);
    let options = h.options().refresh_margin(Duration::from_millis(2_500));
    let session = SandboxSession::connect(Arc::clone(&h.client), ID, options)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(2_000)).await;
    assert!(
        session.connections_opened() >= 2,
        "{} connections",
        session.connections_opened()
    );
    let presented = h.fake.reauth_tokens.lock().unwrap().clone();
    let upgrades = h.upgrades();
    assert_eq!(
        upgrades[1].protocols.as_deref(),
        Some(&*format!(
            "tplr.sandbox.v1, basilica.sandbox.v1, bearer.{}",
            presented[0]
        )),
        "BadRequest downgrade keeps the unused valid token for the new connection"
    );
    session.ping().await.unwrap();
}

#[tokio::test]
async fn overlong_reauth_token_fails_locally_without_latching_unsupported() {
    let h = harness().await;
    let session = h.session().await;
    let conn = session.inner.current.lock().await.clone().unwrap();
    let huge = "x".repeat(basilica_protocol::sandbox::wire::MAX_REAUTH_TOKEN_BYTES + 1);
    let grant = TokenGrant {
        token: crate::sandbox::SandboxToken::new(huge, Utc::now() + chrono::Duration::seconds(600)),
        host: format!("{ID}.basilica-sandbox.net"),
    };
    let err = conn
        .reauthenticate(&grant, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert!(matches!(err, SandboxError::Protocol(_)), "{err}");
    assert_eq!(
        conn.reauth_support(),
        REAUTH_UNKNOWN,
        "client-side validation error must not latch REAUTH_UNSUPPORTED"
    );
    assert!(h.fake.reauth_tokens.lock().unwrap().is_empty());
}

#[tokio::test]
async fn probe_unauthorized_refusal_surfaces_error_without_sending_op() {
    let h = harness().await;
    h.fake.reauth_mode.store(REAUTH_REJECT, Ordering::SeqCst);
    let session = h.session().await;
    // Request a long exec so the reauth probe runs first.
    let err = session
        .exec(ExecOp {
            cmd: Some(vec!["echo".into(), "hi".into()]),
            timeout_s: Some(1800),
            ..Default::default()
        })
        .await
        .expect_err("Unauthorized probe must fail the exec instead of swallowing it");
    assert_eq!(err.op_code(), Some(WireErrorCode::Unauthorized));
    let exec_ops = h
        .fake
        .ops_seen
        .lock()
        .unwrap()
        .iter()
        .filter(|op| matches!(op, Op::Exec(_)))
        .count();
    assert_eq!(
        exec_ops, 0,
        "exec must not be sent after Unauthorized probe"
    );
}

#[tokio::test]
async fn refresh_token_renews_in_band() {
    let h = harness().await;
    let session = h.session().await;
    session.refresh_token().await.unwrap();
    assert_eq!(session.connections_opened(), 1);
    assert_eq!(session.reauthentications(), 1);
    assert_eq!(
        h.fake.reauth_tokens.lock().unwrap().as_slice(),
        ["tok-2".to_string()]
    );
    let ops = h.fake.ops_seen.lock().unwrap().clone();
    // The token never shows in Debug output of the op.
    let debug = format!("{ops:?}");
    assert!(!debug.contains("tok-2"), "{debug}");
    session.ping().await.unwrap();
}

#[tokio::test]
async fn concurrent_long_execs_probe_reauth_support_once() {
    let h = harness().await;
    let session = h.session().await;
    // Each needs more than the connection has left: the first one finds
    // out (with one fresh token) whether the connection can be renewed.
    let runs = (0..4).map(|i| {
        let session = session.clone();
        async move {
            session
                .run(ExecOp {
                    timeout_s: Some(3_600),
                    ..argv(&["sleep", "50", &i.to_string(), "0"])
                })
                .await
        }
    });
    for result in futures_util::future::join_all(runs).await {
        result.unwrap();
    }
    assert_eq!(h.fake.reauth_tokens.lock().unwrap().len(), 1);
    assert_eq!(h.fake.tokens_issued.load(Ordering::SeqCst), 2);
    assert_eq!(session.reauthentications(), 1);
    assert_eq!(exec_timeouts_seen(&h), [Some(3_600); 4]);
}
