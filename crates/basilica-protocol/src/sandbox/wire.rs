//! Data-plane WebSocket protocol v1 (contract section 5).
//!
//! Transport: WSS to `https://<id>.<sandbox_domain>/v1/ws`. The client offers
//! `Sec-WebSocket-Protocol: tplr.sandbox.v1, basilica.sandbox.v1, bearer.<token>`
//! ([`client_subprotocol_offer`]) and the server selects one name of v1
//! ([`select_subprotocol`]). Non-browser clients may send
//! `Authorization: Bearer <token>` instead. A credential is never accepted in
//! the query string.
//!
//! # Two names, one protocol
//!
//! v1 has two names: [`TPLR_SUBPROTOCOL`] (`tplr.sandbox.v1`) and its
//! original name [`SUBPROTOCOL`] (`basilica.sandbox.v1`). They name the same
//! protocol. A server accepts either and echoes the one the client offered,
//! `tplr.sandbox.v1` when both were offered. A client offers both, the new
//! name first, and accepts either in the response, so a new client works
//! with a server that knows only the original name, and a client that offers
//! only the original name works with a new server.
//!
//! Every frame is a JSON text frame. Binary payloads travel base64-encoded
//! (standard alphabet, with padding) in `data` fields.
//!
//! - Client to server: [`Request`] `{"id": "...", "op": {"type": "...", ...}}`.
//! - Server to client: [`Event`] `{"id": "...", "event": {"type": "...", ...}}`.
//!
//! `id` is chosen by the client and unique per connection; every event carries
//! the `id` of the request it answers. An event about a frame that could not be
//! parsed carries [`CONNECTION_EVENT_ID`].
//!
//! # In-band re-authentication (`reauth`)
//!
//! A connection lives until its token's `exp` plus
//! [`super::token::EXPIRED_CONNECTION_GRACE_SECONDS`]. A client that needs it
//! longer (an exec running past the token's lifetime) sends a freshly minted
//! token on the open connection: `{"id":"r1","op":{"type":"reauth",
//! "token":"<jws>"}}`. The router and then the exec-agent each verify it
//! (signature, `aud`, `exp`/`nbf`, `sbx` and `sub` equal to the connection's,
//! scopes covering the connection's, and the router's `gen` revocation check).
//! When both accept it the agent answers `ok` and the connection's deadline
//! moves to `max(current exp, new exp)` plus the grace; it never moves back.
//! A refused token is answered with `error` (`unauthorized`, `token_expired`,
//! `bad_request` or `too_large`) and changes nothing; a token for another
//! sandbox or subject, or a revoked generation, also closes the connection
//! with [`CLOSE_TOKEN_EXPIRED`]. `reauth` needs no scope, is allowed during
//! the post-expiry grace period, and its token is never logged or audited.
//! A server without `reauth` answers `bad_request`; clients then fall back to
//! opening a new connection.
//!
//! # Objects only
//!
//! A [`Request`], its [`Op`] and a [`ReauthOp`] are JSON objects and nothing
//! else. `serde`'s derived deserializers would also accept a JSON array (the
//! fields in declaration order, an internally tagged enum's tag first), so
//! `{"id":"1","op":["reauth","<jws>"]}` would parse as a `reauth` that a
//! reader looking only at `op.type` (the router's `reauth` gate) never sees.
//! These types refuse every non-object form instead, and [`JsonObject`] lets
//! any such reader apply the same rule, so every parser of a client frame
//! agrees on what is a `reauth`.

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::token::TokenScope;

/// The original name of the v1 WebSocket subprotocol. Every v1 server
/// accepts it and every client still offers it, after [`TPLR_SUBPROTOCOL`].
pub const SUBPROTOCOL: &str = "basilica.sandbox.v1";
/// The Templar name of the v1 WebSocket subprotocol; the same protocol as
/// [`SUBPROTOCOL`]. Servers prefer it when a client offers both names.
pub const TPLR_SUBPROTOCOL: &str = "tplr.sandbox.v1";
/// Every name of the v1 subprotocol, in preference order: what a client
/// offers, and the order a server selects in.
pub const SUBPROTOCOLS: [&str; 2] = [TPLR_SUBPROTOCOL, SUBPROTOCOL];
/// Prefix of the subprotocol entry carrying the token: `bearer.<token>`.
pub const BEARER_SUBPROTOCOL_PREFIX: &str = "bearer.";
/// Whether `name` is one of the names of v1 ([`SUBPROTOCOLS`]). Names
/// compare ASCII case-insensitively, as the router always has.
pub fn is_v1_subprotocol(name: &str) -> bool {
    SUBPROTOCOLS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(name.trim()))
}

/// The name of v1 a server selects from the client's offer, or `None` when
/// it offers neither. `offered` is the `Sec-WebSocket-Protocol` header
/// values, each a comma-separated list (a client may split its offer over
/// several header lines). [`TPLR_SUBPROTOCOL`] wins when both names are
/// offered, whatever their order; the `bearer.<token>` entry is never
/// selected.
pub fn select_subprotocol<'a>(offered: impl IntoIterator<Item = &'a str>) -> Option<&'static str> {
    let mut best: Option<usize> = None;
    for entry in offered.into_iter().flat_map(|value| value.split(',')) {
        let entry = entry.trim();
        if let Some(rank) = SUBPROTOCOLS
            .iter()
            .position(|known| known.eq_ignore_ascii_case(entry))
        {
            best = Some(best.map_or(rank, |b| b.min(rank)));
        }
    }
    best.map(|rank| SUBPROTOCOLS[rank])
}

/// The `Sec-WebSocket-Protocol` value a client sends with its token: both
/// names of v1, the Templar name first, then `bearer.<token>`.
pub fn client_subprotocol_offer(token: &str) -> String {
    format!("{TPLR_SUBPROTOCOL}, {SUBPROTOCOL}, {BEARER_SUBPROTOCOL_PREFIX}{token}")
}

/// The WebSocket path on a sandbox host.
pub const WS_PATH: &str = "/v1/ws";
/// The `id` of an event that answers no particular request (for example a
/// frame that is not valid JSON).
pub const CONNECTION_EVENT_ID: &str = "";
/// Ops in flight per connection; one more is answered with `too_many_ops`.
pub const MAX_CONCURRENT_OPS: usize = 16;
/// `exec.timeout_s` when absent. The maximum is the sandbox TTL.
pub const DEFAULT_EXEC_TIMEOUT_SECONDS: u32 = 600;
/// `exec.max_output_bytes` when absent.
pub const DEFAULT_MAX_OUTPUT_BYTES: u64 = 1024 * 1024;
/// Largest allowed `exec.max_output_bytes`.
pub const MAX_OUTPUT_BYTES: u64 = 16 * 1024 * 1024;
/// Largest `read_file.length`, and largest decoded `write_file.data` per frame.
pub const MAX_FILE_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
/// JSON envelope headroom on top of a base64 payload in one message.
pub const MESSAGE_ENVELOPE_BYTES: u64 = 64 * 1024;
/// Largest WebSocket message for a `max_frame_bytes` decoded payload: the
/// payload in base64 plus [`MESSAGE_ENVELOPE_BYTES`]. Agent and router both
/// enforce this, so a full file chunk always fits.
pub const fn max_message_bytes(max_frame_bytes: u64) -> u64 {
    max_frame_bytes.div_ceil(3) * 4 + MESSAGE_ENVELOPE_BYTES
}
/// [`max_message_bytes`] for [`MAX_FILE_CHUNK_BYTES`] (about 21.4 MiB).
pub const MAX_MESSAGE_BYTES: u64 = max_message_bytes(MAX_FILE_CHUNK_BYTES);
/// Largest object a `transfer` op moves.
pub const MAX_TRANSFER_BYTES: u64 = 5 * 1024 * 1024 * 1024;
/// The server sends a WebSocket ping this often.
pub const KEEPALIVE_INTERVAL_SECONDS: u64 = 20;
/// WebSocket close code sent when the token expired (after the grace period
/// in [`super::token::EXPIRED_CONNECTION_GRACE_SECONDS`]), and when a
/// `reauth` token names another sandbox or subject or a revoked generation.
pub const CLOSE_TOKEN_EXPIRED: u16 = 4001;
/// Longest `reauth.token`, in bytes. Equal to the verifiers' token bound;
/// real tokens are well under 1 KiB.
pub const MAX_REAUTH_TOKEN_BYTES: usize = 4096;
/// Largest message that may carry a `reauth` op: the token plus room for the
/// envelope and an `id` of up to 128 bytes. A larger `reauth` message is
/// refused with `too_large` before it is parsed in full.
pub const MAX_REAUTH_MESSAGE_BYTES: usize = MAX_REAUTH_TOKEN_BYTES + 512;

/// A `T` that deserializes only from a JSON object (`{...}`): a JSON array,
/// or any other non-object value, is refused before `T` sees it. Use it for
/// any partial reading of a client frame (for example the router's `reauth`
/// peek) so that it accepts exactly the shapes [`Request`] accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonObject<T>(pub T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for JsonObject<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = T;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map))
            }
        }
        deserializer
            .deserialize_map(ObjectVisitor(PhantomData))
            .map(JsonObject)
    }
}

/// `Serialize` and `Deserialize` for a type whose derives use
/// `#[serde(remote = "Self")]` (so they generate inherent `serialize` and
/// `deserialize` functions): serialization is the derived one, and
/// deserialization runs the derived one only on a JSON object (see the module
/// docs, "Objects only").
macro_rules! object_only_serde {
    ($ty:ident, $expecting:literal) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                $ty::serialize(self, serializer)
            }
        }

        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct ObjectVisitor;
                impl<'de> Visitor<'de> for ObjectVisitor {
                    type Value = $ty;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str($expecting)
                    }
                    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<$ty, A::Error> {
                        $ty::deserialize(MapAccessDeserializer::new(map))
                    }
                }
                deserializer.deserialize_map(ObjectVisitor)
            }
        }
    };
}

/// A client-to-server frame. Deserializes only from a JSON object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct Request {
    pub id: String,
    pub op: Op,
}

object_only_serde!(Request, "a request JSON object");

/// The operation a [`Request`] asks for, tagged by `type`. Deserializes only
/// from a JSON object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self", tag = "type", rename_all = "snake_case")]
pub enum Op {
    Exec(ExecOp),
    Stdin(StdinOp),
    Signal(SignalOp),
    Cancel(CancelOp),
    ReadFile(ReadFileOp),
    WriteFile(WriteFileOp),
    Stat(StatOp),
    ListDir(ListDirOp),
    Mkdir(MkdirOp),
    Remove(RemoveOp),
    Rename(RenameOp),
    Transfer(TransferOp),
    Ping {},
    /// Present a fresh token on the open connection (see the module docs).
    Reauth(ReauthOp),
}

object_only_serde!(Op, "an op JSON object with a string `type`");

impl Op {
    /// The `type` tag, for metrics and audit lines.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Exec(_) => "exec",
            Op::Stdin(_) => "stdin",
            Op::Signal(_) => "signal",
            Op::Cancel(_) => "cancel",
            Op::ReadFile(_) => "read_file",
            Op::WriteFile(_) => "write_file",
            Op::Stat(_) => "stat",
            Op::ListDir(_) => "list_dir",
            Op::Mkdir(_) => "mkdir",
            Op::Remove(_) => "remove",
            Op::Rename(_) => "rename",
            Op::Transfer(_) => "transfer",
            Op::Ping {} => "ping",
            Op::Reauth(_) => "reauth",
        }
    }

    /// The token scope the exec-agent requires for this op (contract
    /// section 6). `ping` and `reauth` need none (`reauth` is checked
    /// against the connection's own token instead).
    pub fn required_scope(&self) -> Option<TokenScope> {
        match self {
            Op::Exec(_) | Op::Stdin(_) | Op::Signal(_) | Op::Cancel(_) => Some(TokenScope::Exec),
            Op::ReadFile(_) | Op::Stat(_) | Op::ListDir(_) => Some(TokenScope::FsRead),
            Op::WriteFile(_) | Op::Mkdir(_) | Op::Remove(_) | Op::Rename(_) => {
                Some(TokenScope::FsWrite)
            }
            Op::Transfer(_) => Some(TokenScope::Transfer),
            Op::Ping {} | Op::Reauth(_) => None,
        }
    }
}

/// `reauth`: replace the connection's token with a fresher one. Answered
/// with `ok` or `error`.
///
/// `Debug` never prints the token. Deserializes only from a JSON object.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct ReauthOp {
    /// The compact JWS, at most [`MAX_REAUTH_TOKEN_BYTES`].
    pub token: String,
}

object_only_serde!(ReauthOp, "a reauth op JSON object");

impl std::fmt::Debug for ReauthOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReauthOp")
            .field(
                "token",
                &format_args!("<redacted {} bytes>", self.token.len()),
            )
            .finish()
    }
}

/// Why a [`ReauthOp`] is malformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReauthOpError {
    /// `token` is empty.
    EmptyToken,
    /// `token` is longer than [`MAX_REAUTH_TOKEN_BYTES`].
    TokenTooLong,
}

impl std::fmt::Display for ReauthOpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReauthOpError::EmptyToken => f.write_str("token must not be empty"),
            ReauthOpError::TokenTooLong => {
                write!(f, "token is longer than {MAX_REAUTH_TOKEN_BYTES} bytes")
            }
        }
    }
}

impl std::error::Error for ReauthOpError {}

impl ReauthOp {
    /// Check the token's length bound.
    pub fn validate(&self) -> Result<(), ReauthOpError> {
        if self.token.is_empty() {
            Err(ReauthOpError::EmptyToken)
        } else if self.token.len() > MAX_REAUTH_TOKEN_BYTES {
            Err(ReauthOpError::TokenTooLong)
        } else {
            Ok(())
        }
    }
}

/// `exec`: run a process. Exactly one of `cmd` and `shell` is set; `shell`
/// runs via `/bin/sh -c`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOp {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmd: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<BTreeMap<String, String>>,
    /// Keep stdin open for `stdin` ops. Closed immediately when absent/false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stdin: Option<bool>,
    /// [`DEFAULT_EXEC_TIMEOUT_SECONDS`] when absent; at most the sandbox TTL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_s: Option<u32>,
    /// [`DEFAULT_MAX_OUTPUT_BYTES`] when absent; at most [`MAX_OUTPUT_BYTES`].
    /// Output beyond it keeps head and tail and sets `exited.truncated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_bytes: Option<u64>,
    /// Send stdout and stderr as one `output` stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_output: Option<bool>,
}

/// Why an [`ExecOp`] is malformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecOpError {
    /// Neither `cmd` nor `shell` is set.
    NoCommand,
    /// Both `cmd` and `shell` are set.
    BothCommandAndShell,
    /// `cmd` is an empty list.
    EmptyCommand,
}

impl std::fmt::Display for ExecOpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ExecOpError::NoCommand => "exactly one of cmd and shell is required",
            ExecOpError::BothCommandAndShell => "cmd and shell are mutually exclusive",
            ExecOpError::EmptyCommand => "cmd must not be empty",
        })
    }
}

impl std::error::Error for ExecOpError {}

impl ExecOp {
    /// Check the `cmd`/`shell` exclusivity rule.
    pub fn validate(&self) -> Result<(), ExecOpError> {
        match (&self.cmd, &self.shell) {
            (None, None) => Err(ExecOpError::NoCommand),
            (Some(_), Some(_)) => Err(ExecOpError::BothCommandAndShell),
            (Some(cmd), None) if cmd.is_empty() => Err(ExecOpError::EmptyCommand),
            _ => Ok(()),
        }
    }
}

/// `stdin`: write to a running exec's stdin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdinOp {
    /// The `id` of the exec request.
    pub target: String,
    /// base64.
    pub data: String,
    /// Close stdin after writing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eof: Option<bool>,
}

/// A signal the client may send to an exec's process group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Signal {
    Term,
    Kill,
    Int,
    Hup,
}

/// `signal`: signal a running exec's process group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignalOp {
    pub target: String,
    pub signal: Signal,
}

/// `cancel`: cancel any op in flight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelOp {
    pub target: String,
}

/// `read_file`: answered with one or more `file` events, the last with `eof`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileOp {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// At most [`MAX_FILE_CHUNK_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
}

/// `write_file`: at most [`MAX_FILE_CHUNK_BYTES`] decoded bytes per frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileOp {
    pub path: String,
    /// base64.
    pub data: String,
    /// Unix permission bits for a new file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append: Option<bool>,
}

/// `stat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatOp {
    pub path: String,
}

/// `list_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirOp {
    pub path: String,
}

/// `mkdir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MkdirOp {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parents: Option<bool>,
}

/// `remove`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoveOp {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recursive: Option<bool>,
}

/// `rename`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenameOp {
    pub from: String,
    pub to: String,
}

/// Direction of a `transfer` op and of a presign request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub enum TransferDirection {
    /// Sandbox file to object store.
    Upload,
    /// Object store to sandbox file.
    Download,
}

/// `transfer`: stream a file to or from a presigned URL (from
/// `POST /v1/sandboxes/{id}/presign`), at most [`MAX_TRANSFER_BYTES`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferOp {
    pub direction: TransferDirection,
    pub path: String,
    pub url: String,
    pub method: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
}

/// A server-to-client frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    pub id: String,
    pub event: EventKind,
}

impl Event {
    pub fn new(id: impl Into<String>, event: EventKind) -> Self {
        Self {
            id: id.into(),
            event,
        }
    }

    /// An `error` event.
    pub fn error(id: impl Into<String>, code: WireErrorCode, message: impl Into<String>) -> Self {
        Self::new(
            id,
            EventKind::Error {
                code,
                message: message.into(),
            },
        )
    }
}

/// The payload of an [`Event`], tagged by `type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    /// The exec's process started.
    Started {
        pid: u32,
    },
    /// base64 stdout chunk.
    Stdout {
        data: String,
    },
    /// base64 stderr chunk.
    Stderr {
        data: String,
    },
    /// base64 chunk of merged stdout and stderr (`merge_output`).
    Output {
        data: String,
    },
    /// The exec finished. Always the exec's last event.
    Exited(Exited),
    /// base64 file chunk; `eof` on the last one.
    File {
        data: String,
        eof: bool,
    },
    Stat(FileStat),
    Dir {
        entries: Vec<DirEntry>,
    },
    /// The op succeeded and has nothing else to report. Also the answer to
    /// an accepted `reauth`.
    Ok {},
    /// Bytes moved so far by a `transfer`.
    TransferProgress {
        bytes: u64,
    },
    /// Answer to `ping`. `server_time` is Unix milliseconds.
    Pong {
        server_time: i64,
    },
    /// The op failed. Always the op's last event.
    Error {
        code: WireErrorCode,
        message: String,
    },
}

/// How an exec ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exited {
    /// Absent when the process was killed by a signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<i32>,
    /// The terminating signal's name without `SIG` (for example `"KILL"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<String>,
    pub timed_out: bool,
    /// Output exceeded `max_output_bytes`; the middle was dropped.
    pub truncated: bool,
    pub duration_ms: u64,
}

/// File type in `stat` and `dir` events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    File,
    Dir,
    Symlink,
    Other,
}

/// Metadata in a `stat` event. Symlinks are not followed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStat {
    pub kind: FileKind,
    pub size: u64,
    /// Unix permission and type bits (`st_mode`).
    pub mode: u32,
    /// Modification time, Unix seconds.
    pub mtime: i64,
}

/// One entry of a `dir` event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntry {
    pub name: String,
    pub kind: FileKind,
    pub size: u64,
    pub mode: u32,
    /// Modification time, Unix seconds.
    pub mtime: i64,
}

/// Error code of an `error` event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireErrorCode {
    BadRequest,
    NotFound,
    PermissionDenied,
    TooLarge,
    Timeout,
    TooManyOps,
    Unauthorized,
    TokenExpired,
    Internal,
    UnsupportedVersion,
    /// The op was ended by a `cancel` request. A cancelled `exec` ends with
    /// `exited` instead (killed by `KILL`).
    Cancelled,
    /// A code this client does not know yet. Never sent by a server.
    #[serde(other)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden<T>(value: &T, json: &str)
    where
        T: Serialize + for<'de> Deserialize<'de> + PartialEq + std::fmt::Debug,
    {
        assert_eq!(serde_json::to_string(value).unwrap(), json, "serialize");
        assert_eq!(
            &serde_json::from_str::<T>(json).unwrap(),
            value,
            "deserialize"
        );
    }

    fn req(op: Op) -> Request {
        Request { id: "1".into(), op }
    }

    #[test]
    fn exec_golden_minimal_and_full() {
        golden(
            &req(Op::Exec(ExecOp {
                cmd: Some(vec!["ls".into(), "-la".into()]),
                ..Default::default()
            })),
            r#"{"id":"1","op":{"type":"exec","cmd":["ls","-la"]}}"#,
        );
        golden(
            &req(Op::Exec(ExecOp {
                cmd: None,
                shell: Some("echo hi | wc -c".into()),
                cwd: Some("/workspace".into()),
                env: Some(BTreeMap::from([("A".into(), "1".into())])),
                stdin: Some(true),
                timeout_s: Some(30),
                max_output_bytes: Some(2048),
                merge_output: Some(true),
            })),
            concat!(
                r#"{"id":"1","op":{"type":"exec","shell":"echo hi | wc -c","cwd":"/workspace","#,
                r#""env":{"A":"1"},"stdin":true,"timeout_s":30,"max_output_bytes":2048,"#,
                r#""merge_output":true}}"#
            ),
        );
    }

    #[test]
    fn exec_null_cmd_is_accepted_as_absent() {
        let parsed: Request =
            serde_json::from_str(r#"{"id":"1","op":{"type":"exec","cmd":null,"shell":"true"}}"#)
                .unwrap();
        let Op::Exec(exec) = parsed.op else {
            panic!("not exec")
        };
        assert_eq!(exec.cmd, None);
        assert_eq!(exec.validate(), Ok(()));
    }

    #[test]
    fn exec_validate() {
        assert_eq!(ExecOp::default().validate(), Err(ExecOpError::NoCommand));
        assert_eq!(
            ExecOp {
                cmd: Some(vec!["a".into()]),
                shell: Some("a".into()),
                ..Default::default()
            }
            .validate(),
            Err(ExecOpError::BothCommandAndShell)
        );
        assert_eq!(
            ExecOp {
                cmd: Some(vec![]),
                ..Default::default()
            }
            .validate(),
            Err(ExecOpError::EmptyCommand)
        );
    }

    #[test]
    fn process_control_ops_golden() {
        golden(
            &req(Op::Stdin(StdinOp {
                target: "e1".into(),
                data: "aGk=".into(),
                eof: Some(true),
            })),
            r#"{"id":"1","op":{"type":"stdin","target":"e1","data":"aGk=","eof":true}}"#,
        );
        for (signal, s) in [
            (Signal::Term, "TERM"),
            (Signal::Kill, "KILL"),
            (Signal::Int, "INT"),
            (Signal::Hup, "HUP"),
        ] {
            golden(
                &req(Op::Signal(SignalOp {
                    target: "e1".into(),
                    signal,
                })),
                &format!(r#"{{"id":"1","op":{{"type":"signal","target":"e1","signal":"{s}"}}}}"#),
            );
        }
        golden(
            &req(Op::Cancel(CancelOp {
                target: "e1".into(),
            })),
            r#"{"id":"1","op":{"type":"cancel","target":"e1"}}"#,
        );
        golden(&req(Op::Ping {}), r#"{"id":"1","op":{"type":"ping"}}"#);
    }

    #[test]
    fn fs_ops_golden() {
        golden(
            &req(Op::ReadFile(ReadFileOp {
                path: "/a".into(),
                offset: None,
                length: None,
            })),
            r#"{"id":"1","op":{"type":"read_file","path":"/a"}}"#,
        );
        golden(
            &req(Op::ReadFile(ReadFileOp {
                path: "/a".into(),
                offset: Some(10),
                length: Some(20),
            })),
            r#"{"id":"1","op":{"type":"read_file","path":"/a","offset":10,"length":20}}"#,
        );
        golden(
            &req(Op::WriteFile(WriteFileOp {
                path: "/a".into(),
                data: "aGk=".into(),
                mode: Some(0o644),
                append: Some(false),
            })),
            r#"{"id":"1","op":{"type":"write_file","path":"/a","data":"aGk=","mode":420,"append":false}}"#,
        );
        golden(
            &req(Op::Stat(StatOp { path: "/a".into() })),
            r#"{"id":"1","op":{"type":"stat","path":"/a"}}"#,
        );
        golden(
            &req(Op::ListDir(ListDirOp { path: "/".into() })),
            r#"{"id":"1","op":{"type":"list_dir","path":"/"}}"#,
        );
        golden(
            &req(Op::Mkdir(MkdirOp {
                path: "/a/b".into(),
                parents: Some(true),
            })),
            r#"{"id":"1","op":{"type":"mkdir","path":"/a/b","parents":true}}"#,
        );
        golden(
            &req(Op::Remove(RemoveOp {
                path: "/a".into(),
                recursive: None,
            })),
            r#"{"id":"1","op":{"type":"remove","path":"/a"}}"#,
        );
        golden(
            &req(Op::Rename(RenameOp {
                from: "/a".into(),
                to: "/b".into(),
            })),
            r#"{"id":"1","op":{"type":"rename","from":"/a","to":"/b"}}"#,
        );
    }

    #[test]
    fn transfer_golden() {
        golden(
            &req(Op::Transfer(TransferOp {
                direction: TransferDirection::Download,
                path: "/workspace/in.bin".into(),
                url: "https://r2.example/o?sig=x".into(),
                method: "GET".into(),
                headers: BTreeMap::new(),
            })),
            concat!(
                r#"{"id":"1","op":{"type":"transfer","direction":"download","#,
                r#""path":"/workspace/in.bin","url":"https://r2.example/o?sig=x","#,
                r#""method":"GET","headers":{}}}"#
            ),
        );
    }

    #[test]
    fn unknown_op_and_missing_fields_are_rejected() {
        assert!(
            serde_json::from_str::<Request>(r#"{"id":"1","op":{"type":"upload_r2"}}"#).is_err()
        );
        assert!(serde_json::from_str::<Request>(r#"{"id":"1","op":{"type":"stat"}}"#).is_err());
        assert!(serde_json::from_str::<Request>(r#"{"op":{"type":"ping"}}"#).is_err());
        assert!(serde_json::from_str::<Request>(
            r#"{"id":"1","op":{"type":"signal","target":"e","signal":"term"}}"#
        )
        .is_err());
    }

    #[test]
    fn op_names_match_tags_and_scopes_match_the_contract() {
        let ops = [
            (Op::Exec(ExecOp::default()), Some(TokenScope::Exec)),
            (
                Op::Stdin(StdinOp {
                    target: "t".into(),
                    data: String::new(),
                    eof: None,
                }),
                Some(TokenScope::Exec),
            ),
            (
                Op::Signal(SignalOp {
                    target: "t".into(),
                    signal: Signal::Term,
                }),
                Some(TokenScope::Exec),
            ),
            (
                Op::Cancel(CancelOp { target: "t".into() }),
                Some(TokenScope::Exec),
            ),
            (
                Op::ReadFile(ReadFileOp {
                    path: "p".into(),
                    offset: None,
                    length: None,
                }),
                Some(TokenScope::FsRead),
            ),
            (
                Op::Stat(StatOp { path: "p".into() }),
                Some(TokenScope::FsRead),
            ),
            (
                Op::ListDir(ListDirOp { path: "p".into() }),
                Some(TokenScope::FsRead),
            ),
            (
                Op::WriteFile(WriteFileOp {
                    path: "p".into(),
                    data: String::new(),
                    mode: None,
                    append: None,
                }),
                Some(TokenScope::FsWrite),
            ),
            (
                Op::Mkdir(MkdirOp {
                    path: "p".into(),
                    parents: None,
                }),
                Some(TokenScope::FsWrite),
            ),
            (
                Op::Remove(RemoveOp {
                    path: "p".into(),
                    recursive: None,
                }),
                Some(TokenScope::FsWrite),
            ),
            (
                Op::Rename(RenameOp {
                    from: "a".into(),
                    to: "b".into(),
                }),
                Some(TokenScope::FsWrite),
            ),
            (
                Op::Transfer(TransferOp {
                    direction: TransferDirection::Upload,
                    path: "p".into(),
                    url: "u".into(),
                    method: "PUT".into(),
                    headers: BTreeMap::new(),
                }),
                Some(TokenScope::Transfer),
            ),
            (Op::Ping {}, None),
            (Op::Reauth(ReauthOp { token: "t".into() }), None),
        ];
        for (op, scope) in ops {
            let json = serde_json::to_value(&op).unwrap();
            assert_eq!(json["type"], op.name());
            assert_eq!(op.required_scope(), scope, "{}", op.name());
        }
    }

    #[test]
    fn reauth_golden_and_round_trip() {
        let op = req(Op::Reauth(ReauthOp {
            token: "header.claims.signature".into(),
        }));
        golden(
            &op,
            r#"{"id":"1","op":{"type":"reauth","token":"header.claims.signature"}}"#,
        );
        // Unknown fields in a reauth op are ignored like in every other op.
        let extra: Request =
            serde_json::from_str(r#"{"id":"1","op":{"type":"reauth","token":"x","future":1}}"#)
                .unwrap();
        assert_eq!(extra.op.name(), "reauth");
        // The token is required and must be a string.
        assert!(serde_json::from_str::<Request>(r#"{"id":"1","op":{"type":"reauth"}}"#).is_err());
        assert!(
            serde_json::from_str::<Request>(r#"{"id":"1","op":{"type":"reauth","token":5}}"#)
                .is_err()
        );
        // Existing ops are unaffected by the new variant.
        golden(&req(Op::Ping {}), r#"{"id":"1","op":{"type":"ping"}}"#);
    }

    #[test]
    fn non_object_requests_and_ops_are_rejected() {
        // Array encodings serde's derives would otherwise accept: as a
        // request, as its op (tag first), and as a reauth op's fields. None
        // may ever parse, least of all as `Op::Reauth`.
        for frame in [
            r#"{"id":"1","op":["reauth","header.claims.signature"]}"#,
            r#"["1",["reauth","header.claims.signature"]]"#,
            r#"["1",{"type":"reauth","token":"header.claims.signature"}]"#,
            r#"{"id":"1","op":["reauth",["header.claims.signature"]]}"#,
            r#"{"id":"1","op":["ping"]}"#,
            r#"["1",{"type":"ping"}]"#,
            r#"{"id":"1","op":["exec",["ls"]]}"#,
            r#"{"id":"1","op":"reauth"}"#,
            r#"{"id":"1","op":null}"#,
            r#""reauth""#,
            "null",
            "5",
        ] {
            let parsed = serde_json::from_str::<Request>(frame);
            assert!(parsed.is_err(), "{frame} parsed as {parsed:?}");
            let value: serde_json::Value = serde_json::from_str(frame).unwrap();
            assert!(
                serde_json::from_value::<Request>(value).is_err(),
                "{frame} (from a Value)"
            );
        }
        for op in [
            r#"["reauth","header.claims.signature"]"#,
            r#"["ping"]"#,
            r#""ping""#,
        ] {
            assert!(serde_json::from_str::<Op>(op).is_err(), "{op}");
        }
        assert!(serde_json::from_str::<ReauthOp>(r#"["header.claims.signature"]"#).is_err());
        let err = serde_json::from_str::<Request>(r#"{"id":"1","op":["reauth","secret"]}"#)
            .unwrap_err()
            .to_string();
        assert!(!err.contains("secret"), "{err}");
        // The object forms still parse, from text and from a Value.
        let object = r#"{"id":"1","op":{"type":"reauth","token":"header.claims.signature"}}"#;
        assert_eq!(
            serde_json::from_str::<Request>(object).unwrap().op.name(),
            "reauth"
        );
        let value: serde_json::Value = serde_json::from_str(object).unwrap();
        assert_eq!(
            serde_json::from_value::<Request>(value).unwrap().op.name(),
            "reauth"
        );
        assert_eq!(
            serde_json::from_str::<ReauthOp>(r#"{"token":"t"}"#)
                .unwrap()
                .token,
            "t"
        );
    }

    #[test]
    fn json_object_accepts_only_objects() {
        #[derive(Debug, Deserialize, PartialEq)]
        struct Tag {
            #[serde(rename = "type")]
            kind: String,
        }
        assert_eq!(
            serde_json::from_str::<JsonObject<Tag>>(r#"{"type":"reauth","token":"x"}"#)
                .unwrap()
                .0,
            Tag {
                kind: "reauth".into()
            }
        );
        // A derived struct alone accepts an array; wrapped, it does not.
        assert!(serde_json::from_str::<Tag>(r#"["reauth"]"#).is_ok());
        for text in [r#"["reauth"]"#, r#""reauth""#, "null", "[]"] {
            assert!(
                serde_json::from_str::<JsonObject<Tag>>(text).is_err(),
                "{text}"
            );
        }
    }

    #[test]
    fn reauth_token_length_is_bounded() {
        let ok = ReauthOp {
            token: "a".repeat(MAX_REAUTH_TOKEN_BYTES),
        };
        assert_eq!(ok.validate(), Ok(()));
        let long = ReauthOp {
            token: "a".repeat(MAX_REAUTH_TOKEN_BYTES + 1),
        };
        assert_eq!(long.validate(), Err(ReauthOpError::TokenTooLong));
        let empty = ReauthOp {
            token: String::new(),
        };
        assert_eq!(empty.validate(), Err(ReauthOpError::EmptyToken));
        // A maximal token with a maximal id fits the reauth message bound.
        let frame = serde_json::to_string(&Request {
            id: "i".repeat(128),
            op: Op::Reauth(ok),
        })
        .unwrap();
        assert!(frame.len() <= MAX_REAUTH_MESSAGE_BYTES, "{}", frame.len());
        assert!(MAX_REAUTH_MESSAGE_BYTES as u64 <= MAX_MESSAGE_BYTES);
    }

    #[test]
    fn reauth_debug_never_shows_the_token() {
        let op = Op::Reauth(ReauthOp {
            token: "secret.token.value".into(),
        });
        let debug = format!("{op:?}");
        assert!(!debug.contains("secret"), "{debug}");
        assert!(debug.contains("redacted 18 bytes"), "{debug}");
        let request = format!("{:?}", Request { id: "r".into(), op });
        assert!(!request.contains("secret"), "{request}");
    }

    fn ev(event: EventKind) -> Event {
        Event::new("1", event)
    }

    #[test]
    fn exec_events_golden() {
        golden(
            &ev(EventKind::Started { pid: 42 }),
            r#"{"id":"1","event":{"type":"started","pid":42}}"#,
        );
        golden(
            &ev(EventKind::Stdout {
                data: "aGk=".into(),
            }),
            r#"{"id":"1","event":{"type":"stdout","data":"aGk="}}"#,
        );
        golden(
            &ev(EventKind::Stderr {
                data: "aGk=".into(),
            }),
            r#"{"id":"1","event":{"type":"stderr","data":"aGk="}}"#,
        );
        golden(
            &ev(EventKind::Output {
                data: "aGk=".into(),
            }),
            r#"{"id":"1","event":{"type":"output","data":"aGk="}}"#,
        );
        golden(
            &ev(EventKind::Exited(Exited {
                code: Some(0),
                signal: None,
                timed_out: false,
                truncated: false,
                duration_ms: 12,
            })),
            r#"{"id":"1","event":{"type":"exited","code":0,"timed_out":false,"truncated":false,"duration_ms":12}}"#,
        );
        golden(
            &ev(EventKind::Exited(Exited {
                code: None,
                signal: Some("KILL".into()),
                timed_out: true,
                truncated: true,
                duration_ms: 600_000,
            })),
            r#"{"id":"1","event":{"type":"exited","signal":"KILL","timed_out":true,"truncated":true,"duration_ms":600000}}"#,
        );
    }

    #[test]
    fn fs_events_golden() {
        golden(
            &ev(EventKind::File {
                data: "aGk=".into(),
                eof: true,
            }),
            r#"{"id":"1","event":{"type":"file","data":"aGk=","eof":true}}"#,
        );
        golden(
            &ev(EventKind::Stat(FileStat {
                kind: FileKind::File,
                size: 3,
                mode: 0o100644,
                mtime: 1_700_000_000,
            })),
            r#"{"id":"1","event":{"type":"stat","kind":"file","size":3,"mode":33188,"mtime":1700000000}}"#,
        );
        golden(
            &ev(EventKind::Dir {
                entries: vec![DirEntry {
                    name: "d".into(),
                    kind: FileKind::Dir,
                    size: 0,
                    mode: 0o40755,
                    mtime: 1,
                }],
            }),
            r#"{"id":"1","event":{"type":"dir","entries":[{"name":"d","kind":"dir","size":0,"mode":16877,"mtime":1}]}}"#,
        );
        for (kind, s) in [
            (FileKind::File, "file"),
            (FileKind::Dir, "dir"),
            (FileKind::Symlink, "symlink"),
            (FileKind::Other, "other"),
        ] {
            golden(&kind, &format!("\"{s}\""));
        }
    }

    #[test]
    fn misc_events_golden() {
        golden(&ev(EventKind::Ok {}), r#"{"id":"1","event":{"type":"ok"}}"#);
        golden(
            &ev(EventKind::TransferProgress { bytes: 1024 }),
            r#"{"id":"1","event":{"type":"transfer_progress","bytes":1024}}"#,
        );
        golden(
            &ev(EventKind::Pong {
                server_time: 1_700_000_000_123,
            }),
            r#"{"id":"1","event":{"type":"pong","server_time":1700000000123}}"#,
        );
        golden(
            &Event::error(CONNECTION_EVENT_ID, WireErrorCode::BadRequest, "not json"),
            r#"{"id":"","event":{"type":"error","code":"bad_request","message":"not json"}}"#,
        );
    }

    #[test]
    fn error_codes_golden() {
        for (code, s) in [
            (WireErrorCode::BadRequest, "bad_request"),
            (WireErrorCode::NotFound, "not_found"),
            (WireErrorCode::PermissionDenied, "permission_denied"),
            (WireErrorCode::TooLarge, "too_large"),
            (WireErrorCode::Timeout, "timeout"),
            (WireErrorCode::TooManyOps, "too_many_ops"),
            (WireErrorCode::Unauthorized, "unauthorized"),
            (WireErrorCode::TokenExpired, "token_expired"),
            (WireErrorCode::Internal, "internal"),
            (WireErrorCode::UnsupportedVersion, "unsupported_version"),
            (WireErrorCode::Cancelled, "cancelled"),
        ] {
            golden(&code, &format!("\"{s}\""));
        }
        assert_eq!(
            serde_json::from_str::<WireErrorCode>(r#""future_code""#).unwrap(),
            WireErrorCode::Unknown
        );
    }

    #[test]
    fn a_server_selects_the_name_the_client_offered() {
        // A new client offers both: the Templar name wins, in either order.
        assert_eq!(
            select_subprotocol(["tplr.sandbox.v1, basilica.sandbox.v1, bearer.a.b.c"]),
            Some(TPLR_SUBPROTOCOL)
        );
        assert_eq!(
            select_subprotocol(["basilica.sandbox.v1, bearer.x", "tplr.sandbox.v1"]),
            Some(TPLR_SUBPROTOCOL)
        );
        // An old client offers only the original name and gets it back.
        assert_eq!(
            select_subprotocol(["basilica.sandbox.v1, bearer.a.b.c"]),
            Some(SUBPROTOCOL)
        );
        assert_eq!(
            select_subprotocol(["tplr.sandbox.v1"]),
            Some(TPLR_SUBPROTOCOL)
        );
        // Names compare case-insensitively; the echo is the canonical name.
        assert_eq!(
            select_subprotocol(["Basilica.Sandbox.V1"]),
            Some(SUBPROTOCOL)
        );
        // Neither name: nothing; a bearer entry is never selected.
        assert_eq!(select_subprotocol(["bearer.tplr.sandbox.v1"]), None);
        assert_eq!(
            select_subprotocol(["basilica.sandbox.v2, tplr.sandbox.v2"]),
            None
        );
        assert_eq!(select_subprotocol(std::iter::empty()), None);
        assert!(is_v1_subprotocol(" tplr.sandbox.v1 "));
        assert!(is_v1_subprotocol("basilica.sandbox.v1"));
        assert!(!is_v1_subprotocol("bearer.abc"));
    }

    #[test]
    fn a_client_offers_both_names_then_the_token() {
        assert_eq!(
            client_subprotocol_offer("a.b.c"),
            "tplr.sandbox.v1, basilica.sandbox.v1, bearer.a.b.c"
        );
        // An old server that knows only the original name finds it.
        let offer = client_subprotocol_offer("t");
        assert!(offer.split(',').any(|p| p.trim() == SUBPROTOCOL));
    }

    #[test]
    fn constants_match_the_contract() {
        assert_eq!(SUBPROTOCOL, "basilica.sandbox.v1");
        assert_eq!(TPLR_SUBPROTOCOL, "tplr.sandbox.v1");
        assert_eq!(SUBPROTOCOLS, ["tplr.sandbox.v1", "basilica.sandbox.v1"]);
        assert_eq!(WS_PATH, "/v1/ws");
        assert_eq!(MAX_CONCURRENT_OPS, 16);
        assert_eq!(DEFAULT_EXEC_TIMEOUT_SECONDS, 600);
        assert_eq!(DEFAULT_MAX_OUTPUT_BYTES, 1 << 20);
        assert_eq!(MAX_OUTPUT_BYTES, 16 << 20);
        assert_eq!(MAX_TRANSFER_BYTES, 5 << 30);
        assert_eq!(CLOSE_TOKEN_EXPIRED, 4001);
    }
}
