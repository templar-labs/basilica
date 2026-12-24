"""tplr.sandbox contract tests against the COMPILED core: a stdlib HTTP
server receives what the Rust client actually sends for the sandbox control
plane (paths, Idempotency-Key, bodies, auth) and returns API-shaped
responses, including the error envelope.

Requires the built extension (maturin develop / the installed wheel).
"""

import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

tplr = pytest.importorskip("tplr")
pytest.importorskip("tplr._basilica")

from tplr.exceptions import (  # noqa: E402
    AuthenticationError,
    AuthorizationError,
    InsufficientBalanceError,
    SandboxError,
    SandboxNotFound,
    ValidationError,
)

SB = "sb-0123456789abcdef"
TOKEN = "sbt_secret_value_never_printed"


def sandbox(phase="running", **extra):
    body = {
        "id": SB,
        "profile": "agent",
        "phase": phase,
        "image": "img@sha256:00",
        "cpu": "1",
        "memory": "2Gi",
        "ephemeral_storage": "10Gi",
        "network": "none",
        "ttl_seconds": 3600,
        "host": f"{SB}.sandbox.example.com",
        "created_at": "2026-11-06T00:00:00Z",
        "expires_at": "2026-11-06T01:00:00Z",
    }
    body.update(extra)
    return body


def envelope(code, message, request_id="req-1"):
    return {"error": {"code": code, "message": message, "request_id": request_id}}


class _Recorder(BaseHTTPRequestHandler):
    requests: list = []
    responses: list = []

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        _Recorder.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "idempotency": self.headers.get("Idempotency-Key"),
                "body": json.loads(raw) if raw else None,
            }
        )
        status, resp = _Recorder.responses.pop(0) if _Recorder.responses else (204, None)
        payload = b"" if resp is None else json.dumps(resp).encode()
        self.send_response(status)
        if payload:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_DELETE = _handle

    def log_message(self, *_):
        pass


@pytest.fixture()
def server():
    _Recorder.requests = []
    _Recorder.responses = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield tplr.TemplarClient(base_url=base, api_key="test-key").sandboxes, _Recorder
    httpd.shutdown()
    httpd.server_close()


def test_create_sends_the_contract_and_drops_the_token(server):
    sandboxes, rec = server
    rec.responses = [
        (201, dict(sandbox(phase="pending"), token=TOKEN, token_expires_at="2026-11-06T00:15:00Z"))
    ]
    sb = asyncio.run(
        sandboxes.create(cpu="2", idle_timeout_seconds=None, env={"A": "1"}, idempotency_key="key-1")
    )
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("POST", "/v1/sandboxes")
    assert r["auth"] == "Bearer test-key"
    assert r["idempotency"] == "key-1"
    assert r["body"] == {"cpu": "2", "idle_timeout_seconds": None, "env": {"A": "1"}}
    assert sb.id == SB and sb.phase == "pending"
    assert TOKEN not in repr(sb) and TOKEN not in json.dumps(sb.raw)


def test_list_follows_cursors(server):
    sandboxes, rec = server
    rec.responses = [
        (200, {"sandboxes": [sandbox()], "next_cursor": "c2"}),
        (200, {"sandboxes": [sandbox(id="sb-00000000000000ff")]}),
    ]
    ids = [s.id for s in sandboxes.sync.list(job_id="job 1")]
    assert ids == [SB, "sb-00000000000000ff"]
    first, second = rec.requests
    assert first["path"] == "/v1/sandboxes?job_id=job%201"
    assert second["path"] == "/v1/sandboxes?job_id=job%201&cursor=c2"


def test_get_delete_and_delete_by_job(server):
    sandboxes, rec = server
    rec.responses = [(200, sandbox()), (204, None), (200, {"deleted": 4})]
    sync = sandboxes.sync
    assert sync.get(SB).is_running
    sync.delete(SB)
    assert sync.delete_by_job("job-1") == 4
    assert [(r["method"], r["path"]) for r in rec.requests] == [
        ("GET", f"/v1/sandboxes/{SB}"),
        ("DELETE", f"/v1/sandboxes/{SB}"),
        ("DELETE", "/v1/sandboxes?job_id=job-1"),
    ]


def test_token_is_redacted_until_revealed(server):
    sandboxes, rec = server
    rec.responses = [
        (200, {"token": TOKEN, "expires_at": "2026-11-06T00:15:00Z", "host": f"{SB}.sandbox.example.com"}),
        (204, None),
    ]
    token = sandboxes.sync.token(SB, scopes=["exec"], ttl_seconds=300)
    assert TOKEN not in repr(token) and TOKEN not in str(token)
    assert "redacted" in repr(token)
    assert token.reveal() == TOKEN
    assert token.host == f"{SB}.sandbox.example.com"
    assert token.expires_at.startswith("2026-11-06T00:15:00")
    sandboxes.sync.revoke_tokens(SB)
    first, second = rec.requests
    assert (first["path"], first["body"]) == (
        f"/v1/sandboxes/{SB}/token",
        {"scopes": ["exec"], "ttl_seconds": 300},
    )
    assert second["path"] == f"/v1/sandboxes/{SB}/token/revoke"


@pytest.mark.parametrize(
    "status,body,exc",
    [
        (402, envelope("insufficient_balance", "add credits"), InsufficientBalanceError),
        (404, envelope("not_found", "no such sandbox", "req-404"), SandboxNotFound),
        (403, envelope("forbidden", "missing scope"), AuthorizationError),
        (400, envelope("image_not_allowed", "nope"), ValidationError),
        (503, envelope("sandbox_cluster_unavailable", "later"), SandboxError),
        (500, envelope("brand_new_code", "?"), SandboxError),
    ],
)
def test_error_envelope_maps_to_exceptions(server, status, body, exc):
    sandboxes, rec = server
    rec.responses = [(status, body)]
    with pytest.raises(exc) as info:
        sandboxes.sync.get(SB)
    if status == 404:
        assert info.value.request_id == "req-404"
        assert info.value.code == "not_found"
    if status == 503:
        assert info.value.retryable


def test_invalid_ids_are_refused_before_any_request(server):
    sandboxes, rec = server
    with pytest.raises(ValidationError):
        sandboxes.sync.get("../../etc")
    assert rec.requests == []


def test_connect_refuses_a_token_for_a_foreign_host(server):
    """The API-reported host must be exactly <id>.<domain>; otherwise the
    session refuses before opening any data-plane connection."""
    sandboxes, rec = server
    rec.responses = [
        (200, {"token": TOKEN, "expires_at": "2099-01-01T00:00:00Z", "host": "evil.example.net"})
    ]
    with pytest.raises(ValidationError) as info:
        sandboxes.sync.connect(SB, domain="sandbox.example.com", connect_timeout=2)
    assert TOKEN not in str(info.value)
    assert [r["path"] for r in rec.requests] == [f"/v1/sandboxes/{SB}/token"]


def test_connect_loopback_endpoint_sends_validated_host_header(server):
    """loopback_endpoint dials plain ws:// to loopback with the validated
    <id>.<domain> in Host and refuses non-loopback destinations."""
    sandboxes, rec = server
    with pytest.raises(ValidationError):
        sandboxes.sync.connect(
            SB,
            domain="sandbox.example.com",
            loopback_endpoint=("10.0.0.1", 8443),
            connect_timeout=2,
        )
    assert rec.requests == []

    received = []
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5.0)
    port = listener.getsockname()[1]

    def accept_one():
        try:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5.0)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                received.append(data.decode("utf-8", errors="replace"))
                conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
        finally:
            listener.close()

    t = threading.Thread(target=accept_one, daemon=True)
    t.start()
    rec.responses = [
        (
            200,
            {
                "token": TOKEN,
                "expires_at": "2099-01-01T00:00:00Z",
                "host": f"{SB}.sandbox.example.com",
            },
        )
    ]
    with pytest.raises((AuthenticationError, SandboxError)):
        sandboxes.sync.connect(
            SB,
            domain="sandbox.example.com",
            loopback_endpoint=("127.0.0.1", port),
            connect_timeout=5,
        )
    t.join(timeout=5.0)
    assert len(received) == 1
    req = received[0]
    lines = req.split("\r\n")
    assert lines[0] == "GET /v1/ws HTTP/1.1"
    assert TOKEN not in lines[0]
    headers = {
        k.strip().lower(): v.strip()
        for line in lines[1:]
        if ":" in line
        for k, v in [line.split(":", 1)]
    }
    assert headers["host"] == f"{SB}.sandbox.example.com"
    offered = [p.strip() for p in headers["sec-websocket-protocol"].split(",")]
    # Both names of v1, the Templar name first, so an old server still finds its name.
    assert offered[:2] == ["tplr.sandbox.v1", "basilica.sandbox.v1"]
    assert TOKEN in headers["sec-websocket-protocol"]


def test_wait_running_fails_on_a_terminal_phase(server):
    sandboxes, rec = server
    rec.responses = [(200, sandbox(phase="starting")), (200, sandbox(phase="failed", reason="ImagePull"))]
    with pytest.raises(SandboxError):
        sandboxes.sync.wait_running(SB, timeout=10, poll_interval=0.01)
    assert len(rec.requests) == 2
