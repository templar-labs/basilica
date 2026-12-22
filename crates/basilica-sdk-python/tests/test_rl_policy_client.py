"""basilica.rl policy-registry contract tests (#1666), run against the
COMPILED core transport — the same Recorder pattern as test_rl_client.py:
a real stdlib HTTP server receives what the Rust client actually sends,
asserting the exact wire shapes the server's deny-unknown-fields DTOs
enforce (key casing, credential passthrough, omitted-vs-null parent, auth
header, path interpolation).

Requires the built extension (maturin develop / the installed wheel);
skipped cleanly where only the pure-python tree is on the path.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

basilica = pytest.importorskip("basilica")
pytest.importorskip("basilica._basilica")


class _Recorder(BaseHTTPRequestHandler):
    requests: list = []
    responses: list = []

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        _Recorder.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        status, resp = (
            _Recorder.responses.pop(0) if _Recorder.responses else (200, {})
        )
        payload = json.dumps(resp).encode()
        self.send_response(status)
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
    yield f"http://127.0.0.1:{httpd.server_address[1]}", _Recorder
    httpd.shutdown()
    httpd.server_close()


def rl(base):
    return basilica.BasilicaClient(base_url=base, api_key="test-key").rl


_POLICY_RESP = {
    "policyUid": "uid-1",
    "effectivePrefix": "policies/uid-1/",
}


def test_create_policy_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _POLICY_RESP)]
    out = rl(base).create_policy(
        "math-policy",
        repo="Qwen/Qwen2.5-7B-Instruct",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        bucket="my-weights",
        endpoint="https://acc.r2.cloudflarestorage.com",
        access_key_id="AK",
        secret_access_key="SK",
    )
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("POST", "/rl/policies")
    assert r["auth"] == "Bearer test-key"
    assert r["body"] == {
        "name": "math-policy",
        "baseModel": {
            "repo": "Qwen/Qwen2.5-7B-Instruct",
            "commit": "a" * 40,
            "tokenizerDigest": "sha256:" + "b" * 64,
        },
        "updateFormat": "pulse-bf16-v1",
        "storage": {
            "backend": "r2",
            "bucket": "my-weights",
            "endpoint": "https://acc.r2.cloudflarestorage.com",
            "accessKeyId": "AK",
            "secretAccessKey": "SK",
        },
    }
    assert out["effectivePrefix"] == "policies/uid-1/"


def test_create_policy_with_referenced_secret_omits_inline_keys(server):
    base, rec = server
    rec.responses = [(200, _POLICY_RESP)]
    rl(base).create_policy(
        "math-policy",
        repo="r",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        bucket="b",
        endpoint="https://e.example",
        credentials_secret="my-secret",
    )
    body = rec.requests[0]["body"]
    assert body["storage"]["credentialsSecret"] == "my-secret"
    assert "accessKeyId" not in body["storage"], "absent keys must be OMITTED"
    assert "secretAccessKey" not in body["storage"]
    assert "directFetch" not in body["storage"], "no direct_fetch = OMITTED"


def test_create_policy_direct_fetch_reaches_the_wire(server):
    """#3088: the block must survive the compiled core's request type. It
    used to be parsed away there, so no SDK caller could turn it on."""
    base, rec = server
    rec.responses = [(200, _POLICY_RESP)]
    direct = {"mode": "on", "signer": "static-dedicated", "dedicatedReadOnlyKey": True}
    rl(base).create_policy(
        "math-policy",
        repo="r",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        bucket="b",
        endpoint="https://e.example",
        credentials_secret="my-secret",
        direct_fetch=direct,
    )
    body = rec.requests[0]["body"]
    assert body["storage"]["directFetch"] == {
        "mode": "on",
        "signer": "static-dedicated",
        "dedicatedReadOnlyKey": True,
        "egressCostAcknowledged": False,
    }
    assert direct == {
        "mode": "on",
        "signer": "static-dedicated",
        "dedicatedReadOnlyKey": True,
    }, "caller's dict untouched"


@pytest.mark.parametrize("bad", ["on", ["on"], True])
def test_create_policy_direct_fetch_must_be_a_mapping(server, bad):
    base, rec = server
    with pytest.raises(ValueError, match="direct_fetch must be a dict"):
        rl(base).create_policy(
            "math-policy",
            repo="r",
            commit="a" * 40,
            tokenizer_digest="sha256:" + "b" * 64,
            bucket="b",
            endpoint="https://e.example",
            credentials_secret="my-secret",
            direct_fetch=bad,
        )
    assert rec.requests == [], "an invalid block never reaches the wire"


def test_create_revision_wire_shape_anchor_omits_parent(server):
    base, rec = server
    rec.responses = [
        (200, {"revision": "step-0000", "state": "Validated", "submittedAt": "t"})
    ]
    core_body = {
        "revision": "step-0000",
        "artifact": {
            "uri": "s3://my-weights/policies/uid-1/step-0000/anchor.safetensors",
            "sha256": "c" * 64,
        },
        "expectedStateDigest": "xxh3_128:" + "d" * 32,
    }
    client = basilica.BasilicaClient(base_url=base, api_key="test-key")
    json.loads(client.rl._core.rl_create_revision("math-policy", json.dumps(core_body)))
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("POST", "/rl/policies/math-policy/revisions")
    assert r["body"] == core_body
    assert "parentRevision" not in r["body"]


def test_get_revision_path_and_parse(server):
    base, rec = server
    rec.responses = [
        (
            200,
            {
                "revision": "step-0001",
                "parentRevision": "step-0000",
                "state": "Loading",
                "submittedAt": "t",
            },
        )
    ]
    out = rl(base).get_revision("math-policy", "step-0001")
    (r,) = rec.requests
    assert (r["method"], r["path"]) == (
        "GET",
        "/rl/policies/math-policy/revisions/step-0001",
    )
    assert out["state"] == "Loading"
    assert out["parentRevision"] == "step-0000"


def test_get_revision_keeps_probes_and_omits_them_when_absent(server):
    # The compiled core deserializes into a typed struct and re-serializes
    # it, so a field the struct lacks would be dropped before Python.
    base, rec = server
    probes = {
        "status": "warn",
        "k3Max": 0.0012,
        "worstReplica": "pod-b",
        "replicas": [
            {
                "replica": "pod-b",
                "status": "warn",
                "tokens": 512,
                "k3": 0.0012,
                "k1": -0.0004,
                "maxAbs": 0.41,
                "clipFrac": 0.004,
                "observedAt": "2026-10-07T08:49:23Z",
            }
        ],
    }
    rec.responses = [
        (
            200,
            {
                "revision": "step-0002",
                "state": "Active",
                "submittedAt": "t",
                "probes": probes,
            },
        ),
        (200, {"revision": "step-0003", "state": "Active", "submittedAt": "t"}),
    ]
    out = rl(base).get_revision("math-policy", "step-0002")
    assert out["probes"] == probes
    out = rl(base).get_revision("math-policy", "step-0003")
    assert "probes" not in out


def test_revision_grammar_refused_client_side(server):
    base, rec = server
    client = basilica.BasilicaClient(base_url=base, api_key="test-key")
    bad = {
        "revision": "../escape",
        "artifact": {"uri": "s3://b/k", "sha256": "c" * 64},
        "expectedStateDigest": "xxh3_128:" + "d" * 32,
    }
    with pytest.raises(ValueError, match="letter-or-digit edges"):
        client.rl._core.rl_create_revision("math-policy", json.dumps(bad))
    assert rec.requests == [], "an invalid revision must never reach the wire"


def test_delete_policy_wire_shape(server):
    base, rec = server
    rec.responses = [(200, {"name": "math-policy"})]
    rl(base).delete_policy("math-policy")
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("DELETE", "/rl/policies/math-policy")


def test_get_policy_wire_shape(server):
    base, rec = server
    rec.responses = [
        (
            200,
            {
                "name": "math-policy",
                "policyUid": "uid-1",
                "effectivePrefix": "policies/uid-1/",
                "repo": "Qwen/Qwen2.5-7B-Instruct",
                "commit": "a" * 40,
                "updateFormat": "pulse-bf16-v1",
                "totalRevisions": 2,
                "latestRevision": "step-0001",
            },
        )
    ]
    out = rl(base).get_policy("math-policy")
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("GET", "/rl/policies/math-policy")
    assert r["auth"] == "Bearer test-key"
    assert out["effectivePrefix"] == "policies/uid-1/"
    assert out["latestRevision"] == "step-0001"


_SESSION_RESP = {
    "sessionUid": "0b5e7a2e-1c1c-4a6c-9f6d-2f9f6b1e7a10",
    "url": "https://s-01bc.rollouts.basilica.ai",
    "token": "one-time-token",
    "state": "starting",
}


def test_create_session_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    out = rl(base).create_session(
        "math-policy", gpu_model="H100", gpu_count=4, replicas=2
    )
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("POST", "/rl/rollout-sessions")
    assert r["body"] == {
        "policy": "math-policy",
        "fleet": {"replicas": 2, "gpu": {"model": "H100", "count": 4}},
    }
    assert "activation" not in r["body"], "default async = OMITTED, not sent"
    assert "memoryGib" not in r["body"], "default sizing = OMITTED, not sent"
    assert "cpuCores" not in r["body"], "default sizing = OMITTED, not sent"
    assert out["token"] == "one-time-token"


def test_create_session_memory_gib_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session(
        "math-policy", gpu_model="H200", gpu_count=1, memory_gib=90
    )
    (r,) = rec.requests
    assert r["body"] == {
        "policy": "math-policy",
        "fleet": {"replicas": 1, "gpu": {"model": "H200", "count": 1}},
        "memoryGib": 90,
    }


@pytest.mark.parametrize("bad", [0, -1, 1025, 90.0, "90", True])
def test_create_session_memory_gib_refused_client_side(server, bad):
    base, rec = server
    with pytest.raises(ValueError, match="memory_gib must be an int from 1 to 1024"):
        rl(base).create_session(
            "math-policy", gpu_model="H200", gpu_count=1, memory_gib=bad
        )
    assert rec.requests == [], "an invalid memory_gib never reaches the wire"


def test_create_session_cpu_cores_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session(
        "math-policy", gpu_model="H200", gpu_count=1, cpu_cores=32
    )
    (r,) = rec.requests
    assert r["body"] == {
        "policy": "math-policy",
        "fleet": {"replicas": 1, "gpu": {"model": "H200", "count": 1}},
        "cpuCores": 32,
    }


def test_create_session_cpu_and_memory_together(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session(
        "math-policy", gpu_model="H200", gpu_count=1, memory_gib=96, cpu_cores=1
    )
    (r,) = rec.requests
    assert r["body"]["memoryGib"] == 96
    assert r["body"]["cpuCores"] == 1


@pytest.mark.parametrize("bad", [0, -1, 129, 32.0, "32", True])
def test_create_session_cpu_cores_refused_client_side(server, bad):
    base, rec = server
    with pytest.raises(ValueError, match="cpu_cores must be an int from 1 to 128"):
        rl(base).create_session(
            "math-policy", gpu_model="H200", gpu_count=1, cpu_cores=bad
        )
    assert rec.requests == [], "an invalid cpu_cores never reaches the wire"


def test_create_session_serving_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    serving = {"probes": {"everyN": 4}, "sparseApply": True}
    rl(base).create_session(
        "math-policy", gpu_model="A100", gpu_count=1, serving=serving
    )
    (r,) = rec.requests
    assert r["body"] == {
        "policy": "math-policy",
        "fleet": {"replicas": 1, "gpu": {"model": "A100", "count": 1}},
        "serving": {"probes": {"everyN": 4}, "sparseApply": True},
    }
    assert serving == {"probes": {"everyN": 4}, "sparseApply": True}, "caller's dict untouched"


def test_create_session_omitted_serving_is_not_sent(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session("math-policy", gpu_model="A100", gpu_count=1)
    (r,) = rec.requests
    assert "serving" not in r["body"], "default serving = OMITTED, not sent"


@pytest.mark.parametrize("bad", ["sparseApply", ["sparseApply"], True, 1])
def test_create_session_serving_must_be_a_mapping(server, bad):
    base, rec = server
    with pytest.raises(ValueError, match="serving must be a dict"):
        rl(base).create_session(
            "math-policy", gpu_model="A100", gpu_count=1, serving=bad
        )
    assert rec.requests == [], "an invalid serving block never reaches the wire"


def test_get_and_delete_session_paths(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    rec.responses = [
        (200, {"sessionUid": uid, "state": "active", "policy": "math-policy",
               "url": _SESSION_RESP["url"]}),
        (200, {"sessionUid": uid}),
    ]
    assert rl(base).get_session(uid)["state"] == "active"
    rl(base).delete_session(uid)
    paths = [(r["method"], r["path"]) for r in rec.requests]
    assert paths == [
        ("GET", f"/rl/rollout-sessions/{uid}"),
        ("DELETE", f"/rl/rollout-sessions/{uid}"),
    ]


def test_session_id_grammar_refused_client_side(server):
    base, rec = server
    with pytest.raises(ValueError, match="session id"):
        rl(base).get_session("NOT_A_VALID/ID")
    assert rec.requests == [], "an invalid id never reaches the wire"


def test_session_usage_wire_shape(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    rec.responses = [
        (
            200,
            {
                "gpuHours": 332.0,
                "costUsd": 664.0,
                "promptTokens": 150,
                "completionTokens": 5000000,
                "samplingUtilization": 0.35,
                "effectiveCostPerMTok": 132.8,
                "replicasReporting": 2,
            },
        )
    ]
    out = rl(base).session_usage(uid)
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("GET", f"/rl/rollout-sessions/{uid}/usage")
    assert out["gpuHours"] == 332.0
    assert out["effectiveCostPerMTok"] == 132.8


def test_session_usage_cost_fields_stay_absent_when_server_omits(server):
    # The step-7 contract: no configured rate means the cost keys are
    # ABSENT — the SDK must not resurrect them as null.
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    rec.responses = [
        (
            200,
            {
                "gpuHours": 1.0,
                "promptTokens": 0,
                "completionTokens": 0,
                "samplingUtilization": 0.0,
                "replicasReporting": 0,
            },
        )
    ]
    out = rl(base).session_usage(uid)
    assert "costUsd" not in out
    assert "effectiveCostPerMTok" not in out


def test_session_usage_after_delete_passes_final_through(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    rec.responses = [
        (
            200,
            {
                "gpuHours": 4.0,
                "promptTokens": 5000,
                "completionTokens": 1000,
                "samplingUtilization": 0.5,
                "replicasReporting": 0,
                "unaccountedReplicaSeconds": 0.0,
                "final": True,
                "deletedAt": 1790190000,
            },
        )
    ]
    out = rl(base).session_usage(uid)
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("GET", f"/rl/rollout-sessions/{uid}/usage")
    assert out["final"] is True
    assert out["deletedAt"] == 1790190000


def test_delete_session_returns_usage_as_of_the_delete(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    usage = {
        "gpuHours": 1.0,
        "promptTokens": 3,
        "completionTokens": 2,
        "samplingUtilization": 0.1,
        "replicasReporting": 1,
        "final": False,
        "deletedAt": 1790190000,
    }
    rec.responses = [(200, {"sessionUid": uid, "usage": usage}), (200, {"sessionUid": uid})]
    out = rl(base).delete_session(uid)
    assert out["usage"] == usage
    # An older server sends only the uid: no usage key appears.
    assert rl(base).delete_session(uid) == {"sessionUid": uid}


_USAGE_LIST = {
    "sessions": [
        {
            "sessionUid": "s-1",
            "policy": "math",
            "createdAt": 1790100000,
            "usage": {
                "gpuHours": 4.0,
                "promptTokens": 5000,
                "completionTokens": 1000,
                "samplingUtilization": 0.5,
                "replicasReporting": 0,
                "final": True,
                "deletedAt": 1790190000,
            },
        }
    ],
    "totals": {
        "sessions": 1,
        "gpuHours": 4.0,
        "promptTokens": 5000,
        "completionTokens": 1000,
        "requests": 9,
        "unaccountedReplicaSeconds": 0.0,
    },
}


def test_list_usage_without_filters(server):
    base, rec = server
    rec.responses = [(200, _USAGE_LIST)]
    out = rl(base).list_usage()
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("GET", "/rl/usage")
    assert r["auth"] == "Bearer test-key"
    assert out == _USAGE_LIST
    assert "costUsd" not in out["totals"], "absent, never invented"


def test_list_usage_sends_since_and_policy(server):
    import datetime
    from urllib.parse import parse_qs, urlsplit

    base, rec = server
    rec.responses = [(200, _USAGE_LIST)] * 5
    client = rl(base)
    client.list_usage(since="2026-10-15T00:00:00Z", policy="math")
    client.list_usage(since=1790100000)
    client.list_usage(since=datetime.date(2026, 10, 15))
    client.list_usage(since=datetime.datetime(2026, 10, 15, 12, 0, 0))
    client.list_usage(
        since=datetime.datetime(2026, 10, 15, 14, 0, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
    )
    queries = [parse_qs(urlsplit(r["path"]).query) for r in rec.requests]
    assert all(urlsplit(r["path"]).path == "/rl/usage" for r in rec.requests)
    assert queries[0] == {"since": ["2026-10-15T00:00:00Z"], "policy": ["math"]}
    assert queries[1] == {"since": ["1790100000"]}
    assert queries[2] == {"since": ["2026-10-15"]}
    noon_utc = str(int(datetime.datetime(2026, 10, 15, 12, tzinfo=datetime.timezone.utc).timestamp()))
    assert queries[3] == {"since": [noon_utc]}, "a naive datetime is UTC"
    assert queries[4] == {"since": [noon_utc]}


def test_list_usage_rejects_bad_input_before_the_wire(server):
    base, rec = server
    with pytest.raises(TypeError):
        rl(base).list_usage(since=True)
    with pytest.raises(TypeError):
        rl(base).list_usage(since=[1])
    with pytest.raises(ValueError, match="DNS-1035"):
        rl(base).list_usage(policy="Not A Policy")
    assert rec.requests == []


def test_park_and_resume_paths(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    rec.responses = [
        (200, {"sessionUid": uid, "state": "parked"}),
        (200, {"sessionUid": uid, "state": "starting"}),
    ]
    assert rl(base).park_session(uid)["state"] == "parked"
    assert rl(base).resume_session(uid)["state"] == "starting"
    paths = [(r["method"], r["path"]) for r in rec.requests]
    assert paths == [
        ("POST", f"/rl/rollout-sessions/{uid}/park"),
        ("POST", f"/rl/rollout-sessions/{uid}/resume"),
    ]


@pytest.mark.parametrize("minutes", [0, 15, 60, 1440])
def test_create_session_idle_park_wire_shape(server, minutes):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session(
        "math-policy", gpu_model="H200", gpu_count=1, idle_park_after_minutes=minutes
    )
    (r,) = rec.requests
    assert r["body"]["idleParkAfterMinutes"] == minutes


def test_create_session_idle_park_omitted_by_default(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    rl(base).create_session("math-policy", gpu_model="H200", gpu_count=1)
    (r,) = rec.requests
    assert "idleParkAfterMinutes" not in r["body"], "the platform default applies"


@pytest.mark.parametrize("bad", [-1, 1, 14, 1441, 60.0, "60", True])
def test_create_session_idle_park_refused_client_side(server, bad):
    base, rec = server
    with pytest.raises(ValueError, match="idle_park_after_minutes must be 0"):
        rl(base).create_session(
            "math-policy", gpu_model="H200", gpu_count=1, idle_park_after_minutes=bad
        )
    assert rec.requests == []


def test_session_parked_reason(server):
    base, rec = server
    uid = _SESSION_RESP["sessionUid"]
    running = {"sessionUid": uid, "state": "active", "policy": "math-policy", "url": "https://x"}
    rec.responses = [
        (200, running),  # open_session reads the session's serving settings
        (200, {**running, "state": "parked", "parkedReason": "idle"}),
        (200, running),
    ]
    s = rl(base).open_session("https://x", "tok", session_uid=uid)
    assert s.parked_reason() == "idle"
    assert s.parked_reason() is None
    assert [(r["method"], r["path"]) for r in rec.requests] == [
        ("GET", f"/rl/rollout-sessions/{uid}"),
    ] * 3


def test_access_reads_the_callers_access(server):
    base, rec = server
    rec.responses = [
        (200, {"byot": "granted"}),
        (200, {"byot": "none", "detail": "BYOT is in beta and this account has no access yet (ByotAccessRequired). Ask us."}),
    ]
    client = rl(base)
    assert client.access() == {"byot": "granted"}
    out = client.access()
    assert out["byot"] == "none" and "ByotAccessRequired" in out["detail"]
    assert [(r["method"], r["path"]) for r in rec.requests] == [("GET", "/rl/access")] * 2
    assert all(r["auth"] == "Bearer test-key" for r in rec.requests)


def test_list_policies_wire_shape(server):
    base, rec = server
    payload = {
        "policies": [
            {
                "name": "chip-125b",
                "policyUid": "uid-1",
                "effectivePrefix": "policies/uid-1/",
                "repo": "Qwen/Qwen3.5-122B-A10B",
                "commit": "a" * 40,
                "updateFormat": "pulse-bf16-v1",
                "totalRevisions": 4,
                "latestRevision": "step-0003",
            }
        ]
    }
    rec.responses = [(200, payload)]
    out = rl(base).list_policies()
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("GET", "/rl/policies")
    assert r["auth"] == "Bearer test-key"
    assert out == payload


def test_list_sessions_wire_shape_and_policy_filter(server):
    from urllib.parse import parse_qs, urlsplit

    base, rec = server
    payload = {
        "sessions": [
            {
                "sessionUid": _SESSION_RESP["sessionUid"],
                "state": "active",
                "policy": "chip-125b",
                "url": _SESSION_RESP["url"],
                "serving": {
                    "logprobsMode": "raw",
                    "maxLogprobs": 20,
                    "routing": True,
                    "maxModelLen": 65536,
                    "languageModelOnly": True,
                    "expertParallel": True,
                    "gpuMemoryUtilization": 0.92,
                },
            }
        ]
    }
    rec.responses = [(200, payload), (200, payload)]
    client = rl(base)
    out_all = client.list_sessions()
    out_one = client.list_sessions(policy="chip-125b")
    assert out_all == payload
    assert out_one == payload
    assert rec.requests[0]["method"] == "GET"
    assert rec.requests[0]["path"] == "/rl/rollout-sessions"
    assert urlsplit(rec.requests[1]["path"]).path == "/rl/rollout-sessions"
    assert parse_qs(urlsplit(rec.requests[1]["path"]).query) == {"policy": ["chip-125b"]}


def test_list_sessions_rejects_invalid_policy_before_wire(server):
    base, rec = server
    with pytest.raises(ValueError, match="DNS-1035"):
        rl(base).list_sessions(policy="Bad Policy Name")
    assert rec.requests == []


def test_create_session_125b_flags_engine_and_placement_wire_shape(server):
    base, rec = server
    rec.responses = [(200, _SESSION_RESP)]
    serving_in = {"routing": True}
    rl(base).create_session(
        "chip-125b",
        gpu_model="H200",
        gpu_count=8,
        min_gpu_memory_gb=141,
        interconnect="SXM5",
        geo="EU",
        min_cuda_version="13.0",
        memory_gib=1024,
        engine={"vllm": "0.33"},
        serving=serving_in,
        max_model_len=65536,
        language_model_only=True,
        expert_parallel=True,
        gpu_memory_utilization=0.92,
    )
    (r,) = rec.requests
    assert r["body"] == {
        "policy": "chip-125b",
        "fleet": {
            "replicas": 1,
            "gpu": {
                "model": "H200",
                "count": 8,
                "minMemoryGb": 141,
                "interconnect": "SXM5",
                "geo": "EU",
                "minCudaVersion": "13.0",
            },
        },
        "memoryGib": 1024,
        "engine": {"vllm": "0.33"},
        "serving": {
            "routing": True,
            "maxModelLen": 65536,
            "languageModelOnly": True,
            "expertParallel": True,
            "gpuMemoryUtilization": 0.92,
        },
    }
    assert serving_in == {"routing": True}, "caller's serving dict untouched"


def test_create_session_125b_flags_refused_client_side(server):
    base, rec = server
    client = rl(base)
    with pytest.raises(ValueError, match="max_model_len"):
        client.create_session("p", gpu_model="H200", gpu_count=8, max_model_len=128)
    with pytest.raises(ValueError, match="max_model_len"):
        client.create_session("p", gpu_model="H200", gpu_count=8, max_model_len=True)
    with pytest.raises(ValueError, match="language_model_only"):
        client.create_session("p", gpu_model="H200", gpu_count=8, language_model_only="yes")
    with pytest.raises(ValueError, match="expert_parallel requires gpu_count >= 2"):
        client.create_session("p", gpu_model="H200", gpu_count=1, expert_parallel=True)
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        client.create_session("p", gpu_model="H200", gpu_count=8, gpu_memory_utilization=0.4)
    with pytest.raises(ValueError, match="engine must be a dict"):
        client.create_session("p", gpu_model="H200", gpu_count=8, engine="0.33")
    with pytest.raises(ValueError, match="not both"):
        client.create_session(
            "p",
            gpu_model="H200",
            gpu_count=8,
            serving={"maxModelLen": 32768},
            max_model_len=65536,
        )
    assert rec.requests == [], "invalid 125B args must never hit the wire"


def test_create_policy_managed_relay_wire_shape_and_storage_helper(server):
    from basilica.publisher import PolicyStorage

    base, rec = server
    managed_resp = {
        "policyUid": "uid-managed-1",
        "effectivePrefix": "policies/uid-managed-1/",
        "storage": {
            "endpoint": "https://s3-gw.basilica.ai",
            "bucket": "prod-rl-basilica",
            "prefix": "policies/uid-managed-1/",
            "accessKeyId": "MINTED_AK",
            "secretAccessKey": "MINTED_SK",
            "expiresAt": 1797900000,
        },
    }
    rec.responses = [(201, managed_resp)]
    out = rl(base).create_policy(
        "managed-125b",
        repo="Qwen/Qwen3.8-Flash-Next",
        commit="a" * 40,
        tokenizer_digest="sha256:" + "b" * 64,
        storage_mode="managed",
    )
    (r,) = rec.requests
    assert (r["method"], r["path"]) == ("POST", "/rl/policies")
    assert r["body"] == {
        "name": "managed-125b",
        "baseModel": {
            "repo": "Qwen/Qwen3.8-Flash-Next",
            "commit": "a" * 40,
            "tokenizerDigest": "sha256:" + "b" * 64,
        },
        "updateFormat": "pulse-bf16-v1",
        "storage": {"mode": "managed"},
    }
    assert out["storage"]["endpoint"] == "https://s3-gw.basilica.ai"
    storage = PolicyStorage.from_managed_policy(out)
    assert storage.bucket == "prod-rl-basilica"
    assert storage.endpoint == "https://s3-gw.basilica.ai"
    assert storage.region == "auto"
    assert storage.backend == "s3-compatible"
    assert storage.addressing == "path"
    assert storage.access_key_id == "MINTED_AK"
    assert storage.secret_access_key == "MINTED_SK"
    assert "MINTED_SK" not in repr(storage)
