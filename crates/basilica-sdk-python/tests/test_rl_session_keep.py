"""RlSessionClient on keep sessions (G2, ``serving.weightUpdate.mode:
"keep"``): revision spans, ``minRevision``, ``revisionPolicy`` and the cuts
a weight update answers with, against a scripted session endpoint. Drain
sessions and older servers must see exactly today's requests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from basilica import session as session_mod
from basilica.rl import RlNamespace
from basilica.session import (
    RETRYABLE_503_TYPES,
    GenerateResult,
    RevisionSpan,
    RlSessionClient,
    SessionServingError,
    SessionUnavailableError,
    StaleRevisionError,
)

KEEP = {"mode": "keep", "kv": "recompute"}
DRAIN = {"mode": "drain", "kv": "recompute"}


class _FakeSession(BaseHTTPRequestHandler):
    requests: list = []
    responses: list = []  # (status, dict) popped per request

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        _FakeSession.requests.append({"raw": raw, "body": json.loads(raw)})
        status, resp = _FakeSession.responses.pop(0) if _FakeSession.responses else (200, {})
        payload = json.dumps(resp).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


@pytest.fixture()
def server():
    _FakeSession.requests = []
    _FakeSession.responses = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSession)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", _FakeSession
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture()
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(session_mod.time, "sleep", slept.append)
    return slept


def _drain_answer():
    return {
        "servedRevision": "step-0042",
        "choices": [{"token_ids": [7, 8, 9], "logprobs": [-0.1, -0.2, -0.3]}],
        "usage": {"completion_tokens": 3},
    }


def _keep_answer(spans=None, served=None, admission="step-0041", **top):
    spans = spans if spans is not None else [
        [{"revision": "step-0041", "start": 0, "end": 2},
         {"revision": "step-0042", "start": 2, "end": 3}],
    ]
    def length(s):
        return s[-1]["end"] if s and isinstance(s[-1], dict) else 0

    answer = {
        "servedRevision": admission,
        "choices": [
            {"token_ids": list(range(length(s))), "logprobs": [-0.1] * length(s),
             "revisionSpans": s}
            for s in spans
        ],
        "servedRevisions": served if served is not None else ["step-0041", "step-0042"],
    }
    answer.update(top)
    return answer


def _err(status, kind):
    return (status, {"error": {"message": f"{kind}: details", "type": kind, "code": kind}})


# -- drain sessions and older servers: today's bytes ------------------------


@pytest.mark.parametrize("weight_update", [None, DRAIN])
def test_drain_requests_and_results_are_unchanged(server, weight_update):
    url, fake = server
    fake.responses = [(200, _drain_answer()), (200, _drain_answer())]
    today = RlSessionClient(url, "t")
    now = RlSessionClient(url, "t", weight_update=weight_update)
    a = today.generate(token_ids=[1, 2], n=2, seed=3, revision="step-0042")
    b = now.generate(token_ids=[1, 2], n=2, seed=3, revision="step-0042")
    assert fake.requests[0]["raw"] == fake.requests[1]["raw"]
    assert set(fake.requests[1]["body"]) == {
        "n", "max_tokens", "logprobs", "return_token_ids", "prompt", "seed", "revision"
    }
    assert a == b
    assert b.revision_spans == [] and b.served_revisions == [] and b.frozen_ms is None


def test_a_drain_session_never_gets_the_policy(server):
    url, fake = server
    fake.responses = [(200, _drain_answer())]
    client = RlSessionClient(url, "t", weight_update=DRAIN)
    client.generate(token_ids=[1], revision_policy="exact")
    assert "revisionPolicy" not in fake.requests[0]["body"], "drain is exact already"


def test_a_drain_session_takes_min_revision(server):
    # The consumer checks minRevision on drain sessions too and names the
    # one revision that sampled the answer.
    url, fake = server
    fake.responses = [
        (200, {**_drain_answer(), "servedRevisions": ["step-0042"]}),
        _err(409, "StaleRevision"),
        (200, {**_drain_answer(), "servedRevisions": [None]}),
    ]
    client = RlSessionClient(url, "t", weight_update=DRAIN)
    out = client.generate(token_ids=[1], min_revision="step-0041")
    body = fake.requests[0]["body"]
    assert body["minRevision"] == "step-0041"
    assert "return_revision_spans" not in body and "revisionPolicy" not in body
    assert out.served_revisions == ["step-0042"] and out.revision_spans == []
    with pytest.raises(StaleRevisionError):
        client.generate(token_ids=[1], min_revision="step-0043")
    with pytest.raises(SessionServingError, match="older than minRevision"):
        client.generate(token_ids=[1], min_revision="step-0041")


def test_a_drain_server_that_ignores_min_revision_fails_closed(server):
    url, fake = server
    fake.responses = [(200, _drain_answer())]
    client = RlSessionClient(url, "t", weight_update=DRAIN)
    with pytest.raises(SessionServingError, match="minRevision was not checked"):
        client.generate(token_ids=[1], min_revision="step-0042")


def test_ignored_keep_fields_fail_closed(server):
    # A drain session or an older server forwards our fields to vLLM, which
    # ignores them: no servedRevisions marker comes back.
    url, fake = server
    fake.responses = [(200, _drain_answer()), (200, _drain_answer())]
    client = RlSessionClient(url, "t")
    with pytest.raises(SessionServingError, match="ignored the keep-mode fields"):
        client.generate(token_ids=[1], min_revision="step-0042")
    with pytest.raises(SessionServingError, match="ignored the keep-mode fields"):
        client.generate(token_ids=[1], return_revision_spans=True)


# -- keep sessions -----------------------------------------------------------


def test_a_keep_session_asks_for_spans_and_parses_them(server):
    url, fake = server
    fake.responses = [(200, _keep_answer(frozenMs=700, weightUpdate=KEEP))]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    out = client.generate(token_ids=[1, 2], min_revision="step-0041",
                          revision_policy="straddle", return_serving_info=True)
    body = fake.requests[0]["body"]
    assert body["return_revision_spans"] is True
    assert body["minRevision"] == "step-0041"
    assert body["revisionPolicy"] == "straddle"
    assert isinstance(out, GenerateResult)
    assert out.served_revision == "step-0041"
    assert out.revision_spans == [[RevisionSpan("step-0041", 0, 2), RevisionSpan("step-0042", 2, 3)]]
    assert out.served_revisions == ["step-0041", "step-0042"]
    assert out.frozen_ms == 700
    with pytest.raises(Exception):
        out.revision_spans[0][0].start = 1  # frozen


def test_explicit_false_omits_spans_and_base_spans_parse(server):
    url, fake = server
    base = _keep_answer(spans=[[{"revision": None, "start": 0, "end": 1}], []],
                        served=[None], admission=None)
    fake.responses = [_err(400, "RevisionSpansRequired"), (200, base)]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(SessionServingError, match="RevisionSpansRequired"):
        client.generate(token_ids=[1], return_revision_spans=False)
    assert "return_revision_spans" not in fake.requests[0]["body"]
    assert len(fake.requests) == 1, "an explicit False is not overridden"
    out = client.generate(token_ids=[[1], [2]])
    assert out.revision_spans == [[RevisionSpan(None, 0, 1)], []]
    assert out.served_revisions == [None]


def test_a_url_only_client_learns_keep_from_the_refusal(server):
    url, fake = server
    fake.responses = [_err(400, "RevisionSpansRequired"), (200, _keep_answer()),
                      (200, _keep_answer())]
    client = RlSessionClient(url, "t")
    out = client.generate(token_ids=[1, 2], seed=5)
    first, second = fake.requests[0]["body"], fake.requests[1]["body"]
    assert "return_revision_spans" not in first
    assert second == {**first, "return_revision_spans": True}
    assert len(out.revision_spans) == 1
    client.generate(token_ids=[1, 2])
    assert fake.requests[2]["body"]["return_revision_spans"] is True, "remembered"
    assert client.weight_update is None, "the read mode is not invented"


@pytest.mark.parametrize(
    "spans,served,match",
    [
        ([[{"revision": "step-0041", "start": 1, "end": 3}]], None, "not contiguous"),
        ([[{"revision": "step-0041", "start": 0, "end": 2},
           {"revision": "step-0042", "start": 3, "end": 4}]], None, "not contiguous"),
        ([[{"revision": "step-0041", "start": 0, "end": 0}]], None, "not contiguous"),
        ([[{"revision": "step-0042", "start": 0, "end": 1},
           {"revision": "step-0041", "start": 1, "end": 2}]], None, "commit order"),
        ([[{"revision": "step-0040", "start": 0, "end": 1}]], None, "not in servedRevisions"),
        ([[{"revision": "step-0041", "start": "0", "end": 1}]], None, "malformed"),
        ([["step-0041"]], None, "not an object"),
        ([[{"revision": "step-0041", "start": 0, "end": 1}]], "step-0041", "malformed servedRevisions"),
        ([[{"revision": "step-0041", "start": 0, "end": 1}]], ["step-0041", "step-0041"],
         "malformed servedRevisions"),
    ],
)
def test_bad_spans_fail_closed(server, spans, served, match):
    url, fake = server
    answer = _keep_answer(spans=spans)
    if served is not None:
        answer["servedRevisions"] = served
    fake.responses = [(200, answer)]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(SessionServingError, match=match):
        client.generate(token_ids=[1])


def test_spans_must_cover_every_token_of_every_choice(server):
    url, fake = server
    short = _keep_answer()
    short["choices"][0]["token_ids"].append(99)
    missing = _keep_answer()
    missing["choices"].append({"token_ids": [1], "logprobs": [-0.1]})
    fake.responses = [(200, short), (200, missing)]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(SessionServingError, match="cover 3 tokens, the choice has 4"):
        client.generate(token_ids=[1])
    with pytest.raises(SessionServingError, match="choice 1: missing"):
        client.generate(token_ids=[1], n=2)


@pytest.mark.parametrize(
    "served",
    [[None, "step-0041"], ["step-0040", "step-0041"]],
)
def test_revisions_older_than_min_revision_fail_closed(server, served):
    url, fake = server
    spans = [[{"revision": served[0], "start": 0, "end": 1},
              {"revision": served[1], "start": 1, "end": 2}]]
    fake.responses = [(200, _keep_answer(spans=spans, served=served))]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(SessionServingError, match="older than minRevision"):
        client.generate(token_ids=[1], min_revision="step-0041")


def test_an_exact_request_that_straddled_fails_closed(server):
    url, fake = server
    fake.responses = [(200, _keep_answer()),
                      (200, _keep_answer(spans=[[{"revision": "step-0041", "start": 0, "end": 2}]],
                                         served=["step-0041"]))]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(SessionServingError, match="exact request straddled"):
        client.generate(token_ids=[1], revision_policy="exact")
    out = client.generate(token_ids=[1], revision_policy="exact")
    assert fake.requests[1]["body"]["revisionPolicy"] == "exact"
    assert out.revision_spans == [[RevisionSpan("step-0041", 0, 2)]]


def test_min_revision_not_met_is_a_stale_revision(server, no_sleep):
    url, fake = server
    fake.responses = [_err(409, "StaleRevision")]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    with pytest.raises(StaleRevisionError):
        client.generate(token_ids=[1], min_revision="step-0099")
    assert len(fake.requests) == 1 and no_sleep == []


@pytest.mark.parametrize("kind", ["EngineFault", "RevisionRolledBack", "WeightUpdateTimeout", "EngineStarting"])
def test_cuts_are_retried_with_the_same_fields(server, no_sleep, kind):
    assert kind in RETRYABLE_503_TYPES
    url, fake = server
    fake.responses = [_err(503, kind), _err(503, kind), (200, _keep_answer())]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    out = client.generate(token_ids=[1], min_revision="step-0041", revision_policy="straddle")
    assert len(fake.requests) == 3 and len(no_sleep) == 2
    assert all(r["raw"] == fake.requests[0]["raw"] for r in fake.requests), (
        "minRevision and the spans flag ride every retry"
    )
    assert out.served_revisions == ["step-0041", "step-0042"]


def test_cuts_past_the_budget_raise_unavailable(server, no_sleep):
    url, fake = server
    fake.responses = [_err(503, "RevisionRolledBack")] * 3
    client = RlSessionClient(url, "t", weight_update=KEEP, retry_budget_s=0)
    with pytest.raises(SessionUnavailableError) as e:
        client.generate(token_ids=[1])
    assert e.value.error_type == "RevisionRolledBack"
    assert len(fake.requests) == 1


def test_argument_validation():
    client = RlSessionClient("http://127.0.0.1:9", "t", weight_update=KEEP)
    with pytest.raises(ValueError, match="revision_policy"):
        client.generate(token_ids=[1], revision_policy="atMost")
    with pytest.raises(ValueError, match="min_revision"):
        client.generate(token_ids=[1], min_revision="")
    with pytest.raises(ValueError, match="return_revision_spans"):
        client.generate(token_ids=[1], return_revision_spans="yes")
    with pytest.raises(ValueError, match="weight_update"):
        RlSessionClient("http://127.0.0.1:9", "t", weight_update="keep")


# -- trajectories -------------------------------------------------------------


def test_a_strict_trajectory_on_keep_runs_every_turn_exact(server):
    url, fake = server
    one = [[{"revision": "step-0041", "start": 0, "end": 2}]]
    fake.responses = [(200, _keep_answer(spans=one, served=["step-0041"])),
                      (200, _keep_answer(spans=one, served=["step-0041"]))]
    client = RlSessionClient(url, "t", weight_update=KEEP)
    traj = client.trajectory("strict")
    traj.generate(token_ids=[5, 6, 7])
    traj.generate(token_ids=[5, 6, 7, 0, 1, 8])
    assert [r["body"]["revisionPolicy"] for r in fake.requests] == ["exact", "exact"]
    assert fake.requests[1]["body"]["revision"] == "step-0041"
    assert traj.turns[1].revision_spans == [RevisionSpan("step-0041", 6, 8)]
    with pytest.raises(ValueError, match="conflicts"):
        traj.generate(token_ids=[1], revision_policy="straddle")


def test_a_strict_turn_that_straddled_is_refused(server):
    # A URL-only client learns keep mode on the first turn, which therefore
    # went out without the exact policy.
    url, fake = server
    fake.responses = [_err(400, "RevisionSpansRequired"), (200, _keep_answer())]
    traj = RlSessionClient(url, "t").trajectory("strict")
    with pytest.raises(StaleRevisionError, match="straddled"):
        traj.generate(token_ids=[1])
    assert traj.turns == []


def test_allow_switch_records_spans_in_sequence_positions(server):
    url, fake = server
    fake.responses = [(200, _keep_answer())]
    traj = RlSessionClient(url, "t", weight_update=KEEP).trajectory("allow_switch")
    traj.generate(token_ids=[9, 9])
    assert "revisionPolicy" not in fake.requests[0]["body"]
    assert traj.turns[0].token_range == (2, 5)
    assert traj.turns[0].revision_spans == [
        RevisionSpan("step-0041", 2, 4), RevisionSpan("step-0042", 4, 5)
    ]


# -- open_session reads the mode ---------------------------------------------


class _Core:
    def __init__(self, answer):
        self.answer = answer
        self.reads = []

    def rl_get_session(self, uid):
        self.reads.append(uid)
        if isinstance(self.answer, Exception):
            raise self.answer
        return json.dumps(self.answer)


@pytest.mark.parametrize(
    "answer,want",
    [
        ({"state": "active", "serving": {"weightUpdate": KEEP}}, KEEP),
        ({"state": "active", "serving": {"weightUpdate": DRAIN}}, DRAIN),
        ({"state": "active", "serving": {"logprobsMode": "raw"}}, None),
        ({"state": "active"}, None),
        (PermissionError("denied"), None),
    ],
)
def test_open_session_reads_the_weight_update_mode(answer, want):
    core = _Core(answer)
    client = RlNamespace(core).open_session("http://127.0.0.1:9", "t", session_uid="0b1c")
    assert client.weight_update == want
    assert core.reads == ["0b1c"]


def test_open_session_without_a_uid_reads_nothing():
    core = _Core({"serving": {"weightUpdate": KEEP}})
    client = RlNamespace(core).open_session("http://127.0.0.1:9", "t")
    assert client.weight_update is None and core.reads == []
