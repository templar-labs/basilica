"""BX2: an artifact upload survives a network outage without starting over.

Runs ``RlPolicyHandle._upload`` against the in-process fake store
(``_fake_s3.FakeStore``) with tiny parts (8 bytes). The section headers name
the requirements (BX2-R1..R11 in the upload-resume issue) each test covers.
"""

import base64
import hashlib
import importlib
import json
import logging
import threading

import pytest

pytest.importorskip("boto3")

from _fake_s3 import (  # noqa: E402
    FakeStore,
    client_error,
    read_timeout,
    unreachable,
)

from basilica import publisher  # noqa: E402
from basilica.publisher import PolicyStorage, RlPolicyHandle  # noqa: E402

PART = 8
KEY = "policies/uid-1/anchor-0/anchor.safetensors"
DATA = bytes(range(37))  # 5 parts: 4 x 8 bytes + 5


class Core:
    def rl_get_policy(self, name):
        return json.dumps(
            {"effectivePrefix": "policies/uid-1/", "repo": "Qwen/Qwen2.5-7B-Instruct", "commit": "deadbeef"}
        )


class Clock:
    """Fake monotonic clock: sleeping advances it."""

    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    # the old code sleeps through publisher.time (the time module)
    monkeypatch.setattr(publisher.time, "sleep", c.sleep)
    try:
        mp = importlib.import_module("basilica._multipart")
    except ImportError:  # the code before BX2
        mp = None
    if mp is not None:
        monkeypatch.setattr(mp, "time", c)
    return c


@pytest.fixture()
def small_parts(monkeypatch, clock):
    monkeypatch.setattr(publisher, "UPLOAD_PART_SIZE", PART)
    monkeypatch.setenv("BASILICA_UPLOAD_CONCURRENCY", "1")
    for env in ("BASILICA_UPLOAD_RESTARTS", "BASILICA_UPLOAD_STALL_S", "BASILICA_UPLOAD_CONTENT_MD5"):
        monkeypatch.delenv(env, raising=False)
    return clock


def _handle(store):
    h = RlPolicyHandle(Core(), "pol", storage=PolicyStorage(bucket="b", endpoint="https://acc.example"))
    h._s3 = store
    h._s3_complete_client = lambda: store
    return h


def _file(tmp_path, data=DATA, name="anchor.safetensors"):
    f = tmp_path / name
    f.write_bytes(data)
    return f


# -- BX2-R2/R3: resume after an outage, never re-send a confirmed part -------------------


def test_outage_resumes_the_same_upload_and_never_resends_a_part(tmp_path, small_parts):
    store = FakeStore()
    # part 3 reaches the bucket but its answer is lost (dead socket), then the
    # network is gone for part 4's attempts
    store.fault("upload_part", read_timeout(), part=3, land=True)
    store.fault("upload_part", unreachable(), part=4)
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    assert store.count("create_multipart_upload") == 1
    sends = store.sends()
    # parts 1-3 went once (3 was verified by its MD5 from ListParts), 4 twice
    assert [sends[n] for n in range(1, 6)] == [1, 1, 1, 2, 1]
    assert store.open_uploads(KEY) == []


def test_failed_round_waits_for_parts_in_flight(tmp_path, small_parts, monkeypatch):
    monkeypatch.setenv("BASILICA_UPLOAD_CONCURRENCY", "2")
    store = FakeStore()
    failed = threading.Event()

    def slow_part_one(n):
        if n == 1 and not failed.is_set():
            failed.wait(timeout=2)  # still in flight when part 2 fails
            threading.Event().wait(0.1)

    store.before_part = slow_part_one
    store.fault("upload_part", unreachable(), part=2, effect=lambda s: failed.set())
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    ev = store.events
    # the next round lists the parts only after part 1's request came back
    assert ev.index(("end", "upload_part", 1)) < ev.index(("end", "list_parts", None))
    assert store.sends()[1] == 1


# -- BX2-R5: an outage of fast failures is ridden out within the stall window -----------


def test_fast_failing_outage_does_not_give_up_inside_the_stall_window(tmp_path, small_parts):
    store = FakeStore()

    def outage(s):
        s.down = 12  # the next 12 requests fail at once (unreachable)

    store.fault("upload_part", unreachable(), part=3, effect=outage)
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    assert store.count("create_multipart_upload") == 1
    assert [store.sends()[n] for n in (1, 2)] == [1, 1]
    # well over BASILICA_UPLOAD_RESTARTS (3) rounds failed, each wait at most a minute
    assert len(small_parts.slept) > 3 and max(small_parts.slept) <= 60


def test_give_up_after_the_stall_aborts_later_through_the_cleanup_debt(tmp_path, small_parts, monkeypatch):
    monkeypatch.setenv("BASILICA_UPLOAD_STALL_S", "100")
    monkeypatch.setenv("BASILICA_UPLOAD_RESTARTS", "1")
    store = FakeStore()

    def long_outage(s):
        s.down = 10_000

    store.fault("upload_part", unreachable(), part=3, effect=long_outage)
    h = _handle(store)
    with pytest.raises(Exception, match="Could not connect"):
        h._upload(KEY, _file(tmp_path))
    assert store.open_uploads(KEY) == ["u1"]  # the abort could not reach the store
    store.down = 0  # the network is back; the trainer publishes again
    h._upload("policies/uid-1/patch-1/patch.pulsept", _file(tmp_path, b"tiny", "patch.pulsept"))
    assert store.open_uploads(KEY) == []


def test_count_only_when_the_stall_window_is_zero(tmp_path, small_parts, monkeypatch):
    monkeypatch.setenv("BASILICA_UPLOAD_STALL_S", "0")
    monkeypatch.setenv("BASILICA_UPLOAD_RESTARTS", "2")
    store = FakeStore()
    store.fault("upload_part", unreachable(), part=1, times=99)
    with pytest.raises(Exception, match="Could not connect"):
        _handle(store)._upload(KEY, _file(tmp_path))
    assert store.sends()[1] == 3  # the first round and 2 restarts
    assert store.count("create_multipart_upload") == 1  # each restart resumed the same upload
    assert store.open_uploads(KEY) == []


# -- BX2-R6: a completion that landed, InvalidPart ----------------------------------------


def test_completion_that_landed_while_its_answer_was_lost(tmp_path, small_parts):
    store = FakeStore()
    store.fault("complete_multipart_upload", read_timeout(), land=True)
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    assert store.count("create_multipart_upload") == 1
    assert set(store.sends().values()) == {1}


def test_invalid_part_is_repaired_by_sending_only_that_part(tmp_path, small_parts):
    store = FakeStore()

    def lose_part_two(s):
        for u in s.uploads.values():
            u["parts"].pop(2, None)

    store.fault(
        "complete_multipart_upload",
        client_error("InvalidPart", "CompleteMultipartUpload"),
        effect=lose_part_two,
    )
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    assert store.count("create_multipart_upload") == 1
    assert [store.sends()[n] for n in range(1, 6)] == [1, 2, 1, 1, 1]


# -- BX2-R7: no multipart left behind -----------------------------------------------------


def test_lost_create_answer_leaves_no_multipart_behind(tmp_path, small_parts):
    store = FakeStore()
    store.fault("create_multipart_upload", read_timeout(), land=True)  # u1 exists, unknown to us
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.body(KEY) == DATA
    assert store.open_uploads(KEY) == []


def test_sweep_aborts_strays_of_the_key_and_spares_other_keys(tmp_path, small_parts):
    store = FakeStore()
    stray = store.create_multipart_upload(Bucket="b", Key=KEY)["UploadId"]  # an earlier attempt
    other = store.create_multipart_upload(Bucket="b", Key=KEY + ".tmp")["UploadId"]
    _handle(store)._upload(KEY, _file(tmp_path))
    assert store.uploads[stray]["state"] == "aborted"
    assert store.open_uploads(KEY + ".tmp") == [other]


# -- BX2-R8: part size and Content-MD5 ----------------------------------------------------


def test_part_size_grows_past_the_part_limit(tmp_path, small_parts, monkeypatch):
    monkeypatch.setattr(publisher, "UPLOAD_MAX_PARTS", 4, raising=False)
    store = FakeStore()
    _handle(store)._upload(KEY, _file(tmp_path))  # 37 bytes in at most 4 parts: 10 bytes each
    assert store.body(KEY) == DATA
    assert max(store.sends()) == 4
    mp = importlib.import_module("basilica._multipart")
    mib = 2**20
    assert mp.part_size_for(61 * 10**9, 64 * mib) == 64 * mib
    assert mp.part_size_for(10_001 * 64 * mib, 64 * mib) == 65 * mib
    assert mp.part_size_for(360 * 10**9, 64 * mib) == 64 * mib  # 5,365 parts


def test_parts_carry_content_md5_unless_turned_off(tmp_path, small_parts, monkeypatch):
    store = FakeStore()
    _handle(store)._upload(KEY, _file(tmp_path))
    for n in range(1, 6):
        chunk = DATA[(n - 1) * PART:n * PART]
        assert store.md5_seen[n] == base64.b64encode(hashlib.md5(chunk).digest()).decode()
    monkeypatch.setenv("BASILICA_UPLOAD_CONTENT_MD5", "0")
    store = FakeStore()
    _handle(store)._upload(KEY, _file(tmp_path))
    assert set(store.md5_seen.values()) == {None}


# -- BX2-R10: concurrency -----------------------------------------------------------------


def test_concurrency_knob_sets_the_parts_in_flight(tmp_path, small_parts, monkeypatch):
    monkeypatch.setenv("BASILICA_UPLOAD_CONCURRENCY", "3")
    store = FakeStore()
    store.barrier = threading.Barrier(3)
    _handle(store)._upload(KEY, _file(tmp_path, bytes(48)))  # 6 parts
    assert store.max_inflight == 3
    assert store.body(KEY) == bytes(48)


# -- BX2-R1: timeouts ---------------------------------------------------------------------


def test_requests_time_out_fast_and_the_completion_slowly(monkeypatch):
    storage = PolicyStorage(bucket="b", endpoint="https://acc.example", access_key_id="a", secret_access_key="b")
    monkeypatch.delenv("BASILICA_UPLOAD_PART_TIMEOUT_S", raising=False)
    h = RlPolicyHandle(Core(), "pol", storage=storage)
    assert h._s3_client().meta.config.read_timeout == 60
    assert h._s3_complete_client().meta.config.read_timeout == publisher.UPLOAD_READ_TIMEOUT_S == 900
    assert h._s3_complete_client() is not h._s3_complete_client()  # no pooled socket
    monkeypatch.setenv("BASILICA_UPLOAD_PART_TIMEOUT_S", "30")
    h = RlPolicyHandle(Core(), "pol", storage=storage)
    assert h._s3_client().meta.config.read_timeout == 30


# -- BX2-R11: the failed round says what failed -------------------------------------------


def test_failed_round_log_names_the_operation_and_upload_id(tmp_path, small_parts, caplog):
    store = FakeStore()
    store.fault("upload_part", unreachable(), part=2)
    with caplog.at_level(logging.WARNING, logger="basilica.publisher"):
        _handle(store)._upload(KEY, _file(tmp_path))
    text = caplog.text
    assert "UploadPart 2" in text and "u1" in text and "1 of 5 parts" in text
