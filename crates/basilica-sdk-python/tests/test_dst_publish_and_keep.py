"""Seeded Python Deterministic Simulation Tests for BYOT publisher & KeepClient (Epic #3931 W12b).

Exercises the real production modules:
  - basilica.publisher (RlPolicyHandle, _register_refused, _is_register_conflict,
    _publish_failed, _register, _upload, _landed, _sweep, _pay_cleanup_debt,
    wait_until_active, _parent_rejected)
  - basilica._multipart (MultipartUpload, sweep, part_size_for)
  - basilica._base_match (base_digest, descriptor_bytes)
  - basilica._pulse.codec (Snapshot.encode_step, commit_step, rollback_last_encode)
  - basilica.session (RlSessionClient, _keep_columns, Trajectory)

Honors BASILICA_DST_SEED (single-seed replay) and BASILICA_DST_SEEDS (default 20;
nightly / verification runs 1,000). Enforces >=1 fault and >=1 invariant check per
seed and verifies exact determinism on seed 0.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import urllib.error
from pathlib import Path
from typing import Any, Optional

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("xxhash")
pytest.importorskip("zstandard")
safetensors_torch = pytest.importorskip("safetensors.torch")
pytest.importorskip("botocore")

from basilica import _base_match, _multipart, publisher as pub_mod, session as sess_mod  # noqa: E402
from basilica._pulse import codec as pulse_codec  # noqa: E402
from basilica.publisher import (  # noqa: E402
    NonFiniteWeights,
    PolicyStorage,
    PublishError,
    RevisionRejected,
    RlPolicyHandle,
)
from basilica.session import (  # noqa: E402
    RETRYABLE_503_TYPES,
    RlSessionClient,
    SessionServingError,
    SessionUnavailableError,
    StaleRevisionError,
)

from _fake_s3 import FakeStore, client_error, read_timeout, unreachable  # noqa: E402


def _dst_seeds(default: int = 20) -> list[int]:
    single = os.environ.get("BASILICA_DST_SEED")
    if single is not None and single.strip() != "":
        return [int(single.strip())]
    count = int(os.environ.get("BASILICA_DST_SEEDS", str(default)))
    assert count >= 1, f"BASILICA_DST_SEEDS must be >= 1, got {count}"
    return list(range(count))


def _bf16_state(rng: random.Random, *, non_finite: bool = False) -> dict[str, Any]:
    a = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(4)]
    b = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(4)]
    if non_finite:
        b[rng.randrange(len(b))] = float("nan") if rng.random() < 0.5 else float("inf")
    return {
        "layer.a": torch.tensor([a[:2], a[2:]], dtype=torch.bfloat16),
        "layer.b": torch.tensor(b, dtype=torch.bfloat16),
    }


# ---------------------------------------------------------------------------
# 1. Publisher DST: lost 201 (F1), 409 conflict retry (F3), base match (R3), H1
# ---------------------------------------------------------------------------


class _SimRegistryCore:
    """Stateful in-memory RL registry implementing #3067 replay, name history,
    rv optimistic concurrency (409), lost 201, 400 refusals, and fleet verdicts."""

    def __init__(self, rng: random.Random, bucket: dict[str, bytes]):
        self.rng = rng
        self.bucket = bucket
        self.chain: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.recent_names: set[str] = set()
        self.fleet_state: dict[str, str] = {}
        self.faults_injected = 0
        self.register_calls = 0
        self.conflict_faults = 0
        self.lost_201_faults = 0
        self.refusal_faults = 0
        self._fault_script: list[Optional[str]] = []
        self.call_faults: list[Optional[str]] = []

    def rl_get_policy(self, name: str) -> str:
        return json.dumps(
            {
                "name": name,
                "policyUid": "uid-dst",
                "effectivePrefix": "policies/uid-dst/",
                "repo": "Qwen/Qwen2.5-7B-Instruct",
                "commit": "deadbeef" * 5,
                "updateFormat": "pulse-bf16-v1",
                "totalRevisions": len(self.history),
            }
        )

    def _record_manifest_key(self, body: dict[str, Any]) -> tuple:
        return (
            body["revision"],
            body.get("parentRevision"),
            body["artifact"]["uri"],
            body["artifact"]["sha256"],
            body["expectedStateDigest"],
        )

    def _commit(self, body: dict[str, Any]) -> dict[str, Any]:
        rev = body["revision"]
        parent = body.get("parentRevision")
        for existing in self.chain:
            if existing["revision"] == rev:
                if existing["_manifest"] == self._record_manifest_key(body):
                    return {
                        "revision": rev,
                        "parentRevision": parent,
                        "state": self.fleet_state.get(rev, "Validated"),
                        "submittedAt": "2026-12-05T00:00:00Z",
                    }
                raise ValueError(f"revision {rev!r} already exists with a different manifest")
        if rev in self.recent_names:
            raise ValueError(f"revision {rev!r} already exists (RevisionNameReused)")
        if parent is None:
            self.chain = []
        else:
            if not self.chain or self.chain[-1]["revision"] != parent:
                raise ValueError(f"parentRevision {parent!r} is not the chain head (RevisionParentMismatch)")
        rec = {
            "revision": rev,
            "parentRevision": parent,
            "key": body["artifact"]["uri"].removeprefix("s3://dst-bucket/"),
            "sha256": body["artifact"]["sha256"],
            "kind": (
                "base"
                if body["artifact"]["uri"].endswith("anchor.base.json")
                else ("anchor" if parent is None else "patch")
            ),
            "_manifest": self._record_manifest_key(body),
        }
        self.chain.append(rec)
        self.history.append(dict(rec))
        self.recent_names.add(rev)
        self.fleet_state[rev] = "Validated"
        return {
            "revision": rev,
            "parentRevision": parent,
            "state": "Validated",
            "submittedAt": "2026-12-05T00:00:00Z",
        }

    def _commit_or_refuse(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._commit(body)
        except ValueError as exc:
            if "already exists" in str(exc).lower():
                self.call_faults.append("legacy_400_exists")
            else:
                self.call_faults.append("refused_400")
                self.refusal_faults += 1
            raise

    def rl_create_revision(self, policy: str, body_json: str) -> str:
        self.register_calls += 1
        body = json.loads(body_json)
        if self._fault_script:
            mode = self._fault_script.pop(0)
        else:
            r = self.rng.random()
            if r < 0.22:
                mode = "conflict_409"
            elif r < 0.36:
                mode = "lost_201"
            elif r < 0.44:
                mode = "refused_400"
            elif r < 0.50:
                mode = "http_504"
            elif r < 0.54:
                mode = "bad_json_2xx"
            elif r < 0.58:
                mode = "legacy_400_exists"
            else:
                mode = None

        if mode == "conflict_409":
            self.call_faults.append(mode)
            self.faults_injected += 1
            self.conflict_faults += 1
            raise RuntimeError(
                "Conflict: concurrent publish detected: nothing was recorded; "
                "re-read the chain head and retry"
            )
        if mode == "lost_201":
            self._commit_or_refuse(body)
            self.call_faults.append(mode)
            self.faults_injected += 1
            self.lost_201_faults += 1
            if self.rng.random() < 0.5:
                raise ConnectionError("connection reset after server committed 201")
            raise TimeoutError("read timeout after server committed 201")
        if mode == "bad_json_2xx":
            self._commit_or_refuse(body)
            self.call_faults.append(mode)
            self.faults_injected += 1
            self.lost_201_faults += 1
            return "{truncated-201-json"
        if mode == "legacy_400_exists":
            self._commit_or_refuse(body)
            self.call_faults.append(mode)
            self.faults_injected += 1
            self.lost_201_faults += 1
            raise ValueError(f"revision {body['revision']!r} already exists")
        if mode == "http_504":
            self.call_faults.append(mode)
            self.faults_injected += 1
            raise RuntimeError("Request failed with status 504: Gateway Timeout")
        if mode == "refused_400":
            # A deterministic pre-commit refusal (like RevisionOutsidePrefix) cannot
            # fire on a retry of an already-committed valid manifest.
            if any(r["revision"] == body["revision"] for r in self.chain):
                res = self._commit_or_refuse(body)
                self.call_faults.append(None)
                return json.dumps(res)
            self.call_faults.append(mode)
            self.faults_injected += 1
            self.refusal_faults += 1
            raise ValueError("artifact.uri outside policy prefix (RevisionOutsidePrefix)")

        res = self._commit_or_refuse(body)
        self.call_faults.append(None)
        return json.dumps(res)

    def rl_get_revision(self, policy: str, revision: str) -> str:
        state = self.fleet_state.get(revision, "Active")
        return json.dumps({"revision": revision, "state": state, "submittedAt": "t"})


def _run_publisher_seed(seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    rng = random.Random(seed)
    bucket: dict[str, bytes] = {}
    deleted_keys: list[str] = []
    upload_counts: dict[str, int] = {}
    core = _SimRegistryCore(rng, bucket)

    use_base_match = rng.random() < 0.5
    base_state = _bf16_state(rng)
    shards_dir = tmp_path / f"seed_{seed}"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / "model.safetensors"
    if use_base_match:
        safetensors_torch.save_file(base_state, str(shard_path))
        monkeypatch.setattr(_base_match, "local_base_shards", lambda repo, commit: [shard_path])
    else:
        monkeypatch.setattr(_base_match, "local_base_shards", lambda repo, commit: None)

    monkeypatch.setattr(pub_mod.time, "sleep", lambda _: None)
    conflict_retry_budget = 3
    monkeypatch.setenv(pub_mod.REGISTER_CONFLICT_RETRIES_ENV, str(conflict_retry_budget))

    handle = RlPolicyHandle(
        core,
        "dst-policy",
        storage=PolicyStorage(bucket="dst-bucket", endpoint="https://r2.example"),
        anchor_every=rng.randint(1, 3),
        base_match=use_base_match,
    )

    def fake_upload(key: str, path: Path) -> str:
        data = path.read_bytes()
        bucket[key] = data
        upload_counts[key] = upload_counts.get(key, 0) + 1
        return f"s3://dst-bucket/{key}"

    def fake_delete(key: str) -> None:
        deleted_keys.append(key)
        bucket.pop(key, None)

    monkeypatch.setattr(handle, "_upload", fake_upload)
    monkeypatch.setattr(handle, "_delete_orphan", fake_delete)

    trace: list[str] = []
    checks = 0
    descriptor_roots = 0
    refused_keys: set[str] = set()
    refused_delete_count = 0
    n_steps = rng.randint(4, 7)

    for step_idx in range(n_steps):
        rev = f"step-{step_idx:04d}"
        if step_idx == 0 and use_base_match:
            state = dict(base_state)
        else:
            state = _bf16_state(rng)

        # Occasionally inject non-finite weights and assert refusal leaves everything untouched.
        if step_idx == 1 and rng.random() < 0.35:
            bad = _bf16_state(rng, non_finite=True)
            prev_parent = handle._parent
            prev_step = handle._step
            prev_digest = handle._snapshot.digest() if handle._snapshot is not None else None
            core.faults_injected += 1
            with pytest.raises(NonFiniteWeights):
                handle.publish(bad.items(), revision=rev)
            assert handle._parent == prev_parent
            assert handle._step == prev_step
            assert (handle._snapshot.digest() if handle._snapshot is not None else None) == prev_digest
            checks += 1
            trace.append(f"{rev}:nonfinite")

        # Deterministically test F3 (bounded 409 conflict retry inside ONE handle.publish call
        # with ZERO re-uploads) on EVERY seed, plus F1 lost_201 on even seeds and genuine
        # refused_400 orphan cleanup on odd seeds.
        f3_only_step = (step_idx == 0 and seed % 2 == 1) or (step_idx == 1 and seed % 2 == 0)
        expected_f3_conflicts = 0
        if f3_only_step:
            expected_f3_conflicts = rng.randint(1, conflict_retry_budget)
            core._fault_script = ["conflict_409"] * expected_f3_conflicts + [None]
        elif step_idx == 0 and seed % 2 == 0:
            core._fault_script = ["lost_201", None]
        elif step_idx == 1 and seed % 2 == 1:
            core._fault_script = ["refused_400", None]

        max_outer_attempts = 1 if f3_only_step else 4
        for attempt in range(max_outer_attempts):
            prev_parent = handle._parent
            prev_step = handle._step
            prev_digest = handle._snapshot.digest() if handle._snapshot is not None else None
            faults_before = len(core.call_faults)
            deletes_before = len(deleted_keys)
            uploads_before = dict(upload_counts)
            try:
                rec = handle.publish(state.items(), revision=rev)
                step_faults = core.call_faults[faults_before:]
                committed_entry = core.chain[-1]
                committed_key = committed_entry["key"]
                assert committed_entry["revision"] == rev
                # A successful publish must NEVER delete any bucket object.
                assert len(deleted_keys) == deletes_before, (
                    f"seed={seed} {rev} deleted key on successful publish: {deleted_keys[deletes_before:]}"
                )
                # F3 invariant: bounded 409 conflicts MUST recover inside a SINGLE handle.publish
                # call with exactly ONE upload (zero re-uploads, zero PublishError).
                if f3_only_step:
                    assert attempt == 0
                    assert step_faults == ["conflict_409"] * expected_f3_conflicts + [None], (
                        f"seed={seed} {rev} unexpected F3 fault sequence: {step_faults}"
                    )
                    assert upload_counts[committed_key] == 1, (
                        f"seed={seed} {rev} F3 re-uploaded on 409 conflict: uploads={upload_counts[committed_key]}"
                    )
                    assert committed_key not in deleted_keys
                    checks += 2
                elif len(step_faults) > 1:
                    assert all(m == "conflict_409" for m in step_faults[:-1])
                    assert step_faults[-1] is None
                    assert upload_counts[committed_key] - uploads_before.get(committed_key, 0) == 1, (
                        f"seed={seed} {rev} re-uploaded during 409 retry"
                    )
                    checks += 1
                trace.append(f"{rev}:ok:{attempt}:{rec.get('parentRevision')}")
                if committed_entry["kind"] == "base":
                    descriptor_roots += 1
                break
            except PublishError as exc:
                assert not f3_only_step, (
                    f"seed={seed} {rev} F3 bounded 409 conflict ({expected_f3_conflicts} <= "
                    f"{conflict_retry_budget}) escaped handle.publish instead of retrying inside _register: {exc}"
                )
                # H1 invariant: diff base, parent, and step MUST roll back bit-exactly.
                assert handle._parent == prev_parent
                assert handle._step == prev_step
                assert (handle._snapshot.digest() if handle._snapshot is not None else None) == prev_digest
                checks += 1
                trace.append(f"{rev}:err:{attempt}:{type(exc.__cause__).__name__}")

                # F1 delete attribution invariant:
                # ONLY genuine pre-commit 400 refusals (refused_400) may delete the uploaded key.
                # Unsettled failures (lost_201, bad_json_2xx, legacy_400_exists, http_504,
                # exhausted conflict_409) MUST NEVER call _delete_orphan!
                step_faults = core.call_faults[faults_before:]
                assert step_faults, f"seed={seed} {rev} PublishError with no register call"
                last_mode = step_faults[-1]
                if last_mode == "refused_400":
                    assert len(deleted_keys) == deletes_before + 1, (
                        f"seed={seed} {rev} refused_400 did not delete orphan"
                    )
                    del_key = deleted_keys[-1]
                    assert del_key not in bucket
                    refused_keys.add(del_key)
                    refused_delete_count += 1
                else:
                    assert last_mode in {
                        "lost_201",
                        "bad_json_2xx",
                        "legacy_400_exists",
                        "http_504",
                        "conflict_409",
                    }, f"seed={seed} unexpected failure mode {last_mode!r}"
                    assert len(deleted_keys) == deletes_before, (
                        f"seed={seed} {rev} F1 violated: deleted {deleted_keys[deletes_before:]} "
                        f"on unsettled/conflict fault {last_mode!r}"
                    )
                checks += 1

                # P1 invariant IMMEDIATELY after every failed publish (F1):
                # NO revision recorded in chain may ever be missing from bucket!
                for entry in core.chain:
                    assert entry["key"] in bucket, (
                        f"seed={seed} P1 NoDanglingRecord violated for {entry['revision']} ({entry['key']})"
                    )
                    assert hashlib.sha256(bucket[entry["key"]]).hexdigest() == entry["sha256"]
                checks += 1

        # P1 & P2 invariants after every step.
        for entry in core.chain:
            assert entry["key"] in bucket, f"seed={seed} dangling record {entry}"
            assert hashlib.sha256(bucket[entry["key"]]).hexdigest() == entry["sha256"]
        for prev_rec, cur_rec in zip(core.chain, core.chain[1:]):
            assert cur_rec["parentRevision"] == prev_rec["revision"], (
                f"seed={seed} P2 ChainLinear violated: {core.chain}"
            )
        checks += 2

        # R3 invariant: at most one descriptor root per handle!
        assert descriptor_roots <= 1, f"seed={seed} R3 OneDescriptorRoot violated ({descriptor_roots})"
        checks += 1

        # Optionally let the fleet mark the latest revision Active or Rejected.
        if handle._parent == rev:
            if rng.random() < 0.25:
                core.fleet_state[rev] = "Rejected"
                with pytest.raises(RevisionRejected):
                    handle.wait_until_active(rev, poll_interval=0.0)
                assert handle._needs_anchor is True
                checks += 1
                trace.append(f"{rev}:rejected")
            else:
                core.fleet_state[rev] = "Active"
                out = handle.wait_until_active(rev, poll_interval=0.0)
                assert out["state"] == "Active"
                checks += 1
                trace.append(f"{rev}:active")

    assert core.faults_injected >= 1, f"seed={seed} injected 0 faults"
    assert core.conflict_faults >= 1, f"seed={seed} never exercised F3 409 conflict retry"
    if seed % 2 == 0:
        assert core.lost_201_faults >= 1, f"seed={seed} never exercised F1 lost_201"
    else:
        assert core.refusal_faults >= 1, f"seed={seed} never exercised genuine refused_400"
    assert len(deleted_keys) == refused_delete_count, (
        f"seed={seed} delete count {len(deleted_keys)} != genuine refused_400 count {refused_delete_count}"
    )
    assert set(deleted_keys).issubset(refused_keys), (
        f"seed={seed} deleted non-refused keys: {set(deleted_keys) - refused_keys}"
    )
    assert checks >= 6, f"seed={seed} executed too few invariant checks"
    return hashlib.sha256("\n".join(trace).encode()).hexdigest()[:16]


def test_dst_publisher_lost_201_409_and_rollback(tmp_path, monkeypatch):
    seeds = _dst_seeds()
    hash0_a = _run_publisher_seed(0, tmp_path / "det_a", monkeypatch)
    hash0_b = _run_publisher_seed(0, tmp_path / "det_b", monkeypatch)
    assert hash0_a == hash0_b, f"seed 0 non-deterministic: {hash0_a} != {hash0_b}"
    for s in seeds:
        _run_publisher_seed(s, tmp_path / f"run_{s}", monkeypatch)


# ---------------------------------------------------------------------------
# 2. Multipart upload resume DST (basilica._multipart + RlPolicyHandle._upload)
# ---------------------------------------------------------------------------


def _run_multipart_seed(
    seed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    concurrency: int = 1,
) -> str:
    rng = random.Random(seed)
    store = FakeStore()
    monkeypatch.setattr(_multipart.time, "sleep", lambda _: None)
    monkeypatch.setattr(pub_mod, "UPLOAD_PART_SIZE", 64)
    monkeypatch.setenv(pub_mod.UPLOAD_CONCURRENCY_ENV, str(concurrency))
    monkeypatch.setenv(pub_mod.UPLOAD_RESTARTS_ENV, "4")
    monkeypatch.setenv(pub_mod.UPLOAD_STALL_ENV, "0")

    class _MinCore:
        def rl_get_policy(self, name: str) -> str:
            return json.dumps(
                {
                    "name": name,
                    "policyUid": "uid-mp",
                    "effectivePrefix": "policies/uid-mp/",
                    "repo": "r",
                    "commit": "c" * 40,
                }
            )

    handle = RlPolicyHandle(
        _MinCore(),
        "mp-policy",
        storage=PolicyStorage(bucket="b", endpoint="https://acc.example"),
    )
    monkeypatch.setattr(handle, "_s3_client", lambda: store)
    monkeypatch.setattr(handle, "_s3_complete_client", lambda: store)

    tmp_path.mkdir(parents=True, exist_ok=True)
    n_parts = rng.randint(2, 5)
    payload = rng.randbytes(n_parts * 64 + rng.randint(1, 32))
    src = tmp_path / f"artifact_{seed}.bin"
    src.write_bytes(payload)
    key = f"policies/uid-mp/step-{seed:04d}/anchor.safetensors"

    # Inject seeded multipart faults (always >= 1 fault).
    fault_kind = seed % 5
    if fault_kind == 0:
        # Part upload fails transiently before landing; resume sends remaining parts.
        store.fault("upload_part", unreachable(), part=rng.randint(1, n_parts), times=1)
    elif fault_kind == 1:
        # Part upload lands then answer is lost; ListParts sees it on resume.
        store.fault("upload_part", read_timeout(), part=rng.randint(1, n_parts), land=True, times=1)
    elif fault_kind == 2:
        # CompleteMultipartUpload lands then times out; next round sees NoSuchUpload + _landed!
        store.fault("complete_multipart_upload", read_timeout(), land=True, times=1)
    elif fault_kind == 3:
        # CreateMultipartUpload lands then answer is lost -> orphan open upload swept on completion.
        store.fault("create_multipart_upload", unreachable(), land=True, times=1)
    else:
        # Sweep fails (cleanup debt recorded), then repaid before next upload.
        store.fault("create_multipart_upload", unreachable(), land=True, times=1)
        store.fault("abort_multipart_upload", unreachable(), times=1)

    uri = handle._upload(key, src)
    assert uri == f"s3://b/{key}"
    assert store.body(key) == payload, f"seed={seed} uploaded bytes corrupted"

    if fault_kind == 4:
        assert key in handle._cleanup_debt, f"seed={seed} failed sweep must record cleanup debt"
        # Next upload pays cleanup debt and closes the leaked multipart upload.
        small = tmp_path / f"small_{seed}.bin"
        small.write_bytes(b"small-patch")
        handle._upload(f"policies/uid-mp/step-{seed:04d}/patch.pulsept", small)
        assert key not in handle._cleanup_debt
        assert store.open_uploads(key) == []
    else:
        assert store.open_uploads(key) == [], f"seed={seed} leaked open multipart upload"

    return f"{fault_kind}:{len(store.calls)}:{hashlib.sha256(store.body(key)).hexdigest()[:12]}"


def test_dst_publisher_multipart_resume(tmp_path, monkeypatch):
    seeds = _dst_seeds()
    # Single-worker determinism check eliminates OS ThreadPoolExecutor scheduling
    # variance in len(store.calls), while the seeded sweep exercises both serial
    # (concurrency=1) and concurrent (concurrency=2) multipart upload paths.
    h0_a = _run_multipart_seed(0, tmp_path / "mp_a", monkeypatch, concurrency=1)
    h0_b = _run_multipart_seed(0, tmp_path / "mp_b", monkeypatch, concurrency=1)
    assert h0_a == h0_b
    for s in seeds:
        _run_multipart_seed(s, tmp_path / f"mp_{s}", monkeypatch, concurrency=1 + (s % 2))


# ---------------------------------------------------------------------------
# 3. KeepClient & EncodeStep DST (session.py + _pulse/codec.py)
# ---------------------------------------------------------------------------


class _FakeHTTPResp:
    def __init__(self, payload: bytes):
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResp":
        return self

    def __exit__(self, *a: Any) -> bool:
        return False


class _SimKeepServer:
    """In-process deterministic KeepClient.tla server (zero TCP sockets)."""

    def __init__(self, rng: random.Random, mode: str):
        self.rng = rng
        self.mode = mode  # "keep", "drain", "ignore"
        self.served = rng.randint(0, 2)
        self.requests: list[dict[str, Any]] = []
        self.faults_injected = 0
        self.last_truth: list[Optional[str]] = []

    @staticmethod
    def _rev_name(idx: int) -> Optional[str]:
        return None if idx == 0 else f"step-{idx:04d}"

    @staticmethod
    def _rev_idx(name: Optional[str]) -> int:
        if name is None:
            return 0
        return int(name.removeprefix("step-"))

    def handle_urlopen(self, req: Any, timeout: float = 0.0) -> _FakeHTTPResp:
        body = json.loads(req.data.decode())
        self.requests.append(body)
        min_rev = body.get("minRevision")
        min_idx = self._rev_idx(min_rev)
        asked_spans = bool(body.get("return_revision_spans"))
        exact = body.get("revisionPolicy") == "exact"

        # Keep server requires return_revision_spans before admission.
        if self.mode == "keep" and not asked_spans:
            self.faults_injected += 1
            raise self._http_error(400, "RevisionSpansRequired", "return_revision_spans required")

        # Admission minRevision check on keep & drain (not ignore).
        if self.mode in ("keep", "drain") and min_idx > 0 and self.served < min_idx:
            self.faults_injected += 1
            raise self._http_error(409, "StaleRevision", f"serving {self._rev_name(self.served)} < {min_rev}")

        # Seeded in-flight cuts / rollbacks / corrupt-span faults.
        roll = self.rng.random()
        if self.mode == "keep" and roll < 0.35:
            self.faults_injected += 1
            if self.served > 0 and self.rng.random() < 0.5:
                self.served -= 1  # rollback!
                cut_type = "RevisionRolledBack"
            else:
                cut_type = self.rng.choice(sorted(RETRYABLE_503_TYPES))
            raise self._http_error(503, cut_type, f"cut by {cut_type}")

        if self.mode == "drain" and roll < 0.25:
            self.faults_injected += 1
            raise self._http_error(503, "SessionDraining", "draining replica")

        # Sample tokens (on keep straddle, a forward commit can happen mid-request).
        start_rev = self.served
        revs_used = [start_rev]
        if self.mode == "keep" and not exact and self.served < 3 and self.rng.random() < 0.5:
            self.served += 1
            revs_used.append(self.served)

        truth_names = [self._rev_name(i) for i in revs_used]
        self.last_truth = truth_names
        tokens: list[int] = []
        spans: list[dict[str, Any]] = []
        pos = 0
        for rname in truth_names:
            count = self.rng.randint(1, 3)
            tokens.extend(range(pos, pos + count))
            spans.append({"revision": rname, "start": pos, "end": pos + count})
            pos += count

        # Occasionally inject malformed spans or ignore-server behavior to verify fail-closed checks.
        corrupt_fault = self.mode == "keep" and self.rng.random() < 0.18
        if corrupt_fault:
            self.faults_injected += 1
            choice = self.rng.randrange(4)
            if choice == 0:
                spans[-1]["end"] += 1  # covers wrong token count
            elif choice == 1:
                spans = list(reversed(spans)) if len(spans) > 1 else [{"revision": "step-9999", "start": 0, "end": pos}]
            elif choice == 2:
                spans[0]["start"] = 1  # non-contiguous gap
            elif min_rev is not None:
                # Base revision leaked despite min_revision (violates MinRespected)
                truth_names = [None] + [r for r in truth_names if r is not None]
                spans = [{"revision": None, "start": 0, "end": pos}]
            else:
                # Missing servedRevisions on a keep response (violates SpansTruthful)
                truth_names = None  # type: ignore[assignment]

        if self.mode == "ignore" or truth_names is None:
            self.faults_injected += 1
            resp = {
                "servedRevision": self._rev_name(start_rev),
                "choices": [{"token_ids": tokens, "logprobs": [-0.1] * len(tokens)}],
            }
        elif self.mode == "drain":
            resp = {
                "servedRevision": self._rev_name(start_rev),
                "choices": [{"token_ids": tokens, "logprobs": [-0.1] * len(tokens)}],
            }
            if min_rev is not None:
                resp["servedRevisions"] = [self._rev_name(start_rev)]
        else:
            resp = {
                "servedRevision": self._rev_name(start_rev),
                "servedRevisions": truth_names,
                "choices": [
                    {
                        "token_ids": tokens,
                        "logprobs": [-0.1] * len(tokens),
                        "revisionSpans": spans,
                    }
                ],
            }
        return _FakeHTTPResp(json.dumps(resp).encode())

    @staticmethod
    def _http_error(code: int, err_type: str, msg: str) -> urllib.error.HTTPError:
        body = json.dumps({"error": {"type": err_type, "message": msg}}).encode()
        return urllib.error.HTTPError(
            "http://sim-session/v1/completions", code, msg, {}, io.BytesIO(body)
        )


def _run_keep_and_encode_seed(seed: int, monkeypatch: pytest.MonkeyPatch) -> str:
    rng = random.Random(seed)
    mode = ("keep", "drain", "ignore")[seed % 3]
    srv = _SimKeepServer(rng, mode)

    # Virtual monotonic clock so retry budgets terminate deterministically in 0ms.
    vclock = [0.0]

    def fake_monotonic() -> float:
        return vclock[0]

    def fake_sleep(dt: float) -> None:
        vclock[0] += max(dt, 0.5)

    monkeypatch.setattr(sess_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(sess_mod.time, "sleep", fake_sleep)
    monkeypatch.setattr(sess_mod.random, "uniform", lambda a, b: (a + b) / 2.0)
    monkeypatch.setattr(sess_mod.urllib.request, "urlopen", srv.handle_urlopen)

    wu = {"mode": "keep", "kv": "recompute"} if (mode == "keep" and rng.random() < 0.5) else (
        {"mode": "drain", "kv": "recompute"} if mode == "drain" else None
    )
    client = RlSessionClient("http://sim-session", "tok", retry_budget_s=3.0, weight_update=wu)

    checks = 0
    trace: list[str] = []
    min_idx = rng.randint(1, 2) if (mode == "ignore" or rng.random() < 0.7) else 0
    min_rev = f"step-{min_idx:04d}" if min_idx > 0 else None
    exact_policy = "exact" if rng.random() < 0.35 else None

    try:
        res = client.generate(
            token_ids=[10, 20, 30],
            min_revision=min_rev,
            revision_policy=exact_policy,
            return_revision_spans=True if mode == "keep" and wu is not None else None,
        )
        # CutNeverReturned: returned result must always have choices & tokens.
        assert res.token_ids and len(res.token_ids[0]) > 0
        # Ignore server MUST never succeed when min_revision was requested.
        assert not (mode == "ignore" and min_rev is not None)
        # MinRespected: every served revision must be >= min_rev (and never base None).
        if min_rev is not None:
            assert res.served_revisions
            for rname in res.served_revisions:
                assert rname is not None
                assert _SimKeepServer._rev_idx(rname) >= min_idx
        # SpansTruthful & InOrder on keep sessions.
        if mode == "keep":
            assert res.revision_spans and len(res.revision_spans[0]) >= 1
            spans = res.revision_spans[0]
            assert [sp.revision for sp in spans] == srv.last_truth
            at = 0
            for sp in spans:
                assert sp.start == at and sp.end > sp.start
                at = sp.end
            assert at == len(res.token_ids[0])
            if exact_policy == "exact":
                assert all(sp.revision == res.served_revision for sp in spans)
        # Retry preserves minRevision on EVERY attempt on the wire.
        for req_body in srv.requests:
            if min_rev is not None:
                assert req_body.get("minRevision") == min_rev
        checks += 4
        trace.append(f"keep:{mode}:ok:{res.served_revisions}")
    except (StaleRevisionError, SessionUnavailableError, SessionServingError) as exc:
        # Retry still must have preserved minRevision on every attempt sent.
        for req_body in srv.requests:
            if min_rev is not None:
                assert req_body.get("minRevision") == min_rev
        checks += 2
        trace.append(f"keep:{mode}:{type(exc).__name__}")

    # Also check EncodeStep.tla properties (SameAsSerial & AtomicAdvance) on real Snapshot.encode_step!
    base_tensors = {
        f"t{i}": torch.full((4,), float(i + 1), dtype=torch.bfloat16) for i in range(4)
    }
    snap = pulse_codec.Snapshot(base_tensors)
    orig_digest = snap.digest()
    model_meta = pulse_codec.ModelMeta(id="m@c", digest=orig_digest, param_count=16)

    # Inject a deterministic failure: earlier tensor fail_idx fails on the pool worker,
    # while later tensor fail_later (> fail_idx) fails in the loop (wrong dtype) or pool,
    # directly exercising EncodeStep's SameAsSerial (raise_on_loop & first_done).
    fail_idx = rng.randrange(3)
    fail_later = rng.randint(fail_idx + 1, 3)
    later_in_loop = rng.random() < 0.6
    srv.faults_injected += 1

    def check_fn(name: str, tensor: Any) -> None:
        idx = int(name[1:])
        if idx == fail_idx or (idx == fail_later and not later_in_loop):
            raise NonFiniteWeights(f"bad:{name}")

    def gen_updates():
        for i in range(4):
            name = f"t{i}"
            if later_in_loop and i == fail_later:
                yield name, torch.zeros((4,), dtype=torch.float32)  # wrong dtype -> loop error
            else:
                yield name, torch.full((4,), float(i + 2), dtype=torch.bfloat16)

    # Temporarily lower POOL_MIN_NUMEL so small tensors exercise the thread pool!
    monkeypatch.setattr(pulse_codec, "POOL_MIN_NUMEL", 1)
    with pytest.raises((NonFiniteWeights, pulse_codec.PatchFormatError)) as ei:
        snap.encode_step(
            gen_updates(),
            step=1,
            base_step=0,
            model=model_meta,
            workers=2,
            check=check_fn,
        )
    # SameAsSerial: earliest failing tensor `t{fail_idx}` MUST win!
    assert f"t{fail_idx}" in str(ei.value), f"seed={seed} expected t{fail_idx}, got {ei.value}"
    # AtomicAdvance: snapshot MUST remain completely unchanged on failure!
    assert snap.digest() == orig_digest
    assert snap._prev_tensors is None
    checks += 2
    trace.append(f"encode:fail=t{fail_idx}:later=t{fail_later}:loop={later_in_loop}")

    assert srv.faults_injected >= 1
    assert checks >= 4
    return hashlib.sha256("\n".join(trace).encode()).hexdigest()[:16]


def test_dst_keep_client_cuts_min_revision_and_spans(monkeypatch):
    seeds = _dst_seeds()
    h0_a = _run_keep_and_encode_seed(0, monkeypatch)
    h0_b = _run_keep_and_encode_seed(0, monkeypatch)
    assert h0_a == h0_b
    for s in seeds:
        _run_keep_and_encode_seed(s, monkeypatch)
