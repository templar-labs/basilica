"""RL training namespace: GRPO post-training on the Basilica RL Training API.

    >>> from basilica import BasilicaClient
    >>> client = BasilicaClient()               # BASILICA_API_TOKEN / CLI login
    >>> client.rl.create_cluster(
    ...     name="my-pool",
    ...     base_model="Qwen/Qwen2.5-7B-Instruct",
    ...     gpu_model="H100",
    ... )
    >>> client.rl.wait_cluster("my-pool")
    >>> job = client.rl.create_job(
    ...     cluster="my-pool", max_steps=50,
    ...     reward_name="my-reward", reward_source=REWARD_PY,
    ...     dataset_name="my-data", dataset_repo="openai/gsm8k",
    ...     dataset_config="main", dataset_split="train",
    ...     prompt_column="question", answer_column="answer",
    ... )
    >>> final = client.rl.wait_job(job["name"])  # {phase, step, metrics, artifactURI}

THIN WRAPPER over the compiled core: this module builds the ergonomic
kwargs into wire dicts and hands them to the Rust binding's ``rl_*``
methods, which serde-validate against the core's typed DTOs
(``basilica_sdk::rl`` — the compile-time-shared contract with the server)
and send through the core transport. That inherits the full auth chain
(explicit key, BASILICA_API_TOKEN, and the CLI-login token fallback) and
the core's error mapping: non-2xx surfaces as ValueError (bad request),
PermissionError (authz), ConnectionError (transport), KeyError
(not found), or RuntimeError (server error), each carrying the server's
message verbatim.

Reads (every ``get_*`` and ``session_usage``) and the BYOT deletes retry a
transient failure (a dropped connection, a DNS error, a timeout, a 502, 503
or 504, a 429) with backoff for up to ``BASILICA_RETRY_BUDGET_S`` seconds
(default 120, 0 disables) before raising it. Creates are never retried: a
create whose response was lost may have happened.

The ``body=`` escape hatch on every create call sends a raw dict; unknown
fields survive the typed round-trip verbatim (serde-flatten catch-alls in
the core DTOs), so server-side schema additions never strand you on an SDK
release.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Optional

from basilica._retry import call_with_retry

if TYPE_CHECKING:  # publisher deps stay lazy; types cost nothing here
    from basilica.publisher import PolicyStorage, RlPolicyHandle

_log = logging.getLogger(__name__)

_TERMINAL_JOB_PHASES = frozenset({"Succeeded", "Failed", "TimedOut"})
# Degraded is deliberately NOT here: a cluster degrades on transient fleet
# unhealth (pod restart, node blip) and can recover to Ready; only
# Terminating can never become Ready again.
_DEAD_CLUSTER_PHASES = frozenset({"Terminating"})
# A rollout session in any of these states cannot become active without
# intervention (recreate or resume_session), so wait_session fails fast.
_DEAD_SESSION_STATES = frozenset({"failed", "terminating", "parked"})
# A single LB 502 or connection reset must not abort a multi-hour wait;
# this many CONSECUTIVE poll failures (reset on any success) give up.
_POLL_FAILURE_BUDGET = 5
# Mirrors the server's session memory cap (SessionMemoryInvalid above it).
_SESSION_MEMORY_GIB_MAX = 1024
# Mirrors the server's session cpu cap (SessionCpuInvalid above it).
_SESSION_CPU_CORES_MAX = 128
#: Idle park threshold bounds in minutes (the server's; 0 means never).
_IDLE_PARK_MIN = 15
_IDLE_PARK_MAX = 1440
#: Mirrors the server's 125B serving flag bounds (SessionServingInvalid).
_MAX_MODEL_LEN_MIN = 256
_MAX_MODEL_LEN_MAX = 262144
_GPU_MEM_UTIL_MIN = 0.50
_GPU_MEM_UTIL_MAX = 0.98
_HF_COMMIT_RE = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
_BYO_STORAGE_FIELDS = (
    "bucket",
    "endpoint",
    "region",
    "backend",
    "addressing",
    "credentials_secret",
    "access_key_id",
    "secret_access_key",
    "direct_fetch",
)

#: Curated session sizing & serving presets grounded in live staging benchmarks
#: (#4664). Explicit kwargs passed to ``create_session(..., preset=...)``
#: always override preset defaults.
RL_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "125b-moe": {
        "gpu_count": 8,
        "memory_gib": 512,
        "cpu_cores": 32,
        "engine": {"vllm": "0.33"},
        "max_model_len": 65536,
        "language_model_only": True,
        "expert_parallel": True,
        "gpu_memory_utilization": 0.90,
        "serving": {"routing": True},
    },
    "30b-moe": {
        "gpu_count": 2,
        "memory_gib": 192,
        "cpu_cores": 16,
        "engine": {"vllm": "0.33"},
        "max_model_len": 32768,
        "expert_parallel": True,
        "gpu_memory_utilization": 0.90,
        "serving": {"routing": True},
    },
    "small": {
        "gpu_count": 1,
        "memory_gib": 64,
        "cpu_cores": 8,
        "engine": {"vllm": "0.33"},
        "max_model_len": 32768,
        "gpu_memory_utilization": 0.90,
    },
}


def resolve_hf_model_pins(
    repo: str,
    *,
    timeout: float = 30.0,
    token: Optional[str] = None,
    hf_endpoint: str = "https://huggingface.co",
) -> tuple[str, str]:
    """Resolve immutable ``(commit_sha, tokenizer_digest)`` for a HuggingFace repo.

    Queries ``{hf_endpoint}/api/models/{repo}`` for the pinned commit SHA and
    streams ``tokenizer.json`` at that exact commit to compute ``sha256:<hex>``.
    Reads ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` when ``token`` is omitted.
    """
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError("repo must be a non-empty HuggingFace model ID (e.g. 'Qwen/Qwen3.8-Flash-Next')")
    repo_clean = repo.strip()
    if any(ch.isspace() for ch in repo_clean) or ".." in repo_clean or repo_clean.startswith("/"):
        raise ValueError(f"invalid HuggingFace model repo: {repo!r}")

    base = hf_endpoint.rstrip("/")
    hdrs = {"User-Agent": "basilica-sdk/rl-hf-resolver"}
    eff_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if eff_token:
        hdrs["Authorization"] = f"Bearer {eff_token.strip()}"

    meta_url = f"{base}/api/models/{urllib.parse.quote(repo_clean, safe='/')}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(meta_url, headers={**hdrs, "Accept": "application/json"}),
            timeout=timeout,
        ) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        hint = " (set HF_TOKEN for gated/private models)" if exc.code in (401, 403) else ""
        raise RuntimeError(
            f"failed to resolve HuggingFace commit for {repo_clean!r}: HTTP {exc.code}{hint}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"failed to resolve HuggingFace commit for {repo_clean!r}: {exc}"
        ) from exc

    commit = meta.get("sha") if isinstance(meta, dict) else None
    if not isinstance(commit, str) or not _HF_COMMIT_RE.fullmatch(commit.lower()):
        raise RuntimeError(
            f"HuggingFace metadata for {repo_clean!r} did not include a valid commit SHA: {commit!r}"
        )
    commit = commit.lower()

    tok_url = f"{base}/{urllib.parse.quote(repo_clean, safe='/')}/resolve/{commit}/tokenizer.json"
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(
            urllib.request.Request(tok_url, headers=hdrs),
            timeout=max(timeout, 60.0),
        ) as resp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"failed to fetch tokenizer.json for {repo_clean!r}@{commit[:10]}: HTTP {exc.code} "
            "(pass tokenizer_digest='sha256:...' explicitly if this repo uses a custom tokenizer)"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"failed to fetch tokenizer.json for {repo_clean!r}@{commit[:10]}: {exc}"
        ) from exc

    return commit, f"sha256:{digest.hexdigest()}"


def _infer_preset_name(preset_or_model: str) -> str:
    low = preset_or_model.strip().lower()
    if low in RL_MODEL_PRESETS:
        return low
    if any(tok in low for tok in ("125b", "122b", "flash-next", "120b", "235b")):
        return "125b-moe"
    if any(tok in low for tok in ("30b", "32b", "a3b", "a10b", "70b", "72b")):
        return "30b-moe"
    return "small"


def suggest_session_config(
    preset_or_model: str,
    *,
    gpu_model: str = "A100",
    gpu_count: Optional[int] = None,
) -> dict[str, Any]:
    """Return recommended ``create_session()`` kwargs for a model repo or preset.

    Accepts a preset name (``"125b-moe"``, ``"30b-moe"``, ``"small"``) or a
    HuggingFace model ID (e.g. ``"Qwen/Qwen3.8-Flash-Next"``). The returned dict
    can be passed directly as ``client.rl.create_session(policy, **cfg)``.
    """
    if not isinstance(preset_or_model, str) or not preset_or_model.strip():
        raise ValueError("preset_or_model must be a non-empty preset name or model ID")
    preset_name = _infer_preset_name(preset_or_model)
    base = RL_MODEL_PRESETS[preset_name]
    out: dict[str, Any] = {
        "gpu_model": gpu_model,
        "gpu_count": gpu_count if gpu_count is not None else base["gpu_count"],
        "memory_gib": base["memory_gib"],
        "cpu_cores": base["cpu_cores"],
        "engine": dict(base["engine"]),
        "max_model_len": base["max_model_len"],
        "gpu_memory_utilization": base["gpu_memory_utilization"],
    }
    if "language_model_only" in base:
        out["language_model_only"] = base["language_model_only"]
    if "expert_parallel" in base and out["gpu_count"] >= 2:
        out["expert_parallel"] = base["expert_parallel"]
    if "serving" in base:
        out["serving"] = dict(base["serving"])
    return out


def _since_param(
    since: "str | int | float | datetime.date | datetime.datetime | None",
) -> Optional[str]:
    """``list_usage(since=...)`` as the server's ``since`` query value."""
    if since is None:
        return None
    if isinstance(since, bool):
        raise TypeError("since must be epoch seconds, a date/datetime or a string")
    if isinstance(since, datetime.datetime):
        if since.tzinfo is None:
            since = since.replace(tzinfo=datetime.timezone.utc)
        return str(int(since.timestamp()))
    if isinstance(since, datetime.date):
        return since.isoformat()
    if isinstance(since, (int, float)):
        return str(int(since))
    if isinstance(since, str):
        return since
    raise TypeError("since must be epoch seconds, a date/datetime or a string")


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def _startup_conditions(session: dict) -> tuple[tuple[str, str], ...]:
    """Extract (reason, message) pairs for Startup conditions on a session."""
    conds = session.get("conditions")
    if not isinstance(conds, list):
        return ()
    out = []
    for cond in conds:
        if isinstance(cond, dict) and cond.get("type") == "Startup":
            out.append((str(cond.get("reason") or ""), str(cond.get("message") or "")))
    return tuple(out)


def _format_startup_conditions(startup: tuple[tuple[str, str], ...]) -> str:
    return "; ".join(
        f"{reason}: {message}" if message else reason for reason, message in startup if reason or message
    )


def _read(call, what: str) -> dict:
    """An idempotent GET through the core, retried on transient failures."""
    return json.loads(call_with_retry(call, what))


def _delete(call, what: str) -> dict:
    """A DELETE through the core, retried on transient failures. A retry
    that finds the resource gone means an earlier attempt deleted it (its
    response was lost on the way back): that is success, not an error.
    A not-found on the FIRST attempt still raises KeyError."""
    attempts = [0]

    def once():
        attempts[0] += 1
        try:
            return call()
        except KeyError:
            if attempts[0] > 1:
                return "{}"
            raise

    return json.loads(call_with_retry(once, what))


class RlNamespace:
    """The ``client.rl`` surface. Constructed by BasilicaClient; hold no
    credentials here — the compiled core owns auth and transport."""

    def __init__(self, core: Any):
        self._core = core

    # -- clusters ----------------------------------------------------------

    def create_cluster(
        self,
        *,
        base_model: Optional[str] = None,
        gpu_model: Optional[str] = None,
        trainer_gpus: int = 4,
        rollout_gpus: int = 4,
        name: Optional[str] = None,
        min_memory_gb: Optional[int] = None,
        idle_ttl: Optional[str] = None,
        relay: Optional[dict] = None,
        body: Optional[dict] = None,
    ) -> dict:
        """POST /rl/clusters — a warm trainer+rollout GPU pool.

        Certified shapes: 4+4 (H100 for <16B models, H200-class for >=16B —
        admission rejects bad pairings with an actionable message).

        ``relay`` selects bring-your-own storage (wire-shaped dict; the same
        dict works inside a manifest's ``cluster`` block)::

            relay={
                "mode": "byo",
                "endpoint": "https://<acct>.r2.cloudflarestorage.com",
                "bucket": "my-weights",
                "basePrefix": "teams/rl/",          # optional
                "accessKeyId": "...",               # write-only: becomes a
                "secretAccessKey": "...",           #   secret, never echoed
                # or instead of the pair: "credentialsSecret": "my-secret"
            }

        The response then carries ``effectivePrefix`` — the uid-scoped key
        prefix all cluster data lands under; tighten your IAM grant to it.
        Omit ``relay`` for platform-managed storage (today's behavior).
        ``body`` replaces the built request entirely (raw wire dict, escape
        hatch) — no other kwargs are consulted when it is given.
        """
        if body is None:
            if base_model is None or gpu_model is None:
                raise ValueError(
                    "base_model and gpu_model are required (unless a raw body= is given)"
                )

            def fleet(count: int) -> dict:
                return {
                    "replicas": 1,
                    "gpu": _drop_none(
                        {"model": gpu_model, "count": count, "minMemoryGb": min_memory_gb}
                    ),
                }

            body = _drop_none(
                {
                    "name": name,
                    "baseModel": base_model,
                    "trainer": fleet(trainer_gpus),
                    "rollout": fleet(rollout_gpus),
                    "idleTtl": idle_ttl,
                    "relay": relay,
                }
            )
        return json.loads(self._core.rl_create_cluster(json.dumps(body)))

    def rotate_credentials(
        self, name: str, *, access_key_id: str, secret_access_key: str
    ) -> dict:
        """Rotate the storage credentials of a bring-your-own-storage cluster.

        POST /rl/clusters/{name}/credentials. Applies only to clusters
        created with the inline key pair (platform-managed secret);
        clusters using ``credentialsSecret`` update their own secret.

        Sequencing: create the NEW key at your provider first (both keys
        valid), call this, then revoke the OLD key after the returned
        ``rotatedAt`` plus a few seconds — the relay daemon restarts onto
        the new material in that window; in-flight transfers finish on the
        old key. Revoking first fails the running job with
        ``RelayAuthFailed`` (recoverable, but wastes the retry window)."""
        req = {"accessKeyId": access_key_id, "secretAccessKey": secret_access_key}
        return json.loads(
            self._core.rl_rotate_cluster_credentials(name, json.dumps(req))
        )

    def get_cluster(self, name: str) -> dict:
        return _read(lambda: self._core.rl_get_cluster(name), f"get cluster {name!r}")

    def delete_cluster(self, name: str) -> dict:
        """Delete a cluster. Refused (ValueError) while a job is active —
        the error names the blocking job; delete the job first (that IS the
        cancel path). Deleting the namespace's last cluster also tears down
        its RL prerequisites server-side."""
        return json.loads(self._core.rl_delete_cluster(name))

    def delete_job(self, name: str) -> dict:
        """Delete a job — valid in any phase. Deleting a running job IS the
        cancel path (pods are torn down by the operator's stop ladder)."""
        return json.loads(self._core.rl_delete_job(name))

    def wait_cluster(
        self, name: str, timeout_s: float = 1800.0, poll_s: float = 15.0
    ) -> dict:
        """Poll until phase == Ready. Raises RuntimeError immediately on
        Terminating (it can never become Ready — waiting out the full
        timeout would hide the failure), TimeoutError on the deadline.
        Degraded keeps polling: fleets recover from transient unhealth."""
        deadline = time.monotonic() + timeout_s
        failures = 0
        while True:
            try:
                cluster = self.get_cluster(name)
            except (ConnectionError, RuntimeError):
                failures += 1
                if failures >= _POLL_FAILURE_BUDGET:
                    raise
                time.sleep(poll_s)
                continue
            failures = 0
            phase = cluster.get("phase")
            if phase == "Ready":
                return cluster
            if phase in _DEAD_CLUSTER_PHASES:
                raise RuntimeError(f"cluster {name!r} entered {phase}: {cluster}")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"cluster {name!r} not Ready after {timeout_s}s "
                    f"(last phase: {phase!r})"
                )
            time.sleep(poll_s)

    # -- jobs --------------------------------------------------------------

    def create_job(
        self,
        *,
        cluster: Optional[str] = None,
        max_steps: Optional[int] = None,
        name: Optional[str] = None,
        algorithm: str = "grpo",
        # custom reward (user:<name> + inline source); omit for the builtin
        reward_name: Optional[str] = None,
        reward_source: Optional[str] = None,
        judge: bool = False,
        judge_model: Optional[str] = None,
        # custom dataset (public HF repo + column mapping); omit for builtin
        dataset_name: Optional[str] = None,
        dataset_repo: Optional[str] = None,
        dataset_split: Optional[str] = None,
        dataset_config: Optional[str] = None,
        prompt_column: Optional[str] = None,
        answer_column: Optional[str] = None,
        lr: Optional[str] = None,
        body: Optional[dict] = None,
    ) -> dict:
        """POST /rl/jobs — a GRPO training job on a Ready cluster.

        The reward is any deterministic stdlib-Python
        ``reward(prompt, completion, **ctx) -> float``; it runs in an
        isolated credential-free pod. ``judge=True`` exposes
        ``ctx["judge"](prompt)`` backed by an in-cluster judge model
        (requires a custom reward). ``body`` replaces the built request
        entirely — no other kwargs are consulted when it is given.

        Orphan kwargs raise: a ``reward_source`` without ``reward_name`` (or
        dataset fields without ``dataset_name``) would otherwise be silently
        dropped and the BUILTIN reward/dataset would run on a paid GPU job.
        """
        if body is None:
            if cluster is None or max_steps is None:
                raise ValueError(
                    "cluster and max_steps are required (unless a raw body= is given)"
                )
            reward = None
            if reward_name is not None:
                if reward_source is None:
                    raise ValueError("reward_source is required with reward_name")
                reward = {"ref": f"user:{reward_name}", "source": reward_source}
                if judge or judge_model:
                    reward["judge"] = _drop_none({"model": judge_model})
            elif reward_source is not None:
                raise ValueError("reward_name is required with reward_source")
            elif judge or judge_model:
                raise ValueError(
                    "judge requires a custom reward (it is called from your reward code)"
                )
            dataset = None
            if dataset_name is not None:
                dataset = {
                    "ref": f"user:{dataset_name}",
                    "hf": _drop_none(
                        {
                            "repo": dataset_repo,
                            "config": dataset_config,
                            "split": dataset_split,
                            "promptColumn": prompt_column,
                            "answerColumn": answer_column,
                        }
                    ),
                }
            elif any(
                v is not None
                for v in (
                    dataset_repo,
                    dataset_config,
                    dataset_split,
                    prompt_column,
                    answer_column,
                )
            ):
                raise ValueError("dataset_name is required with dataset fields")
            body = _drop_none(
                {
                    "clusterRef": cluster,
                    "name": name,
                    "algorithm": algorithm,
                    "maxSteps": max_steps,
                    "reward": reward,
                    "dataset": dataset,
                    "lr": lr,
                }
            )
        return json.loads(self._core.rl_create_job(json.dumps(body)))

    def get_job(self, name: str) -> dict:
        return _read(lambda: self._core.rl_get_job(name), f"get job {name!r}")

    def wait_job(
        self, name: str, timeout_s: float = 6 * 3600.0, poll_s: float = 30.0
    ) -> dict:
        """Poll until the job is terminal (Succeeded/Failed/TimedOut) and
        return the final document either way — check ``phase`` yourself;
        raising on Failed would hide the failure detail behind an
        exception. Transient poll errors are tolerated up to
        ``_POLL_FAILURE_BUDGET`` consecutive failures — a single LB blip
        must not abort a multi-hour wait."""
        deadline = time.monotonic() + timeout_s
        failures = 0
        while True:
            try:
                job = self.get_job(name)
            except (ConnectionError, RuntimeError):
                failures += 1
                if failures >= _POLL_FAILURE_BUDGET:
                    raise
                time.sleep(poll_s)
                continue
            failures = 0
            if job.get("phase") in _TERMINAL_JOB_PHASES:
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"job {name!r} not terminal after {timeout_s}s "
                    f"(last phase: {job.get('phase')!r})"
                )
            time.sleep(poll_s)

    # -- manifest (declarative: one document -> cluster and/or job) --------

    def submit_manifest(self, manifest: dict) -> dict:
        return json.loads(self._core.rl_submit_manifest(json.dumps(manifest)))

    # -- BYOT policies (#1666; interface doc steps 1+3) --------------------

    def create_policy(
        self,
        name: str,
        *,
        repo: str,
        commit: Optional[str] = None,
        tokenizer_digest: Optional[str] = None,
        bucket: Optional[str] = None,
        storage_mode: Optional[str] = None,
        endpoint: Optional[str] = None,
        region: Optional[str] = None,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        credentials_secret: Optional[str] = None,
        update_format: str = "pulse-bf16-v1",
        backend: Optional[str] = None,
        addressing: Optional[str] = None,
        direct_fetch: Optional[dict] = None,
    ) -> dict:
        """Register a model lineage against platform-managed or BYO storage.

        POST /rl/policies. ``commit`` and ``tokenizer_digest`` may be omitted:
        when either is ``None``, the SDK resolves the immutable HF commit SHA
        and ``tokenizer.json`` SHA-256 via :func:`resolve_hf_model_pins`. Pass
        both explicitly for offline / pinned registration with zero HF calls.

        **Managed Relay (default when no BYO storage kwargs are passed, or
        explicit ``storage_mode="managed"``):**
        Omit ``bucket``, ``endpoint``, ``backend`` and all credential kwargs.
        The platform provisions prefix-isolated storage and returns a one-time
        ``storage`` block (``endpoint``, ``bucket``, ``prefix``, ``accessKeyId``,
        ``secretAccessKey``, ``expiresAt``). Pass the response directly to
        :meth:`basilica.publisher.PolicyStorage.from_managed_policy` to open a
        publishing handle.

        **BYO storage (``storage_mode="byo"`` or passing any BYO storage kwarg):**
        Credentials are WRITE-ONLY platform-side (never echoed back); pass
        EITHER the inline pair OR ``credentials_secret``, exactly one. The
        response's ``effectivePrefix`` is where the lineage lives in your
        bucket — scope a read-only IAM grant to it for the serving fleet.

        ``backend`` picks the storage provider: ``r2`` (default; endpoint
        required), ``s3`` (AWS; ``region`` required, endpoint optional and
        derived as ``https://s3.<region>.amazonaws.com``, virtual-hosted
        addressing by default) or ``s3-compatible`` (for example MinIO;
        endpoint required, region defaults to ``us-east-1``, path-style
        addressing by default). ``addressing`` (``"virtual"`` or
        ``"path"``) overrides the backend's default style.

        ``direct_fetch`` lets rollout sessions download anchors straight
        from your bucket with short-lived, single-object presigned URLs
        instead of streaming every byte through the policy's relay. It is
        sent as the API's ``storage.directFetch`` block (camelCase keys),
        for example ``{"mode": "on", "signer": "static-dedicated",
        "dedicatedReadOnlyKey": True}`` for a read-only key used for nothing
        else, or ``{"mode": "on", "signer": "sts", "stsRoleArn": "arn:...",
        "egressCostAcknowledged": True}`` on AWS S3. On ``backend="s3"`` AWS
        bills you egress for every session's anchor download, so the server
        refuses ``mode: on`` without ``egressCostAcknowledged``. Omitted, the
        relay carries every byte."""
        from basilica.publisher import check_storage

        mode = storage_mode.strip() if isinstance(storage_mode, str) else storage_mode
        if mode not in (None, "", "byo", "managed"):
            raise ValueError(
                f"storage_mode must be 'byo' or 'managed' (got {storage_mode!r})"
            )

        caller_fields = (
            ("bucket", bucket),
            ("endpoint", endpoint),
            ("region", region),
            ("backend", backend),
            ("addressing", addressing),
            ("credentials_secret", credentials_secret),
            ("access_key_id", access_key_id),
            ("secret_access_key", secret_access_key),
            ("direct_fetch", direct_fetch),
        )
        has_any_byo_field = any(v is not None for _, v in caller_fields)
        if mode in (None, "") and not has_any_byo_field:
            mode = "managed"

        if mode == "managed":
            for field_name, value in caller_fields:
                if value is not None:
                    raise ValueError(
                        f"{field_name} cannot be set when storage_mode='managed': "
                        "the platform owns the bucket and mints credentials"
                    )
            storage_payload: dict[str, Any] = {"mode": "managed"}
        else:
            effective_backend = "r2" if backend is None else backend
            if bucket is None or not str(bucket).strip():
                raise ValueError(
                    "bucket is required in BYO storage mode (or pass storage_mode='managed')"
                )
            check_storage(effective_backend, endpoint, region, addressing)
            if direct_fetch is not None and not isinstance(direct_fetch, Mapping):
                raise ValueError(
                    "direct_fetch must be a dict of storage.directFetch settings, "
                    f"got {type(direct_fetch).__name__}"
                )
            # Same fail-fast standard as the revision grammar: the exactly-one
            # credential contract is checkable without a server round-trip.
            inline = access_key_id is not None or secret_access_key is not None
            if inline and credentials_secret is not None:
                raise ValueError(
                    "pass EITHER the inline key pair OR credentials_secret — not both"
                )
            if inline and (access_key_id is None or secret_access_key is None):
                raise ValueError(
                    "the inline credential form needs BOTH access_key_id and "
                    "secret_access_key"
                )
            if not inline and credentials_secret is None:
                raise ValueError(
                    "storage credentials are required: pass access_key_id + "
                    "secret_access_key, or credentials_secret"
                )
            storage_payload = _drop_none(
                {
                    "backend": effective_backend,
                    "bucket": bucket,
                    "endpoint": endpoint,
                    "region": region,
                    "addressing": addressing,
                    "credentialsSecret": credentials_secret,
                    "accessKeyId": access_key_id,
                    "secretAccessKey": secret_access_key,
                    "directFetch": (
                        dict(direct_fetch) if direct_fetch is not None else None
                    ),
                }
            )

        if commit is None or tokenizer_digest is None:
            resolved_commit, resolved_digest = resolve_hf_model_pins(repo)
            if commit is None:
                commit = resolved_commit
            if tokenizer_digest is None:
                tokenizer_digest = resolved_digest

        body = _drop_none(
            {
                "name": name,
                "baseModel": {
                    "repo": repo,
                    "commit": commit,
                    "tokenizerDigest": tokenizer_digest,
                },
                "updateFormat": update_format,
                "storage": storage_payload,
            }
        )
        return json.loads(self._core.rl_create_policy(json.dumps(body)))

    def get_policy(self, name: str) -> dict:
        return _read(lambda: self._core.rl_get_policy(name), f"get policy {name!r}")

    def list_policies(self) -> dict:
        """List every BYOT policy in the calling account's namespace
        (GET /rl/policies): ``{"policies": [...]}``."""
        return _read(lambda: self._core.rl_list_policies(), "list policies")

    def delete_policy(self, name: str) -> dict:
        """Delete a policy registration. The revisions' artifacts stay in
        YOUR bucket. A transient failure is retried; when a retry finds the
        policy already gone (the first attempt landed but its response was
        lost) the delete counts as done and ``{}`` is returned."""
        return _delete(lambda: self._core.rl_delete_policy(name), f"delete policy {name!r}")

    def rotate_policy_credentials(
        self, policy: str, *, access_key_id: str, secret_access_key: str
    ) -> dict:
        """Rotate a policy's storage credentials — the cluster rotation's
        BYOT twin (POST /rl/policies/{name}/credentials).

        Applies only to policies registered with the inline key pair
        (platform-managed secret); a policy using ``credentialsSecret``
        is refused — update your own Secret, then restart the policy's
        relay daemon yourself (its credentials are read at process
        start).

        Sequencing: create the NEW key at your provider first (both keys
        valid), call this, then revoke the OLD key after the returned
        ``rotatedAt`` plus a couple of minutes — the daemon rolls onto
        the new material in that window. Revoking first fails every
        session replica's artifact fetch with ``RelayAuthFailed`` until
        the roll lands (recoverable, but avoidable)."""
        req = {"accessKeyId": access_key_id, "secretAccessKey": secret_access_key}
        return json.loads(
            self._core.rl_rotate_policy_credentials(policy, json.dumps(req))
        )

    def get_revision(self, policy: str, revision: str) -> dict:
        """One revision's registry state (Validated | Loading | Active |
        Rejected | Superseded). Once the serving replicas report numerics
        probes the record also carries a ``probes`` block (see
        :meth:`basilica.publisher.RlPolicyHandle.revision_probes`)."""
        return _read(
            lambda: self._core.rl_get_revision(policy, revision),
            f"get revision {policy!r}/{revision!r}",
        )

    def policy(
        self,
        name: str,
        *,
        storage: "PolicyStorage",
        anchor_every: int = 30,
        work_dir: Optional[str] = None,
        base_match: Optional[bool] = None,
        base_exclude_prefixes: Sequence[str] = (),
    ) -> "RlPolicyHandle":
        """Open a publishing handle on a policy lineage.

        ``storage`` is a :class:`basilica.publisher.PolicyStorage` — YOUR
        bucket coordinates; artifact bytes upload straight from the trainer
        to your storage and never transit the platform. ``work_dir`` stages
        artifacts before upload (anchors are ~15 GB for 7B — point it at
        real disk where /tmp is tmpfs). The heavy publisher dependencies
        (torch, xxhash, zstandard, safetensors, boto3) are imported lazily
        here — ``pip install 'basilica-sdk[publisher]'``."""
        from basilica.publisher import RlPolicyHandle

        return RlPolicyHandle(
            self._core,
            name,
            storage=storage,
            anchor_every=anchor_every,
            work_dir=work_dir,
            base_match=base_match,
            base_exclude_prefixes=base_exclude_prefixes,
        )

    # -- BYOT rollout sessions (#1666; interface doc steps 2+5+6) ----------

    def create_session(
        self,
        policy: str,
        *,
        gpu_model: str,
        gpu_count: Optional[int] = None,
        replicas: int = 1,
        preset: Optional[str] = None,
        min_gpu_memory_gb: Optional[int] = None,
        interconnect: Optional[str] = None,
        geo: Optional[str] = None,
        min_cuda_version: Optional[str] = None,
        activation: Optional[str] = None,
        memory_gib: Optional[int] = None,
        cpu_cores: Optional[int] = None,
        serving: Optional[dict] = None,
        engine: Optional[dict] = None,
        max_model_len: Optional[int] = None,
        enable_prefix_caching: Optional[bool] = None,
        language_model_only: Optional[bool] = None,
        max_num_seqs: Optional[int] = None,
        max_num_batched_tokens: Optional[int] = None,
        enable_chunked_prefill: Optional[bool] = None,
        kv_cache_dtype: Optional[Literal["auto", "fp8"]] = None,
        expert_parallel: Optional[bool] = None,
        gpu_memory_utilization: Optional[float] = None,
        idle_park_after_minutes: Optional[int] = None,
    ) -> dict:
        """Start a rollout session: a PRIVATE, token-gated vLLM fleet
        serving one policy (POST /rl/rollout-sessions).

        The response's ``token`` is shown ONCE — the platform stores only
        its hash. NOT idempotent: a retry after a lost response creates a
        second fleet (bounded by the per-tenant cap); list your
        sessions before retrying. ``activation`` defaults to ``async``
        (the training idiom); v1 refuses ``sync`` until the activation
        barrier ships.

        ``interconnect`` (``"SXM"``, ``"SXM4"``, ``"SXM5"``, ``"SXM6"``,
        ``"PCIE"``, ``"PCIE-NVLINK"``), ``geo`` (``"US"``, ``"CA"``, ``"EU"``,
        ``"APAC"``) and ``min_cuda_version`` (e.g. ``"13.0"``) constrain GPU
        placement on ``fleet.gpu``.

        ``engine`` selects the serving engine line, e.g. ``{"vllm": "0.33"}``
        (required for 125B / MoE models, router replay, keep mode, and
        ``language_model_only``). Omit for the default ``0.11`` line.

        ``memory_gib`` sets each replica pod's memory in GiB (1 to 1024),
        in place of the platform's per-GPU default. Use it when the
        model's host memory need doesn't track GPU count, e.g. a large
        MoE served on one GPU or a 125B model with host-resident tables.
        Omit it for the default sizing.

        ``cpu_cores`` sets each replica pod's CPU in whole cores (1 to
        128), in place of the platform's per-GPU default. Use it when
        loading is CPU bound regardless of GPU count, e.g. hashing and
        exporting a large anchor on one GPU. Omit it for the default
        sizing.

        ``serving`` is the session's serving settings, sent as the API's
        ``serving`` block (camelCase keys), for example
        ``{"logprobsMode": "processed", "maxLogprobs": 32,
        "probes": {"everyN": 4}, "sparseApply": True}``. The convenience
        kwargs ``max_model_len`` (256 to 262144 -> ``maxModelLen``),
        ``language_model_only`` (vLLM 0.33 line -> ``languageModelOnly``),
        ``expert_parallel`` (requires ``gpu_count >= 2`` ->
        ``expertParallel``), and ``gpu_memory_utilization`` (0.50 to 0.98
        -> ``gpuMemoryUtilization``) merge into ``serving`` without
        mutating the caller's dict. Omit them for the defaults.

        ``idle_park_after_minutes`` parks the session automatically after
        that many minutes with no requests and no weight activity (``0``
        never parks; otherwise 15 to 1440). Omit it for the platform default
        (60). A parked session keeps its identity and lineage; resume it to
        continue. :meth:`get_session` then shows ``parkedReason: "idle"``."""
        if serving is not None and not isinstance(serving, Mapping):
            raise ValueError(
                f"serving must be a dict of serving settings, got {type(serving).__name__}"
            )
        if engine is not None and not isinstance(engine, Mapping):
            raise ValueError(
                f"engine must be a dict of engine settings, got {type(engine).__name__}"
            )
        if preset is not None:
            if not isinstance(preset, str) or preset.strip().lower() not in RL_MODEL_PRESETS:
                valid = ", ".join(sorted(RL_MODEL_PRESETS))
                raise ValueError(
                    f"preset must be one of ({valid}), got {preset!r}"
                )
            p_cfg = RL_MODEL_PRESETS[preset.strip().lower()]
            if gpu_count is None:
                gpu_count = p_cfg["gpu_count"]
            if memory_gib is None:
                memory_gib = p_cfg["memory_gib"]
            if cpu_cores is None:
                cpu_cores = p_cfg["cpu_cores"]
            if engine is None:
                engine = dict(p_cfg["engine"])
            caller_serving_keys = set(serving.keys()) if serving is not None else set()
            if max_model_len is None and "maxModelLen" not in caller_serving_keys:
                max_model_len = p_cfg["max_model_len"]
            if gpu_memory_utilization is None and "gpuMemoryUtilization" not in caller_serving_keys:
                gpu_memory_utilization = p_cfg["gpu_memory_utilization"]
            if (
                language_model_only is None
                and "languageModelOnly" not in caller_serving_keys
                and "language_model_only" in p_cfg
            ):
                language_model_only = p_cfg["language_model_only"]
            if (
                expert_parallel is None
                and "expertParallel" not in caller_serving_keys
                and p_cfg.get("expert_parallel")
                and isinstance(gpu_count, int)
                and gpu_count >= 2
            ):
                expert_parallel = True
            serving_out: dict[str, Any] = dict(p_cfg.get("serving", {}))
            if serving is not None:
                serving_out.update(serving)
        else:
            if gpu_count is None:
                raise ValueError("gpu_count is required when preset is not set")
            serving_out = dict(serving) if serving is not None else {}

        def _set_serving(wire_key: str, kw_name: str, value: Any) -> None:
            if wire_key in serving_out:
                raise ValueError(
                    f"pass {kw_name} either as a keyword argument or inside "
                    f"serving[{wire_key!r}], not both"
                )
            serving_out[wire_key] = value

        for name, key, value, cap in (
            ("max_num_seqs", "maxNumSeqs", max_num_seqs, 1024),
            ("max_num_batched_tokens", "maxNumBatchedTokens", max_num_batched_tokens, 262144),
        ):
            if value is not None:
                if type(value) is not int or not 1 <= value <= cap:
                    raise ValueError(f"{name} must be an int from 1 to {cap}")
                _set_serving(key, name, value)
        if enable_chunked_prefill is not None:
            if not isinstance(enable_chunked_prefill, bool):
                raise ValueError("enable_chunked_prefill must be a bool")
            _set_serving("enableChunkedPrefill", "enable_chunked_prefill", enable_chunked_prefill)
        if kv_cache_dtype is not None:
            if kv_cache_dtype not in ("auto", "fp8"):
                raise ValueError("kv_cache_dtype must be auto or fp8")
            _set_serving("kvCacheDtype", "kv_cache_dtype", kv_cache_dtype)
        if max_model_len is not None:
            if (
                isinstance(max_model_len, bool)
                or not isinstance(max_model_len, int)
                or not _MAX_MODEL_LEN_MIN <= max_model_len <= _MAX_MODEL_LEN_MAX
            ):
                raise ValueError(
                    f"max_model_len must be an int from {_MAX_MODEL_LEN_MIN} to "
                    f"{_MAX_MODEL_LEN_MAX}, got {max_model_len!r}"
                )
            _set_serving("maxModelLen", "max_model_len", max_model_len)
        if enable_prefix_caching is not None:
            if not isinstance(enable_prefix_caching, bool):
                raise ValueError("enable_prefix_caching must be a bool")
            _set_serving("enablePrefixCaching", "enable_prefix_caching", enable_prefix_caching)
        if language_model_only is not None:
            if not isinstance(language_model_only, bool):
                raise ValueError(
                    f"language_model_only must be a bool, got {language_model_only!r}"
                )
            _set_serving("languageModelOnly", "language_model_only", language_model_only)
        if expert_parallel is not None:
            if not isinstance(expert_parallel, bool):
                raise ValueError(
                    f"expert_parallel must be a bool, got {expert_parallel!r}"
                )
            if expert_parallel and gpu_count < 2:
                raise ValueError(
                    f"expert_parallel requires gpu_count >= 2, got {gpu_count!r}"
                )
            _set_serving("expertParallel", "expert_parallel", expert_parallel)
        if gpu_memory_utilization is not None:
            if (
                isinstance(gpu_memory_utilization, bool)
                or not isinstance(gpu_memory_utilization, (int, float))
                or not math.isfinite(gpu_memory_utilization)
                or not _GPU_MEM_UTIL_MIN <= float(gpu_memory_utilization) <= _GPU_MEM_UTIL_MAX
            ):
                raise ValueError(
                    f"gpu_memory_utilization must be a number from {_GPU_MEM_UTIL_MIN:.2f} "
                    f"to {_GPU_MEM_UTIL_MAX:.2f}, got {gpu_memory_utilization!r}"
                )
            _set_serving(
                "gpuMemoryUtilization",
                "gpu_memory_utilization",
                float(gpu_memory_utilization),
            )

        if memory_gib is not None and (
            isinstance(memory_gib, bool)
            or not isinstance(memory_gib, int)
            or not 1 <= memory_gib <= _SESSION_MEMORY_GIB_MAX
        ):
            raise ValueError(
                f"memory_gib must be an int from 1 to {_SESSION_MEMORY_GIB_MAX} "
                f"(GiB per replica pod), got {memory_gib!r}"
            )
        if cpu_cores is not None and (
            isinstance(cpu_cores, bool)
            or not isinstance(cpu_cores, int)
            or not 1 <= cpu_cores <= _SESSION_CPU_CORES_MAX
        ):
            raise ValueError(
                f"cpu_cores must be an int from 1 to {_SESSION_CPU_CORES_MAX} "
                f"(cores per replica pod), got {cpu_cores!r}"
            )
        if idle_park_after_minutes is not None and (
            isinstance(idle_park_after_minutes, bool)
            or not isinstance(idle_park_after_minutes, int)
            or not (
                idle_park_after_minutes == 0
                or _IDLE_PARK_MIN <= idle_park_after_minutes <= _IDLE_PARK_MAX
            )
        ):
            raise ValueError(
                "idle_park_after_minutes must be 0 (never) or an int from "
                f"{_IDLE_PARK_MIN} to {_IDLE_PARK_MAX}, got {idle_park_after_minutes!r}"
            )
        body = _drop_none(
            {
                "policy": policy,
                "fleet": {
                    "replicas": replicas,
                    "gpu": _drop_none(
                        {
                            "model": gpu_model,
                            "count": gpu_count,
                            "minMemoryGb": min_gpu_memory_gb,
                            "interconnect": interconnect,
                            "geo": geo,
                            "minCudaVersion": min_cuda_version,
                        }
                    ),
                },
                "activation": activation,
                "memoryGib": memory_gib,
                "cpuCores": cpu_cores,
                "serving": (
                    serving_out if (serving is not None or serving_out) else None
                ),
                "engine": dict(engine) if engine is not None else None,
                "idleParkAfterMinutes": idle_park_after_minutes,
            }
        )
        return json.loads(self._core.rl_create_session(json.dumps(body)))

    def get_session(self, session_uid: str) -> dict:
        """A session's lifecycle state (never echoes the token):
        ``sessionUid``, ``state``, ``policy``, ``chainHead``, ``url`` and
        ``conditions``, plus, from servers that send them, ``serving`` (the
        effective serving settings, defaults filled in), ``engine`` (for
        example ``{"vllm": "0.11.0"}``), ``replicas`` (each replica's
        ``pod``, ``gpuProduct``, ``driver`` and ``provider``) and
        ``parkedReason`` (``"idle"`` while the platform has parked the session
        after its idle threshold). Fields this SDK does not know yet are
        passed through unchanged."""
        return _read(
            lambda: self._core.rl_get_session(session_uid), f"get session {session_uid}"
        )

    def wait_session(
        self,
        session_uid: str,
        *,
        timeout_s: float = 1800.0,
        poll_s: float = 10.0,
        on_progress: Optional[Callable[[dict, float], Any]] = None,
        fail_on_offering_unavailable_s: Optional[float] = None,
    ) -> dict:
        """Poll ``get_session`` until ``state == "active"`` and report each
        ``Startup`` stage transition.

        Calls ``on_progress(session, elapsed_s)`` (when given) and logs at INFO
        level whenever ``state`` or any ``Startup`` condition changes, so
        callers see ``Scheduling -> ValidatingNode -> PullingImage ->
        LoadingModel -> active`` instead of waiting silently.

        Raises ``RuntimeError`` immediately if the session enters ``failed``,
        ``terminating``, or ``parked``, or if ``fail_on_offering_unavailable_s``
        is set and ``Startup/OfferingUnavailable`` persists for at least that
        many seconds. Raises ``TimeoutError`` on ``timeout_s`` with the last
        ``state`` and ``Startup`` condition detail. Tolerates up to
        ``_POLL_FAILURE_BUDGET`` consecutive transient poll failures."""
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s < 0
        ):
            raise ValueError(f"timeout_s must be a non-negative finite number, got {timeout_s!r}")
        if (
            isinstance(poll_s, bool)
            or not isinstance(poll_s, (int, float))
            or not math.isfinite(poll_s)
            or poll_s <= 0
        ):
            raise ValueError(f"poll_s must be a positive finite number, got {poll_s!r}")
        if on_progress is not None and not callable(on_progress):
            raise ValueError(
                f"on_progress must be callable or None, got {type(on_progress).__name__}"
            )
        if fail_on_offering_unavailable_s is not None and (
            isinstance(fail_on_offering_unavailable_s, bool)
            or not isinstance(fail_on_offering_unavailable_s, (int, float))
            or not math.isfinite(fail_on_offering_unavailable_s)
            or fail_on_offering_unavailable_s < 0
        ):
            raise ValueError(
                "fail_on_offering_unavailable_s must be a non-negative finite number or None, "
                f"got {fail_on_offering_unavailable_s!r}"
            )

        started = time.monotonic()
        deadline = started + timeout_s
        failures = 0
        last_progress: Optional[tuple[Optional[str], tuple[tuple[str, str], ...]]] = None
        unavail_since: Optional[float] = None

        while True:
            try:
                session = self.get_session(session_uid)
            except (ConnectionError, RuntimeError):
                failures += 1
                if failures >= _POLL_FAILURE_BUDGET:
                    raise
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(
                        f"session {session_uid!r} not active after {timeout_s}s "
                        "(poll failed repeatedly)"
                    )
                time.sleep(min(poll_s, max(0.0, deadline - now)))
                continue

            failures = 0
            now = time.monotonic()
            elapsed = now - started
            state = session.get("state")
            startup = _startup_conditions(session)
            detail = _format_startup_conditions(startup)

            progress_key = (state, startup)
            if progress_key != last_progress:
                last_progress = progress_key
                if detail:
                    _log.info(
                        "session %s state=%s elapsed=%.0fs (%s)",
                        session_uid,
                        state,
                        elapsed,
                        detail,
                    )
                else:
                    _log.info(
                        "session %s state=%s elapsed=%.0fs",
                        session_uid,
                        state,
                        elapsed,
                    )
                if on_progress is not None:
                    on_progress(session, elapsed)

            if state == "active":
                return session

            if state in _DEAD_SESSION_STATES:
                suffix = f" ({detail})" if detail else ""
                raise RuntimeError(
                    f"session {session_uid!r} entered {state!r} before becoming active{suffix}"
                )

            has_offering_unavail = any(reason == "OfferingUnavailable" for reason, _ in startup)
            if has_offering_unavail:
                if unavail_since is None:
                    unavail_since = now
                if (
                    fail_on_offering_unavailable_s is not None
                    and (now - unavail_since) >= fail_on_offering_unavailable_s
                ):
                    suffix = f": {detail}" if detail else ""
                    raise RuntimeError(
                        f"session {session_uid!r} has no matching GPU offering after "
                        f"{now - unavail_since:.0f}s{suffix}"
                    )
            else:
                unavail_since = None

            if now >= deadline:
                suffix = f", startup: {detail}" if detail else ""
                raise TimeoutError(
                    f"session {session_uid!r} not active after {timeout_s}s "
                    f"(last state: {state!r}{suffix})"
                )

            time.sleep(min(poll_s, max(0.0, deadline - now)))

    def list_sessions(self, *, policy: Optional[str] = None) -> dict:
        """List live rollout sessions in the calling account's namespace
        (GET /rl/rollout-sessions), optionally filtered to one ``policy``:
        ``{"sessions": [...]}``."""
        return _read(
            lambda: self._core.rl_list_sessions(policy),
            f"list sessions (policy={policy!r})" if policy else "list sessions",
        )

    def delete_session(self, session_uid: str) -> dict:
        """Stop a session. The policy and every revision stay in YOUR
        bucket — a new session resumes the lineage. Servers that support
        it add ``usage``: the session's usage as of the delete, with
        ``final: false`` (the draining replicas' last counters are still
        to come; ``session_usage`` returns the final totals). A transient
        failure is retried; when a retry finds the session already gone
        (the first attempt landed but its response was lost) the delete
        counts as done and ``{}`` is returned."""
        return _delete(
            lambda: self._core.rl_delete_session(session_uid), f"delete session {session_uid}"
        )

    def session_usage(self, session_uid: str) -> dict:
        """Usage & cost, any time (interface doc step 7):
        ``gpuHours`` (fleet devices × wall-clock), ``promptTokens`` /
        ``completionTokens`` and ``samplingUtilization`` from the
        session's own replicas, plus ``costUsd`` /
        ``effectiveCostPerMTok`` when the platform has a configured rate
        (ABSENT otherwise — never invented).

        Also works after the session was deleted: the response then
        carries ``deletedAt`` (epoch seconds; ``gpuHours`` stop there) and
        ``final``, which turns ``true`` within about a minute, once the
        draining replicas' last counters are in. Deleted sessions stay
        readable for the platform's retention window (30 days by
        default)."""
        return _read(
            lambda: self._core.rl_get_session_usage(session_uid),
            f"get usage of session {session_uid}",
        )

    def access(self) -> dict:
        """This account's BYOT beta access: ``{"byot": "granted"}``, or
        ``{"byot": "none" | "revoked" | "disabled", "detail": "..."}`` with
        what to tell the user. Only ``granted`` admits new BYOT work
        (policies, revisions, sessions, resume). Readable without access, so
        check it before renting anything. A platform that cannot tell answers
        503, never ``granted``; that raises after the usual retries."""
        return _read(lambda: self._core.rl_get_access(), "check BYOT access")

    def list_usage(
        self,
        since: "str | int | float | datetime.date | datetime.datetime | None" = None,
        policy: Optional[str] = None,
    ) -> dict:
        """Usage of every rollout session of the account, live and
        deleted, newest first: ``{"sessions": [{"sessionUid", "policy",
        "createdAt", "usage": {...}}], "totals": {...}}``. Each ``usage``
        has the ``session_usage`` shape (``final`` / ``deletedAt`` for
        deleted sessions); ``totals`` sums ``gpuHours``, tokens, requests
        and ``costUsd`` (absent without a configured rate).

        ``since`` keeps the sessions still running at or after it: epoch
        seconds, a ``datetime`` (naive means UTC), a ``date`` (its UTC
        midnight), or a string the server parses (RFC 3339 or
        ``YYYY-MM-DD``). ``policy`` keeps one policy's sessions."""
        return _read(
            lambda: self._core.rl_list_usage(_since_param(since), policy), "list usage"
        )

    def park_session(self, session_uid: str) -> dict:
        """Park a session: the fleet scales away and new gpu-hours stop
        with it; the URL, token and policy binding all survive."""
        return json.loads(self._core.rl_park_session(session_uid))

    def resume_session(self, session_uid: str) -> dict:
        """Resume a parked session on the SAME lineage (the fleet
        replays the newest Active revision). Poll ``get_session`` until
        ``active``."""
        return json.loads(self._core.rl_resume_session(session_uid))

    def open_session(
        self,
        url: str,
        token: str,
        *,
        publisher: "Any" = None,
        telemetry: Any = None,
        session_uid: Optional[str] = None,
        timeout: float = 1800.0,
        retry_budget_s: float = 300.0,
    ) -> "Any":
        """Open a serving client on a session (interface doc steps 5+6):
        ``generate()`` speaks the training dialect (token IDs both ways,
        sampler logprobs, revision assertion, servedRevision). Attach a
        publisher (``client.rl.policy(...)``) and the step-6 loop runs on
        one object — generate / publish / wait_until_active. Pass
        ``session_uid`` and ``usage()`` / ``park()`` / ``resume()`` work
        on the same object too (they call the platform API, not the
        session). A draining replica or an engine fault (HTTP 503), and a
        session that cannot be reached (DNS, connect, reset, timeout), are
        retried for up to ``retry_budget_s`` seconds (0 disables).

        With ``session_uid`` the session is read once to learn its
        ``serving.weightUpdate`` (``client.weight_update``): a keep session
        needs revision spans on every generate. A server without the field,
        or a failed read, leaves it None (drain behaviour; the client still
        learns keep mode from the session's first refusal)."""
        from basilica.session import RlSessionClient

        weight_update = None
        if session_uid:
            try:
                serving = self.get_session(session_uid).get("serving")
                found = serving.get("weightUpdate") if isinstance(serving, dict) else None
                weight_update = dict(found) if isinstance(found, dict) else None
            except Exception as e:  # noqa: BLE001 -- the mode is an optimisation here
                _log.warning("could not read session %s's weight update mode: %s", session_uid, e)
        return RlSessionClient(
            url,
            token,
            publisher=publisher,
            telemetry=telemetry,
            api=self if session_uid else None,
            session_uid=session_uid,
            timeout=timeout,
            retry_budget_s=retry_budget_s,
            weight_update=weight_update,
        )

    def watch(self, policy: Optional[str] = None, **kwargs: Any) -> Any:
        """Serve a local read-only dashboard for a BYOT run, or without a
        policy every rollout session of the account, reading the API through
        this client. Same arguments as :func:`basilica.rl_watch.watch`."""
        from basilica.rl_watch import watch as _watch

        return _watch(policy, client=self, **kwargs)

    def suggest_session_config(
        self,
        preset_or_model: str,
        *,
        gpu_model: str = "A100",
        gpu_count: Optional[int] = None,
    ) -> dict[str, Any]:
        """Delegate to :func:`suggest_session_config` for model-aware sizing."""
        return suggest_session_config(
            preset_or_model, gpu_model=gpu_model, gpu_count=gpu_count
        )

    def doctor(
        self,
        *,
        gpu_model: Optional[str] = None,
        gpu_count: Optional[int] = None,
        memory_gib: Optional[int] = None,
        interconnect: Optional[str] = None,
    ) -> dict[str, Any]:
        """Zero-cost BYOT preflight check before spending credits (#4664).

        Inspects BYOT access, credit balance, active policies/sessions, and
        (when available on the client) matching Secure Cloud GPU inventory &
        host RAM headroom. Returns a structured report with ``ready``,
        ``errors`` and actionable ``warnings``.
        """
        errors: list[str] = []
        warnings: list[str] = []

        byot_access = self.access()
        if byot_access.get("byot") != "granted":
            detail = byot_access.get("detail") or byot_access.get("byot")
            errors.append(f"BYOT access is not granted: {detail}")

        balance_usd: Optional[float] = None
        if hasattr(self._core, "get_balance"):
            try:
                bal = self._core.get_balance()
                raw_bal = bal.get("balance") if isinstance(bal, Mapping) else getattr(bal, "balance", None)
                if raw_bal is not None:
                    balance_usd = float(raw_bal)
                    if balance_usd <= 0.0:
                        errors.append(
                            "account balance is $0.00; top up credits before launching a session"
                        )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"could not read account balance: {exc}")

        policies_list: list[Any] = []
        sessions_list: list[Any] = []
        try:
            pols = self.list_policies()
            if isinstance(pols, Mapping) and isinstance(pols.get("policies"), list):
                policies_list = pols["policies"]
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"could not list policies: {exc}")
        try:
            sess = self.list_sessions()
            if isinstance(sess, Mapping) and isinstance(sess.get("sessions"), list):
                sessions_list = sess["sessions"]
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"could not list sessions: {exc}")

        matching_offerings: list[dict[str, Any]] = []
        min_hourly_usd: Optional[float] = None
        max_node_ram_gb: Optional[int] = None
        if hasattr(self._core, "list_secure_cloud_gpus"):
            try:
                offerings = self._core.list_secure_cloud_gpus()
                want_model = gpu_model.strip().lower() if isinstance(gpu_model, str) and gpu_model.strip() else None
                want_ic = interconnect.strip().lower() if isinstance(interconnect, str) and interconnect.strip() else None
                for off in offerings or []:
                    avail = off.get("availability") if isinstance(off, Mapping) else getattr(off, "availability", False)
                    if not avail:
                        continue
                    gtype = str(off.get("gpu_type") if isinstance(off, Mapping) else getattr(off, "gpu_type", ""))
                    gcnt = int(off.get("gpu_count") if isinstance(off, Mapping) else getattr(off, "gpu_count", 0))
                    ic = off.get("interconnect") if isinstance(off, Mapping) else getattr(off, "interconnect", None)
                    ram_gb = off.get("system_memory_gb") if isinstance(off, Mapping) else getattr(off, "system_memory_gb", None)
                    rate_raw = (
                        off.get("hourly_rate_per_gpu")
                        if isinstance(off, Mapping)
                        else getattr(off, "hourly_rate_per_gpu", None)
                    )
                    if rate_raw is None:
                        rate_raw = off.get("hourly_rate") if isinstance(off, Mapping) else getattr(off, "hourly_rate", None)
                    prov = str(off.get("provider") if isinstance(off, Mapping) else getattr(off, "provider", ""))
                    reg = str(off.get("region") if isinstance(off, Mapping) else getattr(off, "region", ""))
                    if want_model and want_model not in gtype.lower():
                        continue
                    if gpu_count is not None and gcnt != gpu_count:
                        continue
                    if want_ic and (not ic or want_ic not in str(ic).lower()):
                        continue
                    node_rate = float(rate_raw) * gcnt if rate_raw is not None else None
                    ram_int = int(ram_gb) if ram_gb is not None else None
                    matching_offerings.append(
                        {
                            "gpuType": gtype,
                            "gpuCount": gcnt,
                            "nodeHourlyUsd": round(node_rate, 3) if node_rate is not None else None,
                            "systemMemoryGb": ram_int,
                            "interconnect": ic,
                            "provider": prov,
                            "region": reg,
                        }
                    )
                matching_offerings.sort(
                    key=lambda item: (
                        item["nodeHourlyUsd"] is None,
                        item["nodeHourlyUsd"] if item["nodeHourlyUsd"] is not None else 0.0,
                    )
                )
                rates = [o["nodeHourlyUsd"] for o in matching_offerings if o["nodeHourlyUsd"] is not None]
                rams = [o["systemMemoryGb"] for o in matching_offerings if o["systemMemoryGb"] is not None]
                if rates:
                    min_hourly_usd = min(rates)
                if rams:
                    max_node_ram_gb = max(rams)
                if (gpu_model or gpu_count is not None or interconnect) and not matching_offerings:
                    errors.append(
                        f"no available GPU offerings match gpu_model={gpu_model!r} "
                        f"gpu_count={gpu_count!r} interconnect={interconnect!r}"
                    )
                if memory_gib is not None and max_node_ram_gb is not None:
                    safe_cap = int(max_node_ram_gb * 0.90)
                    if memory_gib > safe_cap:
                        warnings.append(
                            f"requested memory_gib={memory_gib} exceeds ~90% of max matching node RAM "
                            f"({max_node_ram_gb} GB; safe cap ~{safe_cap} GiB) and may stall in Scheduling"
                        )
                if balance_usd is not None and min_hourly_usd is not None and 0.0 < balance_usd < min_hourly_usd:
                    warnings.append(
                        f"balance (${balance_usd:.2f}) is below 1 hour of the cheapest matching node "
                        f"(${min_hourly_usd:.2f}/hr); session creation may fail the 1-hour credit gate"
                    )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"could not inspect GPU catalog: {exc}")

        return {
            "ready": len(errors) == 0,
            "byotAccess": byot_access,
            "balanceUsd": balance_usd,
            "activePolicies": len(policies_list),
            "activeSessions": len(sessions_list),
            "matchingOfferingsCount": len(matching_offerings),
            "matchingOfferings": matching_offerings[:10],
            "minNodeHourlyUsd": min_hourly_usd,
            "maxNodeRamGb": max_node_ram_gb,
            "errors": errors,
            "warnings": warnings,
        }

    def wandb_monitor(
        self,
        session_uid: str,
        *,
        run: Any = None,
        run_group: Optional[str] = None,
        poll_interval_s: float = 15.0,
        prefix: str = "basilica",
    ) -> Any:
        """Buffer startup and usage for a trainer-owned logging call.

        Pass the monitor to ``open_session(telemetry=...)`` or call its
        ``snapshot()`` directly. A supplied ``run`` receives final summary
        fields only. Set ``run_group`` to create a separate wall-clock run.
        """
        from basilica.rl_wandb import WandbSessionMonitor

        return WandbSessionMonitor(
            self,
            session_uid,
            run=run,
            run_group=run_group,
            poll_interval_s=poll_interval_s,
            prefix=prefix,
        )
