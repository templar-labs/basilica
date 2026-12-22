"""BYOT publisher (#1666, SDK 0.36; interface doc steps 3+6).

Trainer-side revision publishing for a BYOT policy lineage: BF16 state ->
PULSE sparse patch (or safetensors anchor) -> upload to the CUSTOMER's own
bucket under the policy's ``effectivePrefix`` -> manifest POST. The platform
never sees weight bytes and never receives storage credentials on this path:
the upload talks straight to the customer's S3-compatible endpoint with the
customer's own credential chain.

Everything here is reproducible without the SDK (no lock-in, by design):
an anchor is a safetensors file with ``pulse.step``/``pulse.stateDigest``
metadata, a patch is a PULSEPT1 envelope (contracts doc C2.4-C2.5), and a
publish is one ``PUT`` + one ``POST /rl/policies/{name}/revisions`` with the
artifact's sha256 and the whole-state xxh3 digest.

Dependency contract: importing this module is cheap; the heavy publisher
dependencies (torch, numpy, xxhash, zstandard, safetensors, boto3) load
lazily inside the publish paths and fail with an actionable message naming
the extra to install.

Disk contract: anchors serialize to a temporary file before upload —
~2 bytes/param, so ~15 GB for a 7B model. The staging directory is
``work_dir`` (or ``$TMPDIR`` when unset); on trainer nodes where /tmp is
tmpfs or a small root partition, point ``work_dir`` at real disk or a
publish can OOM the node / ENOSPC mid-upload.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Tuple, Union

from basilica import _multipart
from basilica._retry import call_with_retry
from basilica.exceptions import BasilicaError

_log = logging.getLogger(__name__)

#: Server grammar for revision names (rl.rs RevisionNameInvalid) — validated
#: client-side so a typo fails before tensors are diffed and bytes uploaded.
_REV_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789._-")

#: T5 anchor-cadence guidance: a fresh consumer replays the whole window
#: parent-first, so unbounded patch chains make late-join cost unbounded.
DEFAULT_ANCHOR_EVERY = 30

#: Multipart part size for artifact uploads (see ``_upload``); larger when a
#: file would need more than ``UPLOAD_MAX_PARTS`` parts.
UPLOAD_PART_SIZE = 64 * 2**20
#: Most parts one multipart upload may have (S3 and R2).
UPLOAD_MAX_PARTS = 10_000
#: Read timeout for CompleteMultipartUpload only: a large multipart
#: completion can take minutes, and botocore's 60 s default retried
#: completions that had landed.
UPLOAD_READ_TIMEOUT_S = 900
#: Read timeout for every other store request (each part, ListParts, HEAD,
#: abort): a request on a connection that died during a network outage fails
#: after this long instead of the completion's 900 s, so the upload resumes
#: soon after the network is back. The timeout is per socket operation, so a
#: slow but live link does not trip it.
UPLOAD_PART_TIMEOUT_ENV = "BASILICA_UPLOAD_PART_TIMEOUT_S"
DEFAULT_UPLOAD_PART_TIMEOUT_S = 60
#: Slack when comparing the store's LastModified with the local clock.
UPLOAD_CLOCK_SKEW_S = 300
#: Connect timeout for store calls: a laptop on a slow link can take a few
#: seconds to open a TLS connection, and botocore's default is 60 s anyway.
UPLOAD_CONNECT_TIMEOUT_S = 30
#: Attempts per store request (botocore's ``standard`` retry mode: dropped
#: connections, timeouts, 5xx and throttling, with backoff). Each part of a
#: multipart upload is its own request, so a dropped connection costs one
#: 64 MiB part, not the upload.
UPLOAD_MAX_ATTEMPTS_ENV = "BASILICA_UPLOAD_MAX_ATTEMPTS"
DEFAULT_UPLOAD_MAX_ATTEMPTS = 10
#: Upload rounds without progress before a transient failure may give up.
#: A round ends when a request has used up its attempts (a network outage
#: longer than the per-request backoff, or the store refusing a completion
#: with InvalidPart); the next round resumes the SAME multipart upload and
#: sends only the parts the store does not hold. A round that gets a new part
#: into the bucket resets the count.
UPLOAD_RESTARTS_ENV = "BASILICA_UPLOAD_RESTARTS"
DEFAULT_UPLOAD_RESTARTS = 3
#: Seconds without a new part in the bucket before a transient failure may
#: give up. The upload gives up only when BOTH this and the restarts are
#: spent, so it rides out a network outage of up to this long. 0 gives the
#: count-only rule.
UPLOAD_STALL_ENV = "BASILICA_UPLOAD_STALL_S"
DEFAULT_UPLOAD_STALL_S = 1800
#: Parts uploaded at once (worker threads); memory is this many parts.
UPLOAD_CONCURRENCY_ENV = "BASILICA_UPLOAD_CONCURRENCY"
DEFAULT_UPLOAD_CONCURRENCY = 10
#: Send Content-MD5 with every part and object (the store checks the bytes).
#: Set 0 to turn it off.
UPLOAD_CONTENT_MD5_ENV = "BASILICA_UPLOAD_CONTENT_MD5"
#: Error text of store failures that a fresh upload can get past.
_TRANSIENT_UPLOAD_MARKERS = (
    "InvalidPart",
    "RequestTimeout",
    "SlowDown",
    "InternalError",
    "ServiceUnavailable",
    "Connection was closed",
    "Could not connect",
    "Read timeout",
    "Connect timeout",
    "(500)",
    "(502)",
    "(503)",
    "(504)",
)

#: Torch intra-op threads while a patch encodes. Encoding runs thousands of
#: small per-tensor torch ops; with one pool thread per core, the fan-out of
#: each op costs more than the op itself. The previous value is restored when
#: the encode returns or raises. 0 leaves torch's setting alone.
ENCODE_THREADS_ENV = "BASILICA_PUBLISH_ENCODE_THREADS"
DEFAULT_ENCODE_THREADS = 1

#: Per-tensor encode workers (the NaN/Inf check, diff, index encoding and
#: digest release the GIL). 1 encodes serially on the calling thread. The
#: default grows with the host: 4 up to 39 cores, one per 8 cores above,
#: at most 16 (a 125B patch on a 120-core trainer host: 15). Each worker
#: holds a few temporaries of the tensor it encodes.
ENCODE_WORKERS_ENV = "BASILICA_PUBLISH_ENCODE_WORKERS"
DEFAULT_ENCODE_WORKERS = min(16, max(4, (os.cpu_count() or 4) // 8))

#: PULSE patch format the publisher emits: 1 (C2.4), 2 (#2156: rice-gap
#: indices and zigzag-delta values, about half the bytes of v1) or 3 (v2 with
#: indices coded per class of the old cell's exponent, about half again). The
#: default is 3: platform session images decode it from rl-session
#: v0.11.0-12. Set 1 for a fleet on an older session image, which cannot
#: decode v2 or v3; anchors are unaffected.
PATCH_FORMAT_ENV = "BASILICA_PUBLISH_PATCH_FORMAT"
DEFAULT_PATCH_FORMAT = 3


class RevisionRejected(BasilicaError):
    """The fleet refused this revision.

    The platform records why as a class token plus human text: an integrity
    failure (``RevisionStateMismatch``, ``RevisionArtifactMismatch``) or an
    apply failure with no integrity implication (``RevisionApplyFailed``, for
    example an unreachable serving endpoint). ``reason`` and ``detail`` carry
    them when known, and the message quotes them, so the report points at the
    subsystem that actually failed rather than always at the integrity gate.

    The public revision record does not carry the reason; the serving
    session's ``Revision`` condition does. ``wait_until_active(...,
    session=<uid>)`` reads it from there. Without a session, ``reason`` and
    ``detail`` are None and the message says where to look.

    The previous revision keeps serving everywhere; the artifact and manifest
    remain for post-mortem. A Rejected record is terminal, and no replica
    holds its state, so the handle that published it (or any revision
    chained on it) re-anchors on its next ``publish``: the next revision is a
    full anchor rather than a patch diffed against state the fleet refused.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: Optional[str] = None,
        detail: Optional[str] = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.detail = detail


#: The session surface's ``Revision`` condition message for a rejection:
#: ``revision "<rev>" was rejected (<Reason>[: <detail>]); the prior ...``.
_REJECTED_CONDITION = re.compile(
    r'^revision "(?P<rev>[^"]+)" was rejected \((?P<reason>[A-Za-z]+)'
    r"(?:: (?P<detail>.*))?\); the prior revision keeps serving$",
    re.DOTALL,
)


def _rejection_from_session(core: Any, session: str, revision: str):
    """(reason, detail) for ``revision`` from the session's ``Revision``
    condition, or None. Best effort: any read or parse failure is None."""
    try:
        conditions = json.loads(core.rl_get_session(session)).get("conditions") or []
    except Exception:  # noqa: BLE001 - advisory read, the rejection still raises
        return None
    for c in conditions:
        if c.get("type") != "Revision":
            continue
        m = _REJECTED_CONDITION.match(c.get("message") or "")
        if m and m.group("rev") == revision:
            return m.group("reason"), m.group("detail")
    return None


class RelayUnavailable(BasilicaError):
    """The policy's relay is not running, so no replica can load weights.

    Replicas fetch every revision through a small per-policy relay. When the
    platform cannot run it (no capacity is the usual cause), a revision stays
    ``Validated`` or ``Loading`` however long the trainer waits. Nothing is
    wrong with the published weights: retry later, or ask the Basilica team.
    ``reason`` is the session condition's token (``RelayUnschedulable`` or
    ``RelayNotReady``) and ``detail`` its text."""

    def __init__(self, message: str, *, reason: Optional[str] = None, detail: Optional[str] = None):
        super().__init__(message)
        self.reason = reason
        self.detail = detail


#: Seconds between reads of the session's ``Relay`` condition while a
#: revision waits, and how long that condition must hold before the wait
#: gives up (a relay normally runs within seconds).
RELAY_CHECK_EVERY_S = 15.0
RELAY_TIMEOUT_S = 300.0


def _relay_condition_from_session(core: Any, session: str):
    """(reason, message) of the session's ``Relay`` condition, or None.
    Best effort: any read or parse failure is None (the wait goes on)."""
    try:
        conditions = json.loads(core.rl_get_session(session)).get("conditions") or []
    except Exception:  # noqa: BLE001 - advisory read
        return None
    for c in conditions:
        if c.get("type") == "Relay":
            return c.get("reason"), c.get("message") or ""
    return None


class RevisionSuperseded(BasilicaError):
    """A newer revision went Active while this one was loading.

    Newest-wins is the platform contract; treat this as success-of-the-lineage
    (your newer publish is what serves) rather than a failure of this one.
    """


class PublishError(BasilicaError):
    """A publish failed before the manifest was registered.

    The handle's diff base is rolled back to the last PUBLISHED state (H1),
    so simply retrying ``publish`` with the same tensors is safe.
    """


#: Error text on a 400 refusal that does not prove the revision is unrecorded
#: (publish finding F1): an API without idempotent replay answers "already
#: exists" after a lost 201, and an older API answering 400 on an rv race says
#: "concurrent publish detected" (which may have lost to an earlier attempt of
#: the same revision). Keep the uploaded object in both cases.
_UNSETTLED_REFUSAL = re.compile(
    r"already exists|concurrent publish detected",
    re.IGNORECASE,
)

#: Error text of a 409 optimistic-concurrency conflict on revision registration
#: (publish finding F3: concurrent operator/replica status writes bumped the
#: RLPolicy resourceVersion). Nothing was recorded by the conflicting request
#: and the API replays identical manifests, so repeating the POST is safe.
_REGISTER_CONFLICT = re.compile(
    r"concurrent publish detected",
    re.IGNORECASE,
)

#: Bounded retries for 409 concurrent-publish conflicts inside ``_register``.
REGISTER_CONFLICT_RETRIES_ENV = "BASILICA_REGISTER_CONFLICT_RETRIES"
DEFAULT_REGISTER_CONFLICT_RETRIES = 4
REGISTER_CONFLICT_BACKOFF_S = 0.25


def _register_refused(exc: BaseException) -> bool:
    """Whether a failed ``_register`` proved the server refused the manifest
    without recording it (publish finding F1).

    Only a 400 (mapped by the core to ``ValueError``) proves refusal; a
    timeout (``ConnectionError``), 5xx or 409 (``RuntimeError``), or an
    unparseable 2xx body (``json.JSONDecodeError``, a ``ValueError`` subclass)
    leaves the commit unsettled, so the uploaded artifact stays in the bucket.
    """
    if not isinstance(exc, ValueError) or isinstance(exc, json.JSONDecodeError):
        return False
    return _UNSETTLED_REFUSAL.search(str(exc)) is None


def _is_register_conflict(exc: BaseException) -> bool:
    """Whether ``exc`` is a retryable 409 concurrent-publish conflict from
    ``rl_create_revision`` (publish finding F3)."""
    return isinstance(exc, RuntimeError) and _REGISTER_CONFLICT.search(str(exc)) is not None


class NonFiniteWeights(BasilicaError, ValueError):
    """The state handed to ``publish`` contains NaN or Inf values.

    Refused before anything is uploaded: the handle, its diff base and the
    bucket are untouched. A fleet digest-verifies exactly what
    was published, so non-finite weights would otherwise be accepted and
    served by every replica. The cause is upstream, usually a training step
    whose loss or gradients went non-finite; retrying with the same tensors
    fails the same way.
    """


#: IEEE layouts whose non-finite values are exactly the all-ones exponent:
#: (unsigned view of the same width, exponent mask). BF16 has no numpy dtype,
#: so it is matched by its torch dtype name.
_EXPONENT_MASKS = {
    "bfloat16": ("<u2", 0x7F80),
    "float16": ("<u2", 0x7C00),
    "float32": ("<u4", 0x7F800000),
    "float64": ("<u8", 0x7FF0000000000000),
}
#: Cells per slice of the bit test: bounds its temporaries (two arrays of
#: the slice) on multi-GB tensors.
_NON_FINITE_SLICE = 1 << 26


def _count_non_finite_bits(cells: Any, mask: int) -> int:
    """Count cells whose exponent bits are all ones (NaN or Inf), slice by slice.

    One pass of integer ufuncs, which release the GIL: about 25 times faster
    than torch's isfinite on a single BF16 thread, which the publisher's
    encode scope runs with (2026-11-24: 360 GB took about 20 of the 43 min
    of a Qwen3.8-Flash-Next patch publish)."""
    import numpy as np  # noqa: PLC0415

    m = cells.dtype.type(mask)
    bad = 0
    for start in range(0, cells.size, _NON_FINITE_SLICE):
        part = cells[start : start + _NON_FINITE_SLICE]
        bad += int(np.count_nonzero(np.bitwise_and(part, m) == m))
    return bad


def _count_non_finite(tensor: Any) -> Tuple[int, int]:
    """(non-finite count, element count) for a floating or complex tensor
    or array; (0, n) for anything that cannot hold NaN/Inf."""
    try:
        import torch  # noqa: PLC0415

        if isinstance(tensor, torch.Tensor):
            if not (tensor.is_floating_point() or tensor.is_complex()):
                return 0, tensor.numel()
            layout = _EXPONENT_MASKS.get(str(tensor.dtype).removeprefix("torch."))
            if layout is not None and tensor.device.type == "cpu":
                import numpy as np  # noqa: PLC0415

                flat = tensor.detach().contiguous().reshape(-1)
                int_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()]
                cells = flat.view(int_dtype).numpy().view(np.dtype(layout[0]))
                return _count_non_finite_bits(cells, layout[1]), tensor.numel()
            return int((~torch.isfinite(tensor)).sum()), tensor.numel()
    except ImportError:
        pass
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(tensor)
    if not np.issubdtype(arr.dtype, np.inexact):
        return 0, arr.size
    layout = _EXPONENT_MASKS.get(arr.dtype.name) if arr.dtype.byteorder in ("=", "<", "|") else None
    if layout is not None:
        cells = np.ascontiguousarray(arr).reshape(-1).view(np.dtype(layout[0]))
        return _count_non_finite_bits(cells, layout[1]), arr.size
    return int((~np.isfinite(arr)).sum()), arr.size


def _non_finite_check(revision: str) -> Callable[[str, Any], None]:
    """``_refuse_non_finite`` for one tensor: encode_step's per-tensor check."""

    def check(name: str, tensor: Any) -> None:
        bad, total = _count_non_finite(tensor)
        if bad:
            raise _non_finite_error(name, bad, total, revision)

    return check


def _refuse_non_finite(
    named: Iterable[Tuple[str, Any]], revision: str
) -> Iterator[Tuple[str, Any]]:
    """Pass tensors through, raising on the first one with NaN/Inf. It is
    consumed lazily inside the atomic encode, so tensors before the bad one
    may already be encoded; the refusal still uploads nothing and leaves
    the handle and its diff base unchanged."""
    for name, tensor in named:
        bad, total = _count_non_finite(tensor)
        if bad:
            raise _non_finite_error(name, bad, total, revision)
        yield name, tensor


def _non_finite_error(name: str, bad: int, total: int, revision: str) -> "NonFiniteWeights":
    return NonFiniteWeights(
        f"refusing to publish revision {revision!r}: tensor {name!r} has "
        f"{bad} NaN/Inf value(s) of {total}. Nothing was uploaded and the "
        "handle is unchanged; check the training step that produced it "
        "(a non-finite loss or gradient norm)."
    )


def _env_int(name: str, default: int, minimum: int) -> int:
    """Integer knob from the environment; unset or blank gives ``default``.
    An invalid value warns and falls back rather than failing a publish."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        warnings.warn(
            f"{name}={raw!r} is not an integer >= {minimum}; using {default}",
            RuntimeWarning,
            stacklevel=2,
        )
        return default
    return value


def _upload_transient(exc: BaseException) -> bool:
    """Whether a failed upload is worth restarting: a network failure that
    outlasted botocore's own retries, or a store-side hiccup."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        from botocore.exceptions import (  # noqa: PLC0415
            ConnectionError as BotoConnectionError,
            HTTPClientError,
            IncompleteReadError,
        )
    except ImportError:  # pragma: no cover - boto3 is a publisher dependency
        pass
    else:
        if isinstance(exc, (BotoConnectionError, HTTPClientError, IncompleteReadError)):
            return True
    text = str(exc)
    return any(marker in text for marker in _TRANSIENT_UPLOAD_MARKERS)


def _encode_threads() -> int:
    return _env_int(ENCODE_THREADS_ENV, DEFAULT_ENCODE_THREADS, 0)


def _encode_workers() -> int:
    return _env_int(ENCODE_WORKERS_ENV, DEFAULT_ENCODE_WORKERS, 1)


#: Default ``wait_until_active`` polling: every POLL_FAST_S for the first
#: POLL_FAST_FOR_S seconds, then every POLL_SLOW_S. A patch goes Active in
#: about 10 to 15 s, so a fast poll adds about half a second on average to
#: each wait; an anchor can take many minutes, and is read less often.
POLL_FAST_S = 1.0
POLL_FAST_FOR_S = 60.0
POLL_SLOW_S = 5.0


def _poll_wait(poll_interval: Optional[float], elapsed: float) -> float:
    """Seconds to sleep before the next status read."""
    if poll_interval is not None:
        return poll_interval
    return POLL_FAST_S if elapsed < POLL_FAST_FOR_S else POLL_SLOW_S


def _patch_format() -> int:
    value = _env_int(PATCH_FORMAT_ENV, DEFAULT_PATCH_FORMAT, 1)
    if value not in (1, 2, 3):
        warnings.warn(
            f"{PATCH_FORMAT_ENV}={value} is not 1, 2 or 3; using {DEFAULT_PATCH_FORMAT}",
            RuntimeWarning,
            stacklevel=2,
        )
        return DEFAULT_PATCH_FORMAT
    return value


# Overlapping scopes (two handles encoding at once) share one saved value:
# the first to enter saves torch's count, the last to leave restores it.
_threads_lock = threading.Lock()
_threads_depth = 0
_threads_saved = 0


@contextmanager
def _torch_threads(n: int) -> Iterator[None]:
    """Run the body with ``torch.set_num_threads(n)``, restoring the previous
    count afterwards, also on error. ``n == 0`` leaves the setting alone.

    torch's count is process-wide on most builds, so torch work on other
    threads of the trainer also runs with ``n`` threads until the scope ends.
    """
    global _threads_depth, _threads_saved
    if n == 0:
        yield
        return
    import torch  # noqa: PLC0415

    with _threads_lock:
        if _threads_depth == 0:
            _threads_saved = torch.get_num_threads()
        _threads_depth += 1
        torch.set_num_threads(n)
    try:
        yield
    finally:
        with _threads_lock:
            _threads_depth -= 1
            if _threads_depth == 0:
                torch.set_num_threads(_threads_saved)


def _validate_revision(revision: str) -> str:
    r = revision.strip()
    ok = (
        1 <= len(r) <= 128
        and set(r) <= _REV_CHARS
        and r[0] not in "._-"
        and r[-1] not in "._-"
    )
    if not ok:
        raise ValueError(
            f"invalid revision name {revision!r}: 1-128 chars of [a-z0-9._-] "
            "with letter-or-digit edges (the server enforces the same grammar)"
        )
    return r


def _pulse_modules():
    """Lazy-import the vendored codec; name the extras on failure."""
    try:
        from basilica._pulse import anchor, codec, digest  # noqa: PLC0415

        return anchor, codec, digest
    except ImportError as e:
        raise ImportError(
            "the publisher path needs torch, numpy, xxhash, zstandard and "
            "safetensors — install the publisher extra: "
            "pip install 'basilica-sdk[publisher]' "
            f"(missing: {e.name})"
        ) from e


def _boto3():
    try:
        import boto3  # noqa: PLC0415

        return boto3
    except ImportError as e:
        raise ImportError(
            "the publisher uploads with boto3 — install the publisher extra: "
            "pip install 'basilica-sdk[publisher]'"
        ) from e


#: Storage backends a policy can live on. ``r2`` is the default and keeps
#: the original behaviour; ``s3`` is AWS S3; ``s3-compatible`` covers
#: self-hosted or third-party stores such as MinIO.
STORAGE_BACKENDS = ("r2", "s3", "s3-compatible")
#: S3 addressing styles: ``virtual`` (``<bucket>.<host>``) or ``path``
#: (``<host>/<bucket>``).
ADDRESSING_STYLES = ("virtual", "path")


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]")


def check_storage(
    backend: str,
    endpoint: Optional[str],
    region: Optional[str],
    addressing: Optional[str],
) -> None:
    """The storage rules shared by ``create_policy`` and ``PolicyStorage``,
    so the policy and the upload client can never disagree.

    - ``backend`` is one of ``STORAGE_BACKENDS``; ``addressing``, when set,
      one of ``ADDRESSING_STYLES``.
    - ``s3`` needs ``region`` (the upload must sign for the region the
      policy was registered with); the others need ``endpoint``.
    - ``endpoint`` must be ``https://``: uploads carry signed requests and
      model weights. Plain ``http://`` is allowed only on loopback, for
      local testing (the platform itself accepts only ``https://``).
    """
    if backend not in STORAGE_BACKENDS:
        raise ValueError(
            f"backend must be one of {', '.join(STORAGE_BACKENDS)} (got {backend!r})"
        )
    if addressing is not None and addressing not in ADDRESSING_STYLES:
        raise ValueError(
            f"addressing must be 'virtual' or 'path' (got {addressing!r})"
        )
    if backend == "s3" and not region:
        raise ValueError("backend 's3' needs region, for example 'us-east-1'")
    if backend != "s3" and not endpoint:
        raise ValueError(f"endpoint is required for backend {backend!r}")
    if endpoint and not endpoint.startswith("https://"):
        host = endpoint.split("://", 1)[-1].split("/", 1)[0]
        host = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if not (endpoint.startswith("http://") and host in _LOOPBACK_HOSTS):
            raise ValueError(
                f"endpoint must be an https:// URL (got {endpoint!r}); "
                "http:// is accepted only for localhost"
            )


@dataclass
class PolicyStorage:
    """The CUSTOMER's storage coordinates for direct artifact upload.

    These never travel to the platform from here — the manifest POST carries
    only the artifact URI + digests. Credentials are optional: when omitted,
    boto3's standard resolution chain (env, shared config, instance role)
    applies, which is the recommended shape on a trainer node.

    ``backend`` mirrors the policy's: ``r2`` (default), ``s3`` (AWS;
    ``region`` required, the endpoint may be omitted and boto3 derives it) or
    ``s3-compatible`` (endpoint required; region defaults to
    ``us-east-1``). ``addressing`` overrides the backend's addressing
    style: ``s3`` defaults to virtual-hosted, ``s3-compatible`` to path
    style, and ``r2`` keeps boto3's own default.
    """

    bucket: str
    endpoint: Optional[str] = None
    region: Optional[str] = None
    access_key_id: Optional[str] = None
    secret_access_key: Optional[str] = None
    backend: str = "r2"
    addressing: Optional[str] = None
    payload_signing: bool = False

    def __post_init__(self) -> None:
        check_storage(self.backend, self.endpoint, self.region, self.addressing)

    @classmethod
    def from_managed_policy(cls, policy_response: Any) -> "PolicyStorage":
        """Build upload coordinates from a managed-relay ``create_policy`` response.

        Accepts either the full dict returned by
        ``client.rl.create_policy(..., storage_mode="managed")`` (which carries a
        ``"storage"`` block) or the inner ``storage`` dict directly.
        """
        if not isinstance(policy_response, dict):
            raise ValueError(
                "policy_response must be a dict returned by create_policy(..., storage_mode='managed')"
            )
        storage = policy_response.get("storage") if "storage" in policy_response else policy_response
        if not isinstance(storage, dict):
            raise ValueError(
                "policy_response does not contain a managed 'storage' block "
                "(only returned once when storage_mode='managed')"
            )
        missing = [
            key
            for key in ("endpoint", "bucket", "accessKeyId", "secretAccessKey")
            if not isinstance(storage.get(key), str) or not storage[key].strip()
        ]
        if missing:
            raise ValueError(
                f"managed storage block is missing required field(s): {', '.join(missing)}"
            )
        return cls(
            bucket=storage["bucket"],
            endpoint=storage["endpoint"],
            region="auto",
            access_key_id=storage["accessKeyId"],
            secret_access_key=storage["secretAccessKey"],
            backend="s3-compatible",
            addressing="path",
            payload_signing=True,
        )

    def effective_region(self) -> Optional[str]:
        """Region for the upload client. ``None`` leaves boto3's own
        resolution (env, shared config) in charge."""
        if self.region:
            return self.region
        return "us-east-1" if self.backend == "s3-compatible" else None

    def effective_addressing(self) -> Optional[str]:
        """Addressing style for the upload client. ``None`` (R2 without
        an override) keeps boto3's default, exactly as before."""
        if self.addressing:
            return self.addressing
        return {"s3": "virtual", "s3-compatible": "path"}.get(self.backend)

    def __repr__(self) -> str:  # never echo key material
        return (
            f"PolicyStorage(bucket={self.bucket!r}, endpoint={self.endpoint!r}, "
            f"region={self.region!r}, backend={self.backend!r}, "
            f"addressing={self.addressing!r}, credentials="
            f"{'<explicit>' if self.access_key_id else '<default chain>'})"
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class RlPolicyHandle:
    """One trainer's publishing session against a policy lineage.

    The handle owns the DIFF BASE: the last successfully PUBLISHED state.
    A failed upload or manifest POST rolls the base back (H1) so the next
    patch never diffs against state the registry has not accepted — the
    exact invariant that keeps a relay hiccup from masquerading as an I3
    digest violation on the fleet.

    Anchor cadence: ``publish`` transparently promotes to an anchor when
    there is no base yet (fresh handle) or ``anchor_every`` patches have
    accumulated — late-join replay cost stays bounded without the trainer
    thinking about it. ``publish_anchor`` remains available for explicit
    checkpoint-style anchoring.

    Fleet rejection: the registry accepting a revision does not mean the
    fleet applied it. When a revision of the current chain (the last anchor
    and the patches after it) is Rejected, no replica holds that state, so
    every patch diffed against it would be rejected too. ``publish`` then
    promotes to an anchor. The handle learns of the rejection from
    ``wait_until_active``, or, before encoding a patch, from one status read
    of the parent when the parent was not yet seen Active.

    Base match (``base_match=True`` or BASILICA_RL_BASE_MATCH=1, #2931): when
    a fresh handle's first anchor is exactly the policy's pinned base, as
    found in this machine's Hugging Face cache, the handle publishes a small
    base descriptor instead of the full file and the session builds the
    weights from its own copy of the base. If the fleet rejects it, the next
    publish is a full anchor.
    """

    def __init__(
        self,
        core: Any,
        name: str,
        *,
        storage: PolicyStorage,
        anchor_every: int = DEFAULT_ANCHOR_EVERY,
        work_dir: Optional[Union[str, Path]] = None,
        base_match: Optional[bool] = None,
        base_exclude_prefixes: Sequence[str] = (),
    ):
        if anchor_every < 1:
            raise ValueError("anchor_every must be >= 1")
        self._core = core
        self.name = name
        self._storage = storage
        self._anchor_every = anchor_every
        # Artifact staging directory (see the module's disk contract):
        # anchors are ~15 GB for 7B — the platform default tmpdir is often
        # tmpfs on trainer nodes, so this must be overridable.
        self._work_dir = str(work_dir) if work_dir is not None else None
        # Created eagerly: tempfile.mkdtemp(dir=...) does NOT create
        # parents, and "your staging dir is missing" should fail here, at
        # configuration time, not minutes later mid-publish.
        if self._work_dir is not None:
            os.makedirs(self._work_dir, exist_ok=True)
        meta = json.loads(call_with_retry(lambda: core.rl_get_policy(name), f"get policy {name!r}"))
        self._effective_prefix: str = meta["effectivePrefix"]
        self._repo: str = meta["repo"]
        self._commit: str = meta["commit"]
        # Step-0 base match (#2931): off unless asked for (``base_match`` or
        # BASILICA_RL_BASE_MATCH=1), since a session image without descriptor
        # support refuses the descriptor and the run then re-anchors.
        if base_match is None:
            base_match = os.environ.get("BASILICA_RL_BASE_MATCH", "").strip().lower() in ("1", "true", "yes")
        self._base_match = bool(base_match)
        self._base_exclude_prefixes: Tuple[str, ...] = tuple(sorted({p for p in base_exclude_prefixes if p}))
        # One publish at a time: the diff base + step counter + staged
        # commit/rollback pair are a single unit of state; interleaved
        # publishes could roll back each other's staged encode.
        self._lock = threading.Lock()
        self._s3 = None  # lazy, cached across uploads (connection pool)
        # Keys whose sweep of leftover multipart uploads failed (the network
        # was down); swept again before the next upload.
        self._cleanup_debt: set = set()
        # Publishing state — all of it advances ONLY on registry-accepted
        # publishes (H1).
        self._snapshot = None  # last-published Snapshot (the diff base)
        self._parent: Optional[str] = None
        self._anchor_digest: Optional[str] = None
        self._step = 0
        self._patches_since_anchor = 0
        # The current chain (last anchor + the patches after it), the members
        # seen Active, and whether one was Rejected. `wait_until_active` runs
        # outside `self._lock` (a publish can hold it for minutes), so these
        # three move together under `_chain_lock`, held only for the update
        # itself (never across a status read or an upload): a rejection seen
        # for the old chain can then never land after a new anchor reset it.
        self._chain_lock = threading.Lock()
        self._chain: set = set()
        self._seen_active: set = set()
        self._needs_anchor = False

    # -- internals ---------------------------------------------------------

    def _artifact_key(self, revision: str, filename: str) -> str:
        return f"{self._effective_prefix}{revision}/{filename}"

    def _new_s3_client(self, read_timeout: float):
        """An upload client with this handle's storage settings."""
        from botocore.config import Config  # noqa: PLC0415

        # Only set an addressing style when the backend (or the caller)
        # names one: R2 without an override builds the same client as
        # before this option existed. Managed Relay (and opt-in callers)
        # enable SigV4 payload signing so HTTPS PutObject/UploadPart calls
        # with Content-MD5 send a real SHA-256 x-amz-content-sha256 header
        # instead of UNSIGNED-PAYLOAD (required by s3-forward SPEC S4.2).
        addressing = self._storage.effective_addressing()
        s3_cfg: dict[str, Any] = {}
        if addressing:
            s3_cfg["addressing_style"] = addressing
        if self._storage.payload_signing:
            s3_cfg["payload_signing_enabled"] = True
        extra = {"s3": s3_cfg} if s3_cfg else {}
        return _boto3().client(
            "s3",
            endpoint_url=self._storage.endpoint or None,
            region_name=self._storage.effective_region(),
            aws_access_key_id=self._storage.access_key_id,
            aws_secret_access_key=self._storage.secret_access_key,
            # boto3 >= 1.36 attaches integrity checksums by default
            # (request_checksum_calculation="when_supported"), which R2
            # and other S3-compatible stores reject on multipart
            # completion with InvalidPart, and the anchor upload is always
            # multipart at model scale. Only add checksums when the
            # operation requires them: correct against AWS S3, compatible
            # with R2. These Config keys exist in the botocore versions
            # (>= 1.36) that have the default, so no version guard is
            # needed for the publisher extra's pinned boto3.
            config=Config(
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                read_timeout=read_timeout,
                connect_timeout=UPLOAD_CONNECT_TIMEOUT_S,
                # Retry dropped connections, timeouts and 5xx per
                # request (per multipart part), with backoff; the
                # legacy default gave up after a few quick tries.
                retries={
                    "mode": "standard",
                    "total_max_attempts": _env_int(
                        UPLOAD_MAX_ATTEMPTS_ENV, DEFAULT_UPLOAD_MAX_ATTEMPTS, 1
                    ),
                },
                **extra,
            ),
        )

    def _s3_client(self):
        """The upload client for every request except the multipart
        completion, built once and reused: publishes are frequent (every
        training step in the tightest loop) and rebuilding the client
        re-resolves credentials and discards the connection pool. Its read
        timeout is short (``BASILICA_UPLOAD_PART_TIMEOUT_S``), so a request on
        a connection that died fails fast."""
        if self._s3 is None:
            self._s3 = self._new_s3_client(
                _env_int(UPLOAD_PART_TIMEOUT_ENV, DEFAULT_UPLOAD_PART_TIMEOUT_S, 5)
            )
        return self._s3

    def _s3_complete_client(self):
        """The client for CompleteMultipartUpload: the long read timeout
        (``UPLOAD_READ_TIMEOUT_S``), built for each completion so it never
        goes out on a pooled connection that died while idle."""
        return self._new_s3_client(UPLOAD_READ_TIMEOUT_S)

    def _pay_cleanup_debt(self) -> None:
        """Sweep the keys whose earlier sweep failed (best effort)."""
        for key in sorted(self._cleanup_debt):
            try:
                _multipart.sweep(self._s3_client(), self._storage.bucket, key)
            except Exception as e:  # noqa: BLE001 - retried before the next upload
                _log.warning("cleanup of multipart uploads of %s failed again (%s)", key, e)
            else:
                self._cleanup_debt.discard(key)

    def _upload(self, key: str, path: Path) -> str:
        """PUT the file to the customer bucket; returns the s3:// URI.

        Files of at least ``UPLOAD_PART_SIZE`` go up as one multipart upload
        (``basilica._multipart``), anchors for 7B-class models are ~15 GB and
        must not go through a single PUT. Parts are ``UPLOAD_PART_SIZE`` (or
        larger past ``UPLOAD_MAX_PARTS`` parts): boto3's 8 MiB default splits
        a 61 GB anchor into ~7,300 parts, and completing that many takes R2
        over a minute. ``BASILICA_UPLOAD_CONCURRENCY`` parts go at once.

        Every request is retried by botocore on a dropped connection, a
        timeout or a 5xx (``BASILICA_UPLOAD_MAX_ATTEMPTS``, default 10). A
        failure that outlasts those ends the round; the next round, after a
        backoff of at most a minute, resumes the same multipart upload and
        sends only the parts the store does not hold. A transient failure
        gives up only after ``BASILICA_UPLOAD_RESTARTS`` rounds without
        progress AND ``BASILICA_UPLOAD_STALL_S`` seconds without a new part;
        anything else raises at once.

        If the completion is retried after it already succeeded (a read
        timeout on a slow completion), the store answers NoSuchUpload for an
        object that is in fact there. That case counts as uploaded once a
        HEAD shows the object with this file's size, written after the
        upload started.

        Nothing is visible before the completion. After a multipart upload,
        success or not, the multipart uploads left under this exact key (a
        create whose answer was lost, an abort that failed) are aborted; if
        that cleanup fails it is retried before this handle's next upload.
        """
        self._pay_cleanup_debt()
        size = path.stat().st_size
        started = time.time()
        part_size = _multipart.part_size_for(size, UPLOAD_PART_SIZE, UPLOAD_MAX_PARTS)
        md5_raw = os.environ.get(UPLOAD_CONTENT_MD5_ENV, "").strip().lower()
        settings = _multipart.UploadSettings(
            part_size=part_size,
            concurrency=_env_int(UPLOAD_CONCURRENCY_ENV, DEFAULT_UPLOAD_CONCURRENCY, 1),
            restarts=_env_int(UPLOAD_RESTARTS_ENV, DEFAULT_UPLOAD_RESTARTS, 0),
            stall_s=float(_env_int(UPLOAD_STALL_ENV, DEFAULT_UPLOAD_STALL_S, 0)),
            content_md5=md5_raw not in ("0", "false", "no", "off"),
        )
        upload = _multipart.MultipartUpload(
            client=self._s3_client(),
            complete_client=self._s3_complete_client,
            bucket=self._storage.bucket,
            key=key,
            path=path,
            size=size,
            settings=settings,
            landed=lambda: self._landed(key, size, started),
            is_transient=_upload_transient,
        )
        multipart = size >= part_size
        try:
            upload.run()
        except Exception:
            if multipart:
                self._sweep(key, upload)
            raise
        except BaseException:
            # Interrupted (Ctrl-C): no network calls now, sweep before the next upload.
            if multipart:
                self._cleanup_debt.add(key)
            raise
        if multipart:
            self._sweep(key, upload)
        return f"s3://{self._storage.bucket}/{key}"

    def _sweep(self, key: str, upload: "_multipart.MultipartUpload") -> None:
        """Abort the multipart uploads left under ``key`` (a create whose
        answer was lost, an abort that failed); on failure keep the key as
        cleanup debt for the next upload. Never raises."""
        skip = [upload.upload_id] if upload.completed and upload.upload_id else []
        try:
            _multipart.sweep(self._s3_client(), self._storage.bucket, key, skip=skip)
        except Exception as e:  # noqa: BLE001 - retried before the next upload
            _log.warning(
                "cleanup of multipart uploads of %s failed (%s); retrying it before the next upload",
                key, e,
            )
            self._cleanup_debt.add(key)

    def _landed(self, key: str, size: int, started: float) -> bool:
        """The object at ``key`` has ``size`` bytes and was written no
        earlier than ``started`` (minus clock-skew slack)."""
        try:
            head = self._s3_client().head_object(Bucket=self._storage.bucket, Key=key)
        except Exception:  # noqa: BLE001 — not there (or unreadable): not landed
            return False
        modified = head.get("LastModified")
        return head.get("ContentLength") == size and (
            modified is None or modified.timestamp() >= started - UPLOAD_CLOCK_SKEW_S
        )

    def _delete_orphan(self, key: str) -> None:
        """Best-effort cleanup of an uploaded artifact whose manifest POST
        was definitely refused — nothing references it, and 15 GB orphans add
        up. Failure here is swallowed: the publish error the caller sees must
        be the REGISTER failure, not the cleanup's."""
        try:
            self._s3_client().delete_object(Bucket=self._storage.bucket, Key=key)
        except Exception:  # noqa: BLE001 — deliberately best-effort
            pass

    def _publish_failed(self, key: str, uploaded: bool, exc: BaseException) -> None:
        """Delete an uploaded artifact only when the registry definitely
        refused the manifest (finding F1: a lost 201, timeout, 5xx or 409 may
        have committed the revision, so deleting would leave a dangling record)."""
        if not uploaded:
            return
        if _register_refused(exc):
            self._delete_orphan(key)

    def _register(
        self,
        revision: str,
        parent: Optional[str],
        uri: str,
        sha256: str,
        state_digest: str,
    ) -> dict:
        body = {
            "revision": revision,
            "artifact": {"uri": uri, "sha256": sha256},
            "expectedStateDigest": state_digest,
        }
        if parent is not None:
            body["parentRevision"] = parent
        payload = json.dumps(body)
        max_retries = _env_int(
            REGISTER_CONFLICT_RETRIES_ENV, DEFAULT_REGISTER_CONFLICT_RETRIES, 0
        )
        attempt = 0
        while True:
            try:
                return json.loads(self._core.rl_create_revision(self.name, payload))
            except Exception as e:  # noqa: BLE001 - filtered by _is_register_conflict
                if not _is_register_conflict(e) or attempt >= max_retries:
                    raise
                attempt += 1
                delay = min(4.0, REGISTER_CONFLICT_BACKOFF_S * (2 ** (attempt - 1)))
                _log.warning(
                    "register revision %r hit 409 conflict (retry %d/%d in %.2fs): %s",
                    revision,
                    attempt,
                    max_retries,
                    delay,
                    e,
                )
                time.sleep(delay)

    # The `_locked` suffix is a contract, not a hope: both methods run only
    # under `self._lock` (acquired by the public surface below).

    def _publish_anchor_locked(self, named: Iterable[Tuple[str, Any]], revision: str) -> dict:
        anchor_mod, codec_mod, _digest_mod = _pulse_modules()
        snapshot = codec_mod.Snapshot.from_named_tensors(named)
        # Handle state (step included) advances ONLY at the success point at
        # the bottom — an encode/save/upload failure leaves the handle
        # exactly as it was, so a retry is always safe and step numbers
        # never drift (the patch path is deliberately symmetric).
        step = self._step + 1
        if self._base_match and self._snapshot is None:
            # A fresh handle's chain root: when the state is exactly the pinned
            # base, publish the descriptor instead of the full file. A rejected
            # descriptor leaves the snapshot set, so the re-anchor is a full one.
            from basilica import _base_match  # noqa: PLC0415

            shards = _base_match.local_base_shards(self._repo, self._commit)
            matched = (
                _base_match.match_base(
                    snapshot,
                    shards,
                    exclude_prefixes=self._base_exclude_prefixes,
                )
                if shards
                else None
            )
            if matched is not None:
                return self._publish_base_locked(
                    snapshot,
                    revision,
                    step,
                    matched.state_digest,
                    exclude_prefixes=matched.exclude_prefixes,
                    skip_non_bf16=matched.skip_non_bf16,
                )
        key = self._artifact_key(revision, "anchor.safetensors")
        uploaded = False
        with tempfile.TemporaryDirectory(
            prefix="basilica-anchor-", dir=self._work_dir
        ) as td:
            path = Path(td) / "anchor.safetensors"
            state_digest = anchor_mod.save_anchor(snapshot, path, step=step)
            sha256 = _sha256_file(path)
            try:
                uri = self._upload(key, path)
                uploaded = True
                resp = self._register(revision, None, uri, sha256, state_digest)
            except Exception as e:
                self._publish_failed(key, uploaded, e)
                raise PublishError(f"anchor publish of {revision!r} failed: {e}") from e
        # Registry accepted: the anchor is the new diff base and chain root.
        self._root_accepted(revision, step, snapshot, state_digest)
        return resp

    def _publish_base_locked(
        self,
        snapshot: Any,
        revision: str,
        step: int,
        state_digest: str,
        *,
        exclude_prefixes: Sequence[str] = (),
        skip_non_bf16: bool = False,
    ) -> dict:
        """The step-0 chain root as a base descriptor (#2931): the same
        registration as an anchor, with a descriptor of under 1 KB as its
        artifact."""
        from basilica import _base_match  # noqa: PLC0415

        key = self._artifact_key(revision, _base_match.DESCRIPTOR_NAME)
        uploaded = False
        with tempfile.TemporaryDirectory(prefix="basilica-base-", dir=self._work_dir) as td:
            path = Path(td) / _base_match.DESCRIPTOR_NAME
            path.write_bytes(
                _base_match.descriptor_bytes(
                    self._repo,
                    self._commit,
                    state_digest,
                    exclude_prefixes=exclude_prefixes,
                    skip_non_bf16=skip_non_bf16,
                )
            )
            sha256 = _sha256_file(path)
            try:
                uri = self._upload(key, path)
                uploaded = True
                resp = self._register(revision, None, uri, sha256, state_digest)
            except Exception as e:
                self._publish_failed(key, uploaded, e)
                raise PublishError(f"base descriptor publish of {revision!r} failed: {e}") from e
        self._root_accepted(revision, step, snapshot, state_digest)
        return resp

    def _root_accepted(self, revision: str, step: int, snapshot: Any, state_digest: str) -> None:
        """A registry-accepted chain root (anchor or base descriptor) is the
        new diff base."""
        self._step = step
        self._snapshot = snapshot
        self._parent = revision
        self._anchor_digest = state_digest
        self._patches_since_anchor = 0
        with self._chain_lock:
            self._chain = {revision}
            self._seen_active = set()
            self._needs_anchor = False

    def _publish_patch_locked(self, named: Iterable[Tuple[str, Any]], revision: str) -> dict:
        _anchor_mod, codec_mod, _digest_mod = _pulse_modules()
        model = codec_mod.ModelMeta(
            id=f"{self._repo}@{self._commit}",
            digest=self._anchor_digest,
            param_count=self._snapshot.param_count(),
        )
        base_step = self._step
        step = base_step + 1
        # encode_step is atomic (a failure leaves the snapshot untouched)
        # and stages the advance; commit/rollback below is the H1 contract
        # the vendored codec provides. `self._step` moves only on success —
        # symmetric with the anchor path.
        with _torch_threads(_encode_threads()):
            patch_bytes, state_digest = self._snapshot.encode_step(
                named,
                step=step,
                base_step=base_step,
                model=model,
                base_state_digest=self._snapshot.digest(),
                workers=_encode_workers(),
                format_version=_patch_format(),
                check=_non_finite_check(revision),
            )
        key = self._artifact_key(revision, "patch.pulsept")
        uploaded = False
        try:
            with tempfile.TemporaryDirectory(
                prefix="basilica-patch-", dir=self._work_dir
            ) as td:
                path = Path(td) / "patch.pulsept"
                path.write_bytes(patch_bytes)
                sha256 = _sha256_file(path)
                uri = self._upload(key, path)
                uploaded = True
                resp = self._register(revision, self._parent, uri, sha256, state_digest)
        except Exception as e:
            self._snapshot.rollback_last_encode()
            self._publish_failed(key, uploaded, e)
            raise PublishError(f"patch publish of {revision!r} failed: {e}") from e
        self._snapshot.commit_step()
        self._step = step
        self._parent = revision
        self._patches_since_anchor += 1
        with self._chain_lock:
            self._chain.add(revision)
        return resp

    def _parent_rejected(self) -> bool:
        """Whether the diff base's revision was Rejected by the fleet.

        One status read, skipped when the parent was already seen Active.
        Best effort: a failed read (network, or the parent aged out of the
        window) returns False and the patch goes ahead, as it did before
        this check existed. A Rejected parent also sets `_needs_anchor`, so
        the re-anchor stays pending until an anchor succeeds even if that
        anchor fails and a later status read does too.
        """
        parent = self._parent
        with self._chain_lock:
            if parent is None or parent in self._seen_active:
                return False
        try:
            rec = json.loads(self._core.rl_get_revision(self.name, parent))
        except Exception:  # noqa: BLE001 - advisory read, never blocks a publish
            return False
        state = rec.get("state")
        with self._chain_lock:
            if parent in self._chain:
                if state == "Active":
                    self._seen_active.add(parent)
                elif state == "Rejected":
                    self._needs_anchor = True
        return state == "Rejected"

    # -- public surface ----------------------------------------------------

    def publish_anchor(self, named_tensors: Iterable[Tuple[str, Any]], *, revision: str) -> dict:
        """Publish the FULL bf16 state as an anchor (chain root).

        Returns the registry's revision record (state ``Validated``).
        Raises :class:`NonFiniteWeights` (nothing uploaded) if any tensor
        holds NaN or Inf. The anchor becomes the handle's diff base; the
        next ``publish`` diffs against exactly these tensors. Thread-safe:
        publishes on one handle serialize (the diff base is a single unit of
        state).
        """
        rev = _validate_revision(revision)
        with self._lock:
            named = _refuse_non_finite(named_tensors, rev)
            return self._publish_anchor_locked(named, rev)

    def publish(self, named_tensors: Iterable[Tuple[str, Any]], *, revision: str) -> dict:
        """Publish the state as a sparse patch over the last published revision.

        Transparently promotes to an anchor when the handle has no diff base
        yet, when ``anchor_every`` patches have accumulated since the last
        anchor (default 30, the late-join replay bound), or when a revision
        of the current chain was Rejected by the fleet. Raises
        :class:`NonFiniteWeights` (nothing uploaded, handle unchanged) if any
        tensor holds NaN or Inf. Thread-safe: publishes on one handle
        serialize.
        """
        rev = _validate_revision(revision)
        with self._lock:
            if (
                self._snapshot is None
                or self._patches_since_anchor >= self._anchor_every
                or self._needs_anchor
                or self._parent_rejected()
            ):
                return self._publish_anchor_locked(_refuse_non_finite(named_tensors, rev), rev)
            # A patch checks each tensor on the encode worker that diffs it
            # (encode_step's check), not on this thread ahead of the encode.
            return self._publish_patch_locked(named_tensors, rev)

    def wait_until_active(
        self,
        revision: str,
        *,
        timeout: float = 1800.0,
        poll_interval: Optional[float] = None,
        session: Optional[str] = None,
        relay_timeout: float = RELAY_TIMEOUT_S,
    ) -> dict:
        """Block until the fleet confirms the revision (state ``Active``).

        ``poll_interval`` is the time between status reads in seconds. By
        default the revision is read every second for the first minute,
        which is when a patch goes Active, and every 5 seconds after that,
        which keeps a long anchor wait from reading once a second for its
        whole length.

        Raises :class:`RevisionRejected` when the fleet refuses the revision
        (for the reason the platform reported) and
        :class:`RevisionSuperseded` when a newer revision won the race
        (newest-wins is the platform contract). Times out with
        :class:`BasilicaError` — the revision may still activate later.
        After a rejection of the handle's current chain, the next
        ``publish`` is an anchor.

        ``session`` (a session uid serving this policy) lets a rejection
        carry its reason: the public revision record omits it, so it is read
        from that session's ``Revision`` condition, best effort.

        With ``session``, the wait also watches that session's ``Relay``
        condition (the per-policy relay replicas fetch weights through).
        When the platform has reported the relay as not running for
        ``relay_timeout`` seconds in a row (default 300), it raises
        :class:`RelayUnavailable` with the platform's reason instead of
        waiting out ``timeout``: no revision can load meanwhile, and the
        published weights are not at fault. ``relay_timeout=0`` turns the
        watch off. Without ``session`` the wait cannot see the relay.

        Returns the revision record. It may carry a ``probes`` block (see
        :meth:`revision_probes`), but replicas report probes after they
        activate, so the record returned here often has none yet; poll
        :meth:`revision_probes` for them.
        """
        rev = _validate_revision(revision)
        start = time.monotonic()
        deadline = start + timeout
        relay_since: Optional[float] = None
        relay_last: Optional[tuple] = None
        relay_read_at = float("-inf")
        while True:
            # A read that fails transiently is retried (bounded); one that
            # keeps failing raises, and the revision may still activate.
            rec = self._read_revision(rev)
            state = rec.get("state")
            if state == "Active":
                with self._chain_lock:
                    if rev in self._chain:
                        self._seen_active.add(rev)
                return rec
            if state == "Rejected":
                with self._chain_lock:
                    if rev in self._chain:
                        # No replica holds this state: the next publish must
                        # not diff against it (or anything chained on it).
                        self._needs_anchor = True
                # Surface the platform's own classification verbatim. The
                # operator records a reason class token (RevisionApplyFailed,
                # RevisionStateMismatch, RevisionArtifactMismatch, ...) plus a
                # human detail. A non-integrity reject (e.g. a shim 502) is
                # RevisionApplyFailed, NOT a digest mismatch, so never assume
                # one: fall back to a neutral message when neither is present.
                reason = rec.get("rejectedReason")
                detail = rec.get("rejectedDetail")
                if reason is None and detail is None and session is not None:
                    found = _rejection_from_session(self._core, session, rev)
                    if found is not None:
                        reason, detail = found
                why = ": ".join(p for p in (reason, detail) if p)
                if why:
                    msg = f"revision {rev!r} was rejected by the fleet: {why}"
                else:
                    msg = (
                        f"revision {rev!r} was rejected by the fleet; the "
                        "reason is on the serving session's Revision condition "
                        "(client.rl.get_session(uid)['conditions'], or pass "
                        "session=uid here)"
                    )
                raise RevisionRejected(msg, reason=reason, detail=detail)
            if state == "Superseded":
                raise RevisionSuperseded(
                    f"revision {rev!r} was superseded by a newer publish"
                )
            if state not in ("Validated", "Loading"):
                # An unrecognized state is contract drift between this SDK
                # and the server — fail LOUD now, not after a 30-minute
                # spin ending in a generic timeout.
                raise BasilicaError(
                    f"revision {rev!r} reports unrecognized state {state!r} — "
                    "the server speaks a newer revision protocol than this "
                    "SDK; upgrade basilica-sdk"
                )
            now = time.monotonic()
            if session is not None and relay_timeout > 0 and now - relay_read_at >= RELAY_CHECK_EVERY_S:
                relay_read_at = now
                relay_last = _relay_condition_from_session(self._core, session)
                if relay_last is None:
                    relay_since = None
                elif relay_since is None:
                    relay_since = now
            if relay_since is not None and relay_last is not None and now - relay_since >= relay_timeout:
                reason, detail = relay_last
                raise RelayUnavailable(
                    f"revision {rev!r} cannot load: the platform has reported the policy's relay "
                    f"as not running for {now - relay_since:.0f}s ({reason}: {detail}). Your weights "
                    "are published and are not at fault; retry later or contact the Basilica team",
                    reason=reason,
                    detail=detail,
                )
            if time.monotonic() >= deadline:
                raise BasilicaError(
                    f"revision {rev!r} did not activate within {timeout:.0f}s "
                    f"(last state: {state!r})"
                )
            time.sleep(_poll_wait(poll_interval, time.monotonic() - start))

    def revision_probes(self, revision: str) -> Optional[dict]:
        """The numerics probes the serving replicas reported for
        ``revision``, or ``None`` before the first one arrives (or from a
        server without probes).

        After each activation every session replica scores 8 fixed prompts
        by prefill and by decode and compares the logprobs. ``k3`` is the
        token-mean of ``e^d - d - 1`` over the logprob differences ``d``: a
        non-negative KL estimate that is near zero when the two agree. The
        dict carries ``status`` (the worst replica's band: ``collapse`` at
        1.3e-2 or more; ``warn`` at max(1e-3, 3x the session baseline),
        where the baseline is the k3 the first anchor measured, the
        engine's own noise floor, or at 4e-3 before there is one; ``ok``
        below that; ``error`` only when every replica's probe failed; the
        session's ``serving.probes`` ``warnK3`` and ``warnFactor`` override
        the 1e-3 and the 3x), ``k3Max``, ``worstReplica`` and
        ``replicas`` (each with ``replica``, ``status``, ``tokens``,
        ``k3``, ``k1``, ``maxAbs``, ``clipFrac``, ``observedAt``; numbers
        may be absent).

        Probes are report-only: they never reject or roll back a revision.
        They arrive shortly after ``Active``, so poll this after
        :meth:`wait_until_active` returns.
        """
        rev = _validate_revision(revision)
        return self._read_revision(rev).get("probes")

    def _read_revision(self, rev: str) -> dict:
        return json.loads(
            call_with_retry(
                lambda: self._core.rl_get_revision(self.name, rev),
                f"get revision {self.name!r}/{rev!r}",
            )
        )
