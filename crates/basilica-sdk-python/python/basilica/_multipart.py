"""Resumable multipart upload of one local file to an S3-compatible store.

Used by ``basilica.publisher`` for artifact uploads. The upload runs in
rounds. A round uploads every part not yet confirmed, with a pool of worker
threads; when a part fails with a transient error (its botocore attempts ran
out, for example during a network outage), no new part starts and the round
waits for the parts still in flight before it ends. The next round asks the
store which parts it holds (ListParts on the SAME upload id) and uploads only
the missing ones, so a network outage costs the outage plus the parts that
were in flight, never the parts already in the bucket.

A part counts as confirmed when the store answered our UploadPart, or when
ListParts shows it with the planned size and an ETag equal to the MD5 of the
local bytes (an answer lost in flight). A confirmed part is never sent again.

Give-up rule: a transient failure gives up only when the rounds without a
newly confirmed part exceed ``restarts`` AND no part was confirmed for
``stall_s`` seconds. Anything not transient gives up at once. On give-up the
multipart upload is aborted (best effort) and the original error is raised.

Requirements BX2-R1..R11 (the upload-resume issue); the tests are in
tests/test_rl_upload_resume.py.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from basilica._retry import backoff_s

_log = logging.getLogger("basilica.publisher")

#: S3 and R2 accept at most this many parts in one multipart upload.
MAX_PARTS = 10_000
#: Longest wait between two rounds, in seconds: bounds how long a recovered
#: network waits before the upload resumes.
RESTART_WAIT_CAP_S = 60.0

_MIB = 2**20
_MD5_HEX = re.compile(r"^[0-9a-f]{32}$")


def part_size_for(size: int, base: int, max_parts: int = MAX_PARTS) -> int:
    """The part size for a file of ``size`` bytes: ``base``, or larger when
    ``base`` would need more than ``max_parts`` parts (rounded up to 1 MiB
    when ``base`` is at least 1 MiB). Every part but the last has this size."""
    need = -(-size // max_parts) if size > 0 else 0
    if need <= base:
        return base
    if base >= _MIB:
        need = -(-need // _MIB) * _MIB
    return need


def error_code(exc: BaseException) -> Optional[str]:
    """The S3 error code of a botocore ClientError, else None."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code")
        return str(code) if code is not None else None
    return None


def _etag(raw: Any) -> str:
    return str(raw or "").strip().strip('"').lower()


def _md5(data: bytes) -> "hashlib._Hash":
    try:
        return hashlib.md5(data, usedforsecurity=False)
    except TypeError:  # pragma: no cover - Python < 3.9
        return hashlib.md5(data)  # noqa: S324 - an integrity checksum, not security


class _Gone(Exception):
    """The multipart upload no longer exists and the object did not land."""


@dataclass
class UploadSettings:
    part_size: int
    concurrency: int
    restarts: int
    stall_s: float
    content_md5: bool


class MultipartUpload:
    """One resumable upload of ``path`` to ``bucket``/``key``.

    ``client`` serves every request except the completion; ``complete_client``
    returns the client for CompleteMultipartUpload (its long read timeout).
    ``landed()`` says whether the object is in the bucket with this file's
    size, written after the upload started (a completion whose answer was
    lost). ``is_transient(exc)`` says whether a failed request is worth
    another round.
    """

    def __init__(
        self,
        *,
        client: Any,
        complete_client: Callable[[], Any],
        bucket: str,
        key: str,
        path: Path,
        size: int,
        settings: UploadSettings,
        landed: Callable[[], bool],
        is_transient: Callable[[BaseException], bool],
    ):
        self.client = client
        self.complete_client = complete_client
        self.bucket = bucket
        self.key = key
        self.path = Path(path)
        self.size = size
        self.s = settings
        self.landed = landed
        self.is_transient = is_transient
        self.n_parts = max(1, -(-size // settings.part_size))
        self.upload_id: Optional[str] = None
        self.completed = False
        # part number -> (ETag as the store gave it, size)
        self.parts: Dict[int, Tuple[str, int]] = {}
        self._md5: Dict[int, str] = {}
        self._lock = threading.Lock()
        self._completion_sent = False
        self._new_in_round = 0
        self._failed_op = ""
        # statistics for the final log line
        self.rounds = 0
        self.part_sends = 0
        self.resent_parts = 0
        self._ever_sent: set = set()

    # -- the parts --------------------------------------------------------

    def _span(self, n: int) -> Tuple[int, int]:
        off = (n - 1) * self.s.part_size
        return off, min(self.s.part_size, self.size - off)

    def _read(self, n: int) -> bytes:
        off, length = self._span(n)
        with self.path.open("rb") as f:
            f.seek(off)
            data = f.read(length)
        if len(data) != length:
            raise OSError(f"{self.path} changed during the upload (part {n} short)")
        return data

    def _local_md5(self, n: int) -> str:
        if n not in self._md5:
            self._md5[n] = _md5(self._read(n)).hexdigest()
        return self._md5[n]

    def _confirm(self, n: int, etag: str, length: int) -> None:
        with self._lock:
            if n not in self.parts:
                self._new_in_round += 1
                self.last_progress = time.monotonic()
            self.parts[n] = (etag, length)

    def _send_part(self, n: int) -> None:
        data = self._read(n)
        digest = _md5(data)
        self._md5[n] = digest.hexdigest()
        kwargs = dict(
            Bucket=self.bucket,
            Key=self.key,
            UploadId=self.upload_id,
            PartNumber=n,
            Body=data,
            ContentLength=len(data),
        )
        if self.s.content_md5:
            kwargs["ContentMD5"] = base64.b64encode(digest.digest()).decode("ascii")
        with self._lock:
            self.part_sends += 1
            if n in self._ever_sent:
                self.resent_parts += 1
            self._ever_sent.add(n)
        resp = self.client.upload_part(**kwargs)
        etag = resp.get("ETag", "")
        if _MD5_HEX.match(_etag(etag)) and _etag(etag) != self._md5[n]:
            # The store holds other bytes than we sent: leave it unconfirmed,
            # the next round sends it again.
            raise ConnectionError(f"part {n}: store ETag {etag} is not the MD5 of the bytes sent")
        self._confirm(n, etag, len(data))

    def _upload_parts(self, todo: List[int]) -> None:
        """Upload ``todo`` with the worker pool. The first failure stops new
        parts; the call returns (raising that failure) only after every part
        in flight has come back."""
        queue = list(reversed(todo))
        stop = threading.Event()
        errors: List[BaseException] = []

        def worker() -> None:
            while not stop.is_set():
                with self._lock:
                    if not queue:
                        return
                    n = queue.pop()
                try:
                    self._send_part(n)
                except BaseException as e:  # noqa: BLE001 - reported below
                    with self._lock:
                        if not errors:
                            self._failed_op = f"UploadPart {n}"
                        errors.append(e)
                    stop.set()
                    return

        workers = max(1, min(self.s.concurrency, len(todo)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="basilica-upload") as pool:
            for _ in range(workers):
                pool.submit(worker)
        # leaving the with-block joined every worker: nothing of this round
        # is still writing when the next round lists the parts
        if errors:
            raise errors[0]

    # -- the store's view -------------------------------------------------

    def _list_parts(self) -> Dict[int, Tuple[str, int]]:
        listed: Dict[int, Tuple[str, int]] = {}
        marker = 0
        while True:
            kwargs = dict(Bucket=self.bucket, Key=self.key, UploadId=self.upload_id)
            if marker:
                kwargs["PartNumberMarker"] = marker
            resp = self.client.list_parts(**kwargs)
            for p in resp.get("Parts", []) or []:
                listed[int(p["PartNumber"])] = (p.get("ETag", ""), int(p.get("Size", -1)))
            if not resp.get("IsTruncated"):
                return listed
            nxt = int(resp.get("NextPartNumberMarker") or 0)
            if nxt <= marker:  # a store that pages wrongly: stop rather than loop
                return listed
            marker = nxt

    def _reconcile(self, listed: Dict[int, Tuple[str, int]]) -> None:
        """Keep only parts the store holds with our bytes."""
        kept: Dict[int, Tuple[str, int]] = {}
        for n in range(1, self.n_parts + 1):
            if n not in listed:
                continue
            etag, size = listed[n]
            if size != self._span(n)[1]:
                continue
            mine = self.parts.get(n)
            if mine is not None and _etag(mine[0]) == _etag(etag):
                kept[n] = mine
            elif _MD5_HEX.match(_etag(etag)) and _etag(etag) == self._local_md5(n):
                kept[n] = (etag, size)
        with self._lock:
            new = [n for n in kept if n not in self.parts]
            self.parts = kept
        for n in new:  # an answer lost in flight, verified: counts as progress
            with self._lock:
                self._new_in_round += 1
                self.last_progress = time.monotonic()

    # -- one round --------------------------------------------------------

    def _round(self) -> None:
        if self.upload_id is None:
            self._failed_op = "CreateMultipartUpload"
            resp = self.client.create_multipart_upload(Bucket=self.bucket, Key=self.key)
            self.upload_id = resp["UploadId"]
            self.parts = {}
            self._completion_sent = False
        elif self.rounds > 1:
            self._failed_op = "ListParts"
            try:
                listed = self._list_parts()
            except Exception as e:
                if error_code(e) != "NoSuchUpload":
                    raise
                self._failed_op = "HeadObject"
                if self._completion_sent and self.landed():
                    self.completed = True
                    return
                raise _Gone(f"multipart upload {self.upload_id} of {self.key} is gone") from e
            self._reconcile(listed)
        todo = [n for n in range(1, self.n_parts + 1) if n not in self.parts]
        if todo:
            self._upload_parts(todo)
        self._failed_op = "CompleteMultipartUpload"
        self._completion_sent = True
        parts = [{"PartNumber": n, "ETag": self.parts[n][0]} for n in sorted(self.parts)]
        try:
            self.complete_client().complete_multipart_upload(
                Bucket=self.bucket,
                Key=self.key,
                UploadId=self.upload_id,
                MultipartUpload={"Parts": parts},
            )
        except Exception as e:
            # A completion retried after it landed answers NoSuchUpload.
            if error_code(e) == "NoSuchUpload" or "NoSuchUpload" in str(e):
                self._failed_op = "HeadObject"
                if self.landed():
                    self.completed = True
                    return
                raise _Gone(f"multipart upload {self.upload_id} of {self.key} is gone") from e
            raise
        self.completed = True

    def _put_once(self) -> None:
        data = self.path.read_bytes()
        kwargs = dict(Bucket=self.bucket, Key=self.key, Body=data)
        if self.s.content_md5:
            kwargs["ContentMD5"] = base64.b64encode(_md5(data).digest()).decode("ascii")
        self._failed_op = "PutObject"
        self.part_sends += 1
        self.client.put_object(**kwargs)
        self.completed = True

    # -- the loop ---------------------------------------------------------

    def abort_quietly(self) -> bool:
        """Abort the multipart upload; False when that failed (the caller's
        sweep or cleanup debt takes over)."""
        if self.upload_id is None or self.completed:
            return True
        try:
            self.client.abort_multipart_upload(
                Bucket=self.bucket, Key=self.key, UploadId=self.upload_id
            )
            return True
        except Exception as e:  # noqa: BLE001 - best effort
            if error_code(e) == "NoSuchUpload":
                return True
            _log.warning("abort of multipart upload %s of %s failed (%s)", self.upload_id, self.key, e)
            return False

    def run(self) -> None:
        single = self.size < self.s.part_size
        self.last_progress = time.monotonic()
        no_progress = 0
        fresh = 0
        started = time.monotonic()
        while True:
            self.rounds += 1
            self._new_in_round = 0
            try:
                if single:
                    self._put_once()
                else:
                    self._round()
                if self.completed:
                    _log.info(
                        "uploaded %s (%.1f GB) in %.0fs: %d round(s), %d part(s), %d sent twice",
                        self.key, self.size / 1e9, time.monotonic() - started, self.rounds,
                        self.n_parts, self.resent_parts,
                    )
                    return
            except _Gone as gone:
                fresh += 1
                if fresh > self.s.restarts:
                    raise (gone.__cause__ or gone)
                _log.warning("%s; starting it again from part 1", gone)
                self.upload_id = None
                self.parts = {}
                no_progress += 1
            except Exception as e:
                if not (self.is_transient(e) or error_code(e) == "NoSuchUpload"):
                    self.abort_quietly()
                    raise
                if self._new_in_round:
                    no_progress = 0
                else:
                    no_progress += 1
                stalled = time.monotonic() - self.last_progress
                if no_progress > self.s.restarts and stalled >= self.s.stall_s:
                    _log.warning(
                        "upload of %s gave up after %d round(s) without progress and %.0fs "
                        "without a confirmed part (%s: %s)",
                        self.key, no_progress, stalled, self._failed_op, e,
                    )
                    self.abort_quietly()
                    raise
                wait = min(RESTART_WAIT_CAP_S, 10.0 * backoff_s(max(1, no_progress)))
                if single:
                    done, total, left = 0, 1, self.size
                else:
                    done, total = len(self.parts), self.n_parts
                    left = sum(self._span(n)[1] for n in range(1, total + 1) if n not in self.parts)
                _log.warning(
                    "upload of %s (%.1f GB) failed in %s (%s: %s); upload id %s, %d of %d parts "
                    "in the bucket, %.1f GB to send; resuming in %.0fs (round %d, %d without progress)",
                    self.key, self.size / 1e9, self._failed_op or "?", type(e).__name__, e,
                    self.upload_id, done, total, left / 1e9, wait, self.rounds, no_progress,
                )
                time.sleep(wait)


def sweep(client: Any, bucket: str, key: str, skip: Iterable[str] = ()) -> int:
    """Abort every multipart upload whose key is exactly ``key`` (ids in
    ``skip`` excepted). Returns how many were aborted; raises when the listing
    or an abort fails (the caller keeps the key as cleanup debt)."""
    skip = set(skip)
    aborted = 0
    key_marker: Optional[str] = None
    id_marker: Optional[str] = None
    while True:
        kwargs = dict(Bucket=bucket, Prefix=key)
        if key_marker is not None:
            kwargs["KeyMarker"] = key_marker
        if id_marker is not None:
            kwargs["UploadIdMarker"] = id_marker
        resp = client.list_multipart_uploads(**kwargs)
        for u in resp.get("Uploads", []) or []:
            if u.get("Key") != key or u.get("UploadId") in skip:
                continue
            try:
                client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=u["UploadId"])
            except Exception as e:  # noqa: BLE001
                if error_code(e) != "NoSuchUpload":
                    raise
            aborted += 1
        if not resp.get("IsTruncated"):
            return aborted
        nk, ni = resp.get("NextKeyMarker"), resp.get("NextUploadIdMarker")
        if (nk, ni) == (key_marker, id_marker) or (nk is None and ni is None):
            return aborted
        key_marker, id_marker = nk, ni
