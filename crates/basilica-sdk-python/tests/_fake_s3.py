"""An in-process fake of the S3 multipart API for upload tests.

It keeps multipart uploads, parts (ETag = MD5 of the bytes, as on R2 and
plain S3) and objects in memory, checks Content-MD5, pages ListParts two parts
at a time, and injects faults: an error before the store acts (the request
never arrived) or after it acted (the answer was lost), a network outage of N
calls, and hooks around UploadPart for concurrency tests.

``upload_file`` emulates boto3's managed transfer (s3transfer) as the SDK used
it up to 0.36.8: create, upload the parts, complete; on any failure abort the
upload once (errors of that abort are swallowed) and raise. That lets the same
tests run against the old publisher code.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import threading
from collections import Counter

from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

URL = "https://acc.example"


def client_error(code, op):
    return ClientError({"Error": {"Code": code, "Message": code}}, op)


def unreachable():
    return EndpointConnectionError(endpoint_url=URL)


def read_timeout():
    return ReadTimeoutError(endpoint_url=URL)


class Fault:
    def __init__(self, op, error, *, part=None, land=False, times=1, effect=None):
        self.op, self.error, self.part = op, error, part
        self.land, self.times, self.effect = land, times, effect


class FakeStore:
    PAGE = 2

    def __init__(self):
        self.lock = threading.RLock()
        self.uploads = {}  # id -> {"key", "parts": {n: (etag, bytes)}, "state"}
        self.objects = {}  # key -> {"body", "modified"}
        self.calls = []  # (op, part number or None), every call that reached the fake
        self.events = []  # ("end", op, part) after a call returned or raised
        self.faults = []
        self.down = 0  # the next `down` calls fail as unreachable
        self.next_id = 0
        self.inflight = 0
        self.max_inflight = 0
        self.md5_seen = {}  # part -> ContentMD5 header (None when absent)
        self.barrier = None  # threading.Barrier the first UploadParts wait on
        self.before_part = None  # callable(n) run inside UploadPart

    # -- helpers -----------------------------------------------------------

    def fault(self, op, error, **kw):
        self.faults.append(Fault(op, error, **kw))

    def sends(self):
        return Counter(p for op, p in self.calls if op == "upload_part")

    def count(self, op):
        return sum(1 for o, _ in self.calls if o == op)

    def open_uploads(self, key):
        return sorted(i for i, u in self.uploads.items() if u["key"] == key and u["state"] == "open")

    def body(self, key):
        obj = self.objects.get(key)
        return obj["body"] if obj else None

    def _enter(self, op, part=None):
        with self.lock:
            self.calls.append((op, part))
            if self.down > 0:
                self.down -= 1
                raise unreachable()
            for f in self.faults:
                if f.op == op and (f.part is None or f.part == part) and f.times > 0:
                    f.times -= 1
                    if not f.land:
                        if f.effect:
                            f.effect(self)
                        raise f.error
                    return f
        return None

    @staticmethod
    def _after(f, store):
        if f is not None:
            if f.effect:
                f.effect(store)
            raise f.error

    def _open(self, upload_id, op):
        u = self.uploads.get(upload_id)
        if u is None or u["state"] != "open":
            raise client_error("NoSuchUpload", op)
        return u

    # -- the S3 surface ----------------------------------------------------

    def create_multipart_upload(self, Bucket, Key, **kw):
        f = self._enter("create_multipart_upload")
        with self.lock:
            self.next_id += 1
            uid = f"u{self.next_id}"
            self.uploads[uid] = {"key": Key, "parts": {}, "state": "open"}
        self._after(f, self)
        return {"UploadId": uid}

    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body, ContentLength=None, ContentMD5=None):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            barrier = self.barrier
            if barrier is not None:
                try:
                    barrier.wait(timeout=2)
                except threading.BrokenBarrierError:
                    pass
            if self.before_part:
                self.before_part(PartNumber)
            f = self._enter("upload_part", PartNumber)
            data = bytes(Body)
            with self.lock:
                self.md5_seen[PartNumber] = ContentMD5
                if ContentMD5 is not None and ContentMD5 != base64.b64encode(hashlib.md5(data).digest()).decode():
                    raise client_error("BadDigest", "UploadPart")
                u = self._open(UploadId, "UploadPart")
                etag = '"' + hashlib.md5(data).hexdigest() + '"'
                u["parts"][PartNumber] = (etag, data)
            self._after(f, self)
            return {"ETag": etag}
        finally:
            with self.lock:
                self.inflight -= 1
                self.events.append(("end", "upload_part", PartNumber))

    def list_parts(self, Bucket, Key, UploadId, PartNumberMarker=0, **kw):
        f = self._enter("list_parts")
        with self.lock:
            self.events.append(("end", "list_parts", None))
            u = self._open(UploadId, "ListParts")
            nums = sorted(n for n in u["parts"] if n > PartNumberMarker)
            page = nums[: self.PAGE]
            resp = {
                "Parts": [
                    {"PartNumber": n, "ETag": u["parts"][n][0], "Size": len(u["parts"][n][1])}
                    for n in page
                ],
                "IsTruncated": len(nums) > self.PAGE,
            }
            if resp["IsTruncated"]:
                resp["NextPartNumberMarker"] = page[-1]
        self._after(f, self)
        return resp

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        f = self._enter("complete_multipart_upload")
        with self.lock:
            u = self._open(UploadId, "CompleteMultipartUpload")
            want = MultipartUpload["Parts"]
            nums = [p["PartNumber"] for p in want]
            if nums != list(range(1, len(nums) + 1)) or any(
                p["PartNumber"] not in u["parts"] or u["parts"][p["PartNumber"]][0] != p["ETag"]
                for p in want
            ):
                raise client_error("InvalidPart", "CompleteMultipartUpload")
            body = b"".join(u["parts"][n][1] for n in nums)
            u["state"] = "completed"
            self.objects[Key] = {"body": body, "modified": datetime.datetime.now(datetime.timezone.utc)}
        self._after(f, self)
        return {}

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        f = self._enter("abort_multipart_upload")
        with self.lock:
            u = self._open(UploadId, "AbortMultipartUpload")
            u["state"] = "aborted"
        self._after(f, self)
        return {}

    def list_multipart_uploads(self, Bucket, Prefix="", **kw):
        f = self._enter("list_multipart_uploads")
        with self.lock:
            ups = [
                {"Key": u["key"], "UploadId": i}
                for i, u in sorted(self.uploads.items())
                if u["state"] == "open" and u["key"].startswith(Prefix)
            ]
        self._after(f, self)
        return {"Uploads": ups, "IsTruncated": False}

    def head_object(self, Bucket, Key):
        self._enter("head_object")
        obj = self.objects.get(Key)
        if obj is None:
            raise client_error("404", "HeadObject")
        return {"ContentLength": len(obj["body"]), "LastModified": obj["modified"]}

    def put_object(self, Bucket, Key, Body, ContentMD5=None, **kw):
        f = self._enter("put_object")
        with self.lock:
            self.objects[Key] = {"body": bytes(Body), "modified": datetime.datetime.now(datetime.timezone.utc)}
        self._after(f, self)
        return {}

    def delete_object(self, Bucket, Key):
        self._enter("delete_object")
        self.objects.pop(Key, None)
        return {}

    # -- boto3's managed transfer, as the SDK used it up to 0.36.8 ---------

    def upload_file(self, filename, bucket, key, Config=None):
        with open(filename, "rb") as fh:
            data = fh.read()
        if Config is None or len(data) < Config.multipart_threshold:
            self.put_object(Bucket=bucket, Key=key, Body=data)
            return
        chunk = Config.multipart_chunksize
        uid = self.create_multipart_upload(Bucket=bucket, Key=key)["UploadId"]
        try:
            parts = []
            for i, off in enumerate(range(0, len(data), chunk), start=1):
                r = self.upload_part(Bucket=bucket, Key=key, UploadId=uid, PartNumber=i, Body=data[off:off + chunk])
                parts.append({"PartNumber": i, "ETag": r["ETag"]})
            self.complete_multipart_upload(
                Bucket=bucket, Key=key, UploadId=uid, MultipartUpload={"Parts": parts}
            )
        except Exception:
            try:
                self.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=uid)
            except Exception:  # noqa: BLE001 - s3transfer logs and drops it
                pass
            raise
