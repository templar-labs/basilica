"""Step-0 base match (#2931 phase 1, the producer half).

A trainer that starts from the policy's public base publishes, as its step-0
anchor, the exact bytes of the checkpoint the session's vLLM already downloaded
(measured on every recorded staging run). With ``base_match`` on, the handle
checks that equality against the trainer's own local copy of the base before the
first anchor; when every tensor matches, it uploads a small descriptor instead
of the full file::

    {"format": "pulse-base-v1", "repo": ..., "commit": ..., "stateDigest": ...}

The session's shim then builds the weights from its own copy and requires the
same digest. Nothing here is trusted by the platform: a shim that cannot verify
the descriptor refuses the revision, and the next publish is a full anchor.

Heavy deps (torch, xxhash, huggingface_hub) are imported lazily: this module is
loaded only when a publish asks for a base match.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

BASE_FORMAT = "pulse-base-v1"
DESCRIPTOR_NAME = "anchor.base.json"
_MAX_HEADER = 100 << 20
_CHUNK = 64 << 20
# Non-floating integer/bool constant buffers in HF checkpoints (e.g. Qwen3.8-Flash-Next's
# three I64 PLE hash buffers) can never ride in a BF16 PULSE snapshot; when omitted by
# the trainer, match_base emits skipNonBf16=true so the shim skips them too (#4707).
_CONSTANT_NON_BF16_DTYPES = frozenset(("I64", "I32", "I16", "I8", "U8", "BOOL"))


@dataclass(frozen=True)
class BaseMatch:
    """Verified match between a trainer snapshot and the cached HF base shards."""

    state_digest: str
    exclude_prefixes: Tuple[str, ...] = ()
    skip_non_bf16: bool = False


def local_base_shards(repo: str, commit: str) -> Optional[List[Path]]:
    """The safetensors shards of ``repo`` at ``commit`` in this machine's
    Hugging Face cache (never downloaded here), or None when they are not all
    there or ``huggingface_hub`` is not installed."""
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError:
        return None
    try:
        root = Path(
            snapshot_download(
                repo,
                revision=commit,
                local_files_only=True,
                allow_patterns=["*.safetensors", "model.safetensors.index.json"],
            )
        )
    except Exception:  # noqa: BLE001 - not cached (or offline): no base match
        return None
    index = root / "model.safetensors.index.json"
    if index.is_file():
        try:
            names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
    elif (root / "model.safetensors").is_file():
        names = ["model.safetensors"]
    else:
        return None
    shards = [root / n for n in names if isinstance(n, str)]
    if len(shards) != len(names) or not all(s.is_file() for s in shards):
        return None
    return shards


def _header(path: Path) -> tuple:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (n,) = struct.unpack("<Q", raw)
        if n > _MAX_HEADER:
            raise ValueError(f"{path}: bad safetensors header length")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def match_base(
    snapshot: Any,
    shards: List[Path],
    *,
    exclude_prefixes: Sequence[str] = (),
    skip_non_bf16: bool = False,
) -> Optional[BaseMatch]:
    """Match ``snapshot`` against ``shards`` and return a :class:`BaseMatch`,
    or None at the first difference.

    When ``exclude_prefixes`` is provided (e.g. ``("model.visual.", "mtp.")``
    for ``languageModelOnly`` VLM runs), base tensors under those prefixes are
    omitted from comparison and recorded in ``excludePrefixes``. Omitted
    integer/bool constant buffers (e.g. Qwen3.8-Flash-Next's three I64 PLE
    hash buffers) automatically set ``skip_non_bf16=True``; any floating
    non-BF16 weight or unexpected BF16 tensor still refuses the match.
    """
    import xxhash  # noqa: PLC0415

    from basilica._pulse.digest import format_digest, state_digest, tensor_digest  # noqa: PLC0415

    prefixes = tuple(sorted({p for p in exclude_prefixes if p}))
    snap_names = set(snapshot.names())
    where = {}
    used_skip_non_bf16 = bool(skip_non_bf16)
    try:
        for shard in shards:
            header, start = _header(shard)
            for name, entry in header.items():
                if prefixes and any(name.startswith(p) for p in prefixes):
                    continue
                if name in where:
                    return None
                dtype = entry.get("dtype")
                if dtype != "BF16":
                    if skip_non_bf16:
                        continue
                    if name not in snap_names and dtype in _CONSTANT_NON_BF16_DTYPES:
                        used_skip_non_bf16 = True
                        continue
                where[name] = (shard, start, entry)
    except (OSError, ValueError):
        return None
    names = snapshot.names()
    if set(where) != snap_names:
        return None
    for name in names:
        _shard, _start, entry = where[name]
        if entry.get("dtype") != "BF16" or list(entry.get("shape", ())) != list(snapshot.tensor(name).shape):
            return None
    digests = []
    files = {}
    try:
        for name in names:
            shard, start, entry = where[name]
            begin, end = (int(x) for x in entry["data_offsets"])
            f = files.get(shard)
            if f is None:
                f = files[shard] = open(shard, "rb")
            f.seek(start + begin)
            h = xxhash.xxh3_128()
            left = end - begin
            while left:
                chunk = f.read(min(left, _CHUNK))
                if not chunk:
                    return None
                h.update(chunk)
                left -= len(chunk)
            mine = tensor_digest(snapshot.tensor(name))
            if h.digest() != mine:
                return None
            digests.append(mine)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    finally:
        for f in files.values():
            f.close()
    return BaseMatch(
        state_digest=format_digest(state_digest(digests)),
        exclude_prefixes=prefixes,
        skip_non_bf16=used_skip_non_bf16,
    )


def base_digest(
    snapshot: Any,
    shards: List[Path],
    *,
    exclude_prefixes: Sequence[str] = (),
    skip_non_bf16: bool = False,
) -> Optional[str]:
    """The snapshot's stateDigest when it matches the base in ``shards``;
    None at the first difference."""
    matched = match_base(
        snapshot,
        shards,
        exclude_prefixes=exclude_prefixes,
        skip_non_bf16=skip_non_bf16,
    )
    return matched.state_digest if matched is not None else None


def descriptor_bytes(
    repo: str,
    commit: str,
    state_digest: str,
    *,
    exclude_prefixes: Sequence[str] = (),
    skip_non_bf16: bool = False,
) -> bytes:
    body: dict[str, Any] = {
        "format": BASE_FORMAT,
        "repo": repo,
        "commit": commit,
        "stateDigest": state_digest,
    }
    prefixes = sorted({p for p in exclude_prefixes if p})
    if prefixes:
        body["excludePrefixes"] = prefixes
    if skip_non_bf16:
        body["skipNonBf16"] = True
    return json.dumps(body, separators=(",", ":")).encode()
