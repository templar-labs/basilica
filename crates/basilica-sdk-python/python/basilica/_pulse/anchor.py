# Vendored from pulse-verl (basilica-backend python/pulse-verl/src/pulse_verl/anchor.py)
# for the publisher surface (#1666 / SDK 0.36). The NORMATIVE spec is
# docs/architecture/RL-TRAINING-API-CONTRACTS.md C2.4-C2.5 in basilica-backend;
# this copy must track it byte-for-byte (parity pinned by tests/test_pulse_codec.py).
# Heavy deps (torch/numpy/xxhash/zstandard/safetensors) are publisher-only:
# this package is imported LAZILY - never at basilica import time.
"""C2.5 anchors: full BF16 state as safetensors, the late-join/restart chain root.

Anchor files carry name-ascending keys and metadata
{"pulse.step": "<n>", "pulse.stateDigest": "xxh3_128:<hex>"}; loading verifies
the digest before the state is trusted.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from safetensors import safe_open

from .codec import PatchApplyError, Snapshot

_META_STEP = "pulse.step"
_META_DIGEST = "pulse.stateDigest"


def save_anchor(snapshot: Snapshot, path: Path | str, *, step: int) -> str:
    """Write the snapshot as a deterministic safetensors anchor; returns its stateDigest.

    Writes canonical sorted JSON metadata/tensor headers padded to 8 bytes so
    repeated saves of the same snapshot and step produce byte-identical files
    (and identical SHA-256 digests, required for idempotent publish retries).
    """
    digest = snapshot.digest()
    ordered = sorted(snapshot.named_tensors(), key=lambda kv: kv[0])
    header: dict[str, object] = {
        "__metadata__": {_META_DIGEST: digest, _META_STEP: str(step)}
    }
    offset = 0
    for name, tensor in ordered:
        nbytes = tensor.numel() * tensor.element_size()
        header[name] = {
            "dtype": "BF16",
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for _, tensor in ordered:
            if tensor.numel():
                f.write(
                    memoryview(
                        tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
                    )
                )
    return digest


def load_anchor(path: Path | str) -> tuple[Snapshot, int, str]:
    """Load + digest-verify an anchor; returns (snapshot, step, stateDigest)."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    if _META_STEP not in meta or _META_DIGEST not in meta:
        raise PatchApplyError(f"anchor {path} missing pulse metadata")
    snapshot = Snapshot(tensors)
    digest = snapshot.digest()
    if digest != meta[_META_DIGEST]:
        raise PatchApplyError(f"anchor {path} digest mismatch (I3 violation)")
    return snapshot, int(meta[_META_STEP]), digest
