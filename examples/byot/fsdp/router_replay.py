"""Router replay (R3) for the HF Qwen3-MoE sparse block (transformers 4.x).

The session records which experts vLLM routed every input position to
(``generate(return_routed_experts=True)``, sessions created with
``serving={"routing": True}``). Replaying them in the trainer's forward
pass removes the routing half of the train/inference mismatch: a near-tie
token can no longer pick a different top-k here than it did when it was
sampled.

What is forced and what is not: the recorded ids choose WHICH experts run.
Their weights are still this forward pass's ``softmax(router_logits)``
gathered at those ids (renormalised when ``norm_topk_prob``), so the router
keeps its gradient (R3, arXiv 2510.11370). A row of -1 (a position the
session did not record, padding, or the last token) uses the model's own
top-k.

    import router_replay
    router_replay.install(every_expert=True)    # before FSDP wraps the model
    router_replay.attach_layer_indices(model)
    routing = router_replay.batch_routing([out.routed_experts[i] for i in idx],
                                          [len(s) for s in seqs], width)
    with router_replay.replay(model, routing, layers=out.routed_experts[0].layers):
        logits = model(input_ids=ids).logits
        loss.backward()  # keep active across backward when gradient checkpointing is on

``install`` replaces ``Qwen3MoeSparseMoeBlock.forward``. With
``every_expert=True`` every expert runs on every forward (on an empty batch
when no token chose it), as ``byot_grpo_fsdp.patch_moe_every_expert`` does,
so FSDP2 sees a gradient for every expert parameter on every rank. Ids are
sorted within each row on both paths (own and replayed), so a replayed
routing equal to the model's own gives bit-identical outputs.

``install(router_fp32=True)`` (``BYOT_ROUTER_FP32=1`` in
``byot_grpo_fsdp.py``) also computes the router in FP32, to match sessions
created with ``serving={"routerFp32": True}``. Under FSDP mixed precision
the gate weight is all-gathered in BF16 and ``self.gate(x)`` rounds the
logits to BF16, while the FP32 session hands vLLM's router unrounded FP32
logits. With the flag the gate is ``F.linear(x.float(), weight.float())``
(BF16 x BF16 products are exact in FP32, so both sides agree up to
summation order), softmax and top-k run on those logits, and the routing
weights stay FP32 when they scale the expert outputs (vLLM's fused MoE
multiplies by FP32 weights too); the block's output is accumulated in FP32
and cast to the model dtype once. The gradient reaches the FP32 master
weight through the cast. Without the flag the block computes exactly what
it did before.

``STATS`` counts, while replay is active, the rows replayed and the rows
whose recorded experts differ from what this forward pass would have chosen
(the routing flips replay removed).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

STATS = {"rows": 0, "flipped": 0, "own": 0}


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def _block_cls():
    from transformers.models.qwen3_moe import modeling_qwen3_moe as qm

    return qm.Qwen3MoeSparseMoeBlock


def route(block, x: torch.Tensor, router_logits: torch.Tensor, forced: torch.Tensor | None,
          weights_dtype: torch.dtype | None = None):
    """(weights, ids) for ``x`` (tokens x hidden): own top-k, or ``forced``
    ids (tokens x top_k, -1 rows = own) with weights from this pass's
    softmax. Ids are sorted within each row. Weights are cast to
    ``weights_dtype`` (default ``x.dtype``)."""
    probs = F.softmax(router_logits, dim=1, dtype=torch.float)
    own = torch.topk(probs, block.top_k, dim=-1).indices.sort(dim=-1).values
    ids = own
    if forced is not None:
        forced = forced.to(device=own.device, dtype=own.dtype).sort(dim=-1).values
        use = (forced >= 0).all(dim=-1)
        ids = torch.where(use[:, None], forced, own)
        with torch.no_grad():
            STATS["rows"] += int(use.sum())
            STATS["own"] += int((~use).sum())
            STATS["flipped"] += int((use & (forced != own).any(dim=-1)).sum())
    weights = probs.gather(1, ids)
    if block.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(weights_dtype or x.dtype), ids


def router_logits_fp32(gate, x: torch.Tensor) -> torch.Tensor:
    """The gate's logits computed in FP32 from the (possibly BF16) input and
    weight; what an FP32-router session computes."""
    bias = None if gate.bias is None else gate.bias.float()
    return F.linear(x.float(), gate.weight.float(), bias)


def _forward(every_expert: bool, router_fp32: bool = False):
    def forward(self, hidden_states):
        b, s, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        router_logits = router_logits_fp32(self.gate, x) if router_fp32 else self.gate(x)
        forced = getattr(self, "_r3_forced", None)
        if forced is not None:
            if forced.shape[:2] != (b, s):
                raise ValueError(f"replayed routing is {tuple(forced.shape)}, the batch is {(b, s)}")
            forced = forced.reshape(b * s, -1)
        weights, chosen = route(self, x, router_logits, forced,
                                torch.float32 if router_fp32 else None)
        if getattr(self, "_r3_capture", None) is not None:
            self._r3_capture.append(chosen.detach().view(b, s, -1))
        out = torch.zeros_like(x, dtype=torch.float32 if router_fp32 else x.dtype)
        mask = F.one_hot(chosen, num_classes=self.num_experts).permute(2, 1, 0)
        experts = range(self.num_experts) if every_expert else \
            torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
        for e in experts:
            slot, token = torch.where(mask[e])  # empty when no token chose expert e
            y = self.experts[e](x[token])
            if router_fp32:
                out.index_add_(0, token, y.float() * weights[token, slot, None])
            else:
                out.index_add_(0, token, (y * weights[token, slot, None]).to(x.dtype))
        return out.to(x.dtype).view(b, s, h), router_logits

    return forward


def install(every_expert: bool = True, router_fp32: bool = False) -> None:
    """Replace ``Qwen3MoeSparseMoeBlock.forward`` (class-wide). With
    ``router_fp32`` the router runs in FP32 (see the module docstring)."""
    _block_cls().forward = _forward(every_expert, router_fp32)


def moe_blocks(model) -> dict:
    """``{decoder layer index: sparse block}``."""
    cls = _block_cls()
    inner = getattr(model, "model", model)
    return {i: layer.mlp for i, layer in enumerate(inner.layers) if isinstance(layer.mlp, cls)}


def attach_layer_indices(model) -> dict:
    blocks = moe_blocks(model)
    for i, block in blocks.items():
        block._r3_layer = i
    return blocks


@contextlib.contextmanager
def replay(model, routing: torch.Tensor, layers: list[int] | None = None):
    """Force ``routing`` (long, ``[batch, seq, n_layers, top_k]``, -1 =
    own) on every forward inside the block. Keep the context active across
    ``backward()`` when gradient checkpointing is enabled so activation
    recomputation uses the same forced routing instead of falling back to
    own routing. ``layers[j]`` is the decoder layer of routing column ``j``
    (default: the model's MoE layers in order)."""
    blocks = moe_blocks(model)
    order = list(layers) if layers is not None else sorted(blocks)
    if routing.dim() != 4 or routing.shape[2] != len(order):
        raise ValueError(f"routing {tuple(routing.shape)} does not cover {len(order)} MoE layers")
    missing = [i for i in order if i not in blocks]
    if missing:
        raise ValueError(f"routing names layers {missing} that are not MoE layers of this model")
    try:
        for j, i in enumerate(order):
            blocks[i]._r3_forced = routing[:, :, j, :]
        yield
    finally:
        for block in blocks.values():
            block._r3_forced = None


@contextlib.contextmanager
def capture(model):
    """Record the experts every forward inside the block chose:
    ``out["routing"]`` is ``[batch, seq, n_moe_layers, top_k]`` (layers in
    order, ids sorted) of the LAST forward, ``out["layers"]`` their decoder
    indices. For tests and experiments (the session supplies the real one)."""
    blocks = moe_blocks(model)
    out = {"layers": sorted(blocks)}
    for block in blocks.values():
        block._r3_capture = []
    try:
        yield out
    finally:
        rows = [blocks[i]._r3_capture[-1] for i in out["layers"] if blocks[i]._r3_capture]
        if len(rows) == len(blocks):
            out["routing"] = torch.stack(rows, dim=2)
        for block in blocks.values():
            block._r3_capture = None


def batch_routing(routed, lengths: list[int], width: int, device=None) -> torch.Tensor:
    """``[batch, width, layers, top_k]`` from per-sequence routing (SDK
    ``RoutedExperts``, or arrays shaped ``(len - 1, layers, top_k)`` with -1
    for missing rows). Position ``p`` < ``len - 1`` takes the recorded
    row; the last token and the padding get -1 (own routing; under causal
    attention they never reach a real token's logits)."""
    arrays = [r.to_numpy() if hasattr(r, "to_numpy") else r for r in routed]
    _, n_layers, top_k = arrays[0].shape
    out = torch.full((len(arrays), width, n_layers, top_k), -1, dtype=torch.long)
    for i, (arr, n) in enumerate(zip(arrays, lengths)):
        t = torch.as_tensor(arr, dtype=torch.long)
        if t.shape != (max(n - 1, 0), n_layers, top_k):
            raise ValueError(f"sequence {i}: routing {tuple(t.shape)} for {n} tokens")
        out[i, : t.shape[0]] = t
    return out if device is None else out.to(device)
