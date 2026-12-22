"""CPU self-test for byot_grpo_fsdp.py: the sharding, loading, gradient and
gather logic on a tiny random Qwen3-MoE, no GPU and no Basilica needed.

    torchrun --nproc-per-node 2 selftest_fsdp.py      # gloo on CPU

Checks, per rank count and micro-batch size:
1. sharded load: gathering the loaded model gives the checkpoint back bit for bit
2. gradients equal an unsharded single-process reference of the same GRPO loss
   (loss scaling by world size, uneven slices, zero-weighted dummy passes)
3. every expert parameter has a gradient on every rank (the MoE collective rule)
4. after an optimizer step, the gather returns the checkpoint's names and shapes
5. every off-policy correction (none, tis, mis, sc, sc_mis: trainer-recomputed old logprobs,
   importance weights, score centering over a top-k head) gives the unsharded reference's
   gradients
6. the tolerance gate (GPU_DAY_GATE=group): the sharded decision equals the unsharded one, the
   gradient is the reference's without the dropped group, and every group out skips the update
   (no gradient, then a normal step and the gather still work)
7. router_replay.replay() under gradient checkpointing matches an uncheckpointed reference
8. patch_chunked_logprobs() patches both Qwen3MoeForCausalLM and dense Qwen3ForCausalLM and
   handles empty completions without crashing in torch.cat()
9. guard regressions: policy_created guard and ext_ssh_key removal in cleanup_resources(),
   ssh_tunnel_argv '--' separator and leading-'-' rejection, rank0_call() KeyboardInterrupt
   handling without broadcast, safe_prob() overflow guard, and absence of serving-proxy probes

SELFTEST_NO_PATCH=1 skips patch_moe_every_expert(): rank 1 then aborts in its
first backward (the ranks' expert gradients no longer line up in FSDP2's
reduce-scatter), which is why the trainer needs the patch.
"""
import os, sys, tempfile

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byot_grpo_fsdp as T  # noqa: E402


def make_checkpoint(path):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=256, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False,
                         max_position_embeddings=128)
    model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)  # the real checkpoint is bf16
    model.save_pretrained(path, max_shard_size="200KB")  # several files + an index, like the real one


def batch_for(ref, n_seqs, device):
    g = torch.Generator().manual_seed(1)
    seqs, plens = [], []
    for i in range(n_seqs):
        plen = 3 + i % 3
        seqs.append(torch.randint(1, 256, (plen + 4 + i % 5,), generator=g).tolist())
        plens.append(plen)
    with torch.no_grad():
        lps = T.logprobs(ref, seqs, plens, device)
    # The sampler's logprobs: close to the trainer's, not equal (ratio != 1).
    sampler = [(lp + 0.05 * torch.randn(lp.shape, generator=g)).tolist() for lp in lps]
    adv = torch.randn(n_seqs, generator=g).tolist()
    ntok = sum(len(s) - p for s, p in zip(seqs, plens))
    return dict(seqs=seqs, plens=plens, sampler_lp=sampler, adv=adv, ntok=ntok)


def reference_grads(snap, batch, device):
    """The same objective, unsharded, one process: sum over ALL sequences / ntok."""
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32)
    ref.config.use_cache = False
    loss = torch.zeros(())
    for j, lp in enumerate(T.logprobs(ref, batch["seqs"], batch["plens"], device)):
        ratio = torch.exp(lp - torch.tensor(batch["sampler_lp"][j]))
        a = batch["adv"][j]
        loss = loss - torch.minimum(ratio * a, ratio.clamp(1 - T.CLIP, 1 + T.CLIP) * a).sum()
    (loss / batch["ntok"]).backward()
    return ref, {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}


def with_heads(batch, k=4):
    """A fake sampler top-k head per token: random ids, probabilities summing to 0.6."""
    g = torch.Generator().manual_seed(2)
    ids, q, m = [], [], []
    for s, p in zip(batch["seqs"], batch["plens"]):
        t = len(s) - p
        ids.append(torch.randint(0, 256, (t, k), generator=g).tolist())
        w = torch.rand(t, k, generator=g)
        q.append((0.6 * w / w.sum(-1, keepdim=True)).tolist())
        m.append([[1.0] * k for _ in range(t)])
    return {**batch, "head_ids": ids, "head_q": q, "head_m": m}


def reference_grads_corrected(snap, batch, device, mode):
    """Off-policy corrected objective, unsharded: old logprobs from the trainer itself, the sampler
    only in the importance weight, plus a * sum_H c s for score centering."""
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32)
    ref.config.use_cache = False
    sc = mode in ("sc", "sc_mis")
    heads = [torch.tensor(h) for h in batch["head_ids"]] if sc else None
    loss = torch.zeros(())
    for j, x in enumerate(T.logprobs(ref, batch["seqs"], batch["plens"], device, heads=heads)):
        lp, lp_head = x if sc else (x, None)
        prox = lp.detach()
        old = torch.tensor(batch["sampler_lp"][j])
        ratio = torch.exp(lp - prox)
        r = torch.exp(prox - old)
        w = (torch.ones_like(r) if mode in ("none", "sc") else r.clamp(max=T.TIS_CAP) if mode == "tis"
             else T.mis_weight(r))
        a = batch["adv"][j]
        loss = loss - (w * torch.minimum(ratio * a, ratio.clamp(1 - T.CLIP, 1 + T.CLIP) * a)).sum()
        if sc:
            c = T.centering_weights(torch.tensor(batch["head_q"][j]), torch.tensor(batch["head_m"][j]),
                                    lp_head.detach().exp(), mis=mode == "sc_mis")
            loss = loss + a * (c * lp_head).sum()
    (loss / batch["ntok"]).backward()
    return {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cpu")
    if not os.environ.get("SELFTEST_NO_PATCH"):
        T.patch_moe_every_expert()

    tmp = [tempfile.mkdtemp(prefix="fsdp-selftest-") if rank == 0 else None]
    dist.broadcast_object_list(tmp, src=0)
    snap = tmp[0]
    if rank == 0:
        make_checkpoint(snap)
    dist.barrier()
    names = list(T.checkpoint_names(snap))
    ok = True

    def check(cond, msg):
        nonlocal ok
        if rank == 0:
            print(("PASS " if cond else "FAIL ") + msg, flush=True)
        ok = ok and cond

    # 1. sharded load round-trips the checkpoint exactly
    model = T.build_model(snap, device, param_dtype=torch.float32)
    loaded = dict(T.gather_bf16(model, names))
    if rank == 0:
        from safetensors import safe_open
        files = T.checkpoint_names(snap)
        same = all(torch.equal(loaded[n], safe_open(os.path.join(snap, files[n]), "pt").get_tensor(n))
                   for n in names)
    check(rank != 0 or same, f"[world {world}] sharded load gathers back the checkpoint bit for bit")

    # 2 + 3. gradients vs the unsharded reference, for uneven slices and dummy passes
    for n_seqs, micro in ((7, 2), (3, 1), (1, 1)):
        T.MICRO = micro
        plain = _plain(snap)
        batch = batch_for(plain, n_seqs, device)
        _, want = reference_grads(snap, batch, device)
        model.zero_grad(set_to_none=True)
        mm = T.grpo_backward(model, batch, device)
        # The fake sampler is the reference logprob plus N(0, 0.05^2) noise, so
        # the token-mean k3 = E[e^d - d - 1] should be near sigma^2/2 = 1.25e-3.
        check(mm["tokens"] == batch["ntok"] and 3e-4 < mm["k3"] < 4e-3 and 0 < mm["dmax"] < 1,
              f"[world {world}, {n_seqs} seqs, micro {micro}] mismatch stats: k3 {mm['k3']:.2e}, "
              f"k1 {mm['k1']:+.2e}, clip {mm['clip']:.2%}, max|d| {mm['dmax']:.3f}, tokens {mm['tokens']}")
        worst, missing = 0.0, []
        for n, p in model.named_parameters():
            if p.grad is None:
                missing.append(n)
                continue
            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            w = want.get(n, torch.zeros_like(g))
            worst = max(worst, (g - w).abs().max().item() / (w.abs().max().item() + 1e-12))
        check(not missing, f"[world {world}, {n_seqs} seqs, micro {micro}] every parameter has a gradient "
                           f"(missing: {missing[:3]})")
        check(worst < 1e-4, f"[world {world}, {n_seqs} seqs, micro {micro}] gradients match the unsharded "
                            f"reference (worst relative error {worst:.2e})")

    # 5. the off-policy corrections against their unsharded reference
    T.MICRO = 2
    for mode in ("none", "tis", "mis", "sc", "sc_mis"):
        T.CORRECTION, T.SC = mode, mode in ("sc", "sc_mis")
        batch = with_heads(batch_for(_plain(snap), 7, device))
        if mode == "mis":  # push some tokens outside the band so the mask acts
            batch["sampler_lp"] = [[x - 2.0 if i % 4 == 0 else x for i, x in enumerate(lp)]
                                   for lp in batch["sampler_lp"]]
        want = reference_grads_corrected(snap, batch, device, mode)
        model.zero_grad(set_to_none=True)
        mm = T.grpo_backward(model, batch, device)
        worst = 0.0
        for n, p in model.named_parameters():
            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            w = want.get(n, torch.zeros_like(g))
            worst = max(worst, (g - w).abs().max().item() / (w.abs().max().item() + 1e-12))
        check(worst < 1e-4 and (mode != "mis" or mm["masked"] > 0) and (not T.SC or mm["center"] > 0),
              f"[world {world}] correction {mode}: gradients match the reference (worst relative error "
              f"{worst:.2e}); masked {mm['masked']:.2%}, centering {mm['center']:.2e}, gap {mm['gap']:.3f}")
    # 6. the tolerance gate on the sharded model: group 1 (sequences 4-6, the second session) is far
    # off its sampler; the decision (per-sequence sums reduced over the ranks) matches the one an
    # unsharded single process takes, and the gradient is the reference's on the batch with group 1
    # left out of the advantages and the normaliser. Then every group out: no gradient at all.
    T.MICRO = 2
    plain = _plain(snap)
    gbatch = batch_for(plain, 7, device)
    gbatch["sampler_lp"] = [[x - (0.5 if t % 2 else -0.5) if i >= 4 else x for t, x in enumerate(lp)]
                            for i, lp in enumerate(gbatch["sampler_lp"])]
    gbatch["group"] = [0] * 4 + [1] * 3
    rows = []
    with torch.no_grad():
        for j, lp in enumerate(T.logprobs(plain, gbatch["seqs"], gbatch["plens"], device)):
            d = (lp - torch.tensor(gbatch["sampler_lp"][j])).double()
            rows.append([d.sum().item(), (torch.exp(d) - d - 1).sum().item(), d.numel()])
    want_drop, want_info = T.gate_decide(rows, gbatch["group"], "group", 2e-2, "k3")
    kept_ntok = sum(len(s) - p for s, p in zip(gbatch["seqs"][:4], gbatch["plens"][:4]))
    without = {**gbatch, "adv": gbatch["adv"][:4] + [0.0] * 3, "ntok": kept_ntok}
    wants = {"ppo": reference_grads(snap, without, device)[1],
             "mis": reference_grads_corrected(snap, without, device, "mis")}
    for mode in ("ppo", "mis"):
        T.CORRECTION, T.SC = mode, False
        model.zero_grad(set_to_none=True)
        mm = T.grpo_backward(model, gbatch, device, gate="group", tau=2e-2)
        got = [(g["dropped"], round(g["k3"], 6)) for g in mm["gate_drop"]]
        ref = [(g["dropped"], round(g["k3"], 6)) for g in want_info]
        worst = 0.0
        for n, p in model.named_parameters():
            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            w = wants[mode].get(n, torch.zeros_like(g))
            worst = max(worst, (g - w).abs().max().item() / (w.abs().max().item() + 1e-12))
        check(got == ref and [g["dropped"] for g in mm["gate_drop"]] == [False, True]
              and mm["gate_ntok"] == kept_ntok and worst < 1e-4,
              f"[world {world}] gate group ({mode}): decision {got} = unsharded {ref}, ntok {mm['gate_ntok']} "
              f"= {kept_ntok}, gradients match the reference without group 1 (worst relative error {worst:.2e})")
    T.CORRECTION = "ppo"
    model.zero_grad(set_to_none=True)
    mm = T.grpo_backward(model, gbatch, device, gate="group", tau=1e-6)
    none_grad = all(p.grad is None for p in model.parameters())
    check(mm["gate_skipped_update"] and none_grad and mm["tokens"] == gbatch["ntok"],
          f"[world {world}] gate: every group out skips the update (no gradient on any rank), "
          f"stats still cover {mm['tokens']} tokens")

    T.CORRECTION, T.SC = "ppo", False
    model.zero_grad(set_to_none=True)
    T.grpo_backward(model, batch_for(_plain(snap), 7, device), device)

    # 4. a step, then the gather: checkpoint names and shapes, values moved
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    norm = T.grad_norm(model)
    opt.step()
    after = T.gather_bf16(model, names)
    if rank == 0:
        shapes_ok = [n for n, _ in after] == names and all(t.shape == loaded[n].shape for n, t in after)
        moved = sum(not torch.equal(t, loaded[n]) for n, t in after)
    check(bool(torch.isfinite(norm)), f"[world {world}] global grad norm is finite ({norm.item():.4f})")
    check(rank != 0 or shapes_ok, f"[world {world}] gathered weights keep the checkpoint's names and shapes")
    check(rank != 0 or moved > len(names) // 2,
          f"[world {world}] the step changed the weights ({moved if rank == 0 else '?'} of {len(names)} tensors)")

    # 7. router_replay.replay() stays active across backward under gradient checkpointing
    import router_replay
    router_replay.install(every_expert=True)
    rmodel = T.build_model(snap, device, param_dtype=torch.float32)
    router_replay.attach_layer_indices(rmodel)
    rplain = _plain(snap)
    rplain.gradient_checkpointing_disable()
    rbatch = batch_for(rplain, 4, device)
    layers = sorted(router_replay.moe_blocks(rplain))
    # Force experts [0, 1] on every position so forced routing differs from own routing (flips > 0).
    rbatch["routing"] = [torch.tensor([[[0, 1] for _ in layers] for _ in range(len(s) - 1)], dtype=torch.int16)
                         for s in rbatch["seqs"]]
    rbatch["routing_layers"] = layers
    rref = _plain(snap)
    rref.gradient_checkpointing_disable()
    rwidth = max(len(s) for s in rbatch["seqs"])
    rforced = router_replay.batch_routing(rbatch["routing"], [len(s) for s in rbatch["seqs"]], rwidth, device)
    rloss = torch.zeros(())
    with router_replay.replay(rref, rforced, layers):
        for j, lp in enumerate(T.logprobs(rref, rbatch["seqs"], rbatch["plens"], device)):
            ratio = torch.exp(lp - torch.tensor(rbatch["sampler_lp"][j]))
            a = rbatch["adv"][j]
            rloss = rloss - torch.minimum(ratio * a, ratio.clamp(1 - T.CLIP, 1 + T.CLIP) * a).sum()
        (rloss / rbatch["ntok"]).backward()
    rwant = {n: p.grad.clone() for n, p in rref.named_parameters() if p.grad is not None}
    prev_rr, prev_micro = T.ROUTER_REPLAY, T.MICRO
    try:
        T.ROUTER_REPLAY, T.MICRO = True, 2
        rmodel.zero_grad(set_to_none=True)
        rmm = T.grpo_backward(rmodel, rbatch, device)
    finally:
        T.ROUTER_REPLAY, T.MICRO = prev_rr, prev_micro
    rworst = 0.0
    for n, p in rmodel.named_parameters():
        g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        w = rwant.get(n, torch.zeros_like(g))
        rworst = max(rworst, (g - w).abs().max().item() / (w.abs().max().item() + 1e-12))
    check(rworst < 1e-4 and (rmm["r3_flips"] or 0.0) > 0,
          f"[world {world}] router_replay under gradient checkpointing matches uncheckpointed reference "
          f"(worst relative error {rworst:.2e}, r3_flips {rmm['r3_flips']:.2%})")

    # 8 + 9. chunked logprobs (MoE + dense Qwen3 + empty completion) and safety/guard regressions
    if rank == 0:
        import math
        from types import SimpleNamespace
        from transformers import Qwen3Config, Qwen3ForCausalLM

        T.patch_chunked_logprobs()
        prev_chunk = T.LOGPROB_CHUNK
        try:
            T.LOGPROB_CHUNK = 2
            dense_cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                    head_dim=16, tie_word_embeddings=False, max_position_embeddings=128)
            dense = Qwen3ForCausalLM(dense_cfg)
            moe = _plain(snap)
            for label, m_check in (("Qwen3MoeForCausalLM", moe), ("Qwen3ForCausalLM", dense)):
                # Non-empty completion matches unchunked
                seq = [1, 2, 3, 4, 5, 6, 7]
                p = 3
                ids = torch.tensor([seq], device=device)
                lp_chunk, ent_chunk = m_check(input_ids=ids, token_logprobs=(p, None, True))
                logits = m_check(input_ids=ids).logits[0, p - 1:-1].float()
                lp_ref = torch.log_softmax(logits, -1).gather(-1, ids[0, p:, None]).squeeze(-1)
                diff = (lp_chunk - lp_ref).abs().max().item()
                # Empty completion (len(target) == 0) does not crash in torch.cat()
                empty_ids = torch.tensor([[1, 2, 3]], device=device)
                empty_lp, empty_ent = m_check(input_ids=empty_ids, token_logprobs=(3, None, True))
                empty_heads = torch.zeros((0, 4), dtype=torch.long, device=device)
                (empty_lp2, empty_hd), empty_ent2 = m_check(
                    input_ids=empty_ids, token_logprobs=(3, empty_heads, True))
                (empty_lp.sum() * 0.0).backward()
                m_check.zero_grad(set_to_none=True)
                check(diff < 1e-5 and empty_lp.shape == (0,) and empty_ent.shape == (0,)
                      and empty_lp2.shape == (0,) and empty_hd.shape == (0, 4) and empty_ent2.shape == (0,),
                      f"chunked logprobs ({label}): diff {diff:.2e}, empty completion handled cleanly")
        finally:
            T.LOGPROB_CHUNK = prev_chunk

        # policy_created guard + ext_ssh_key cleanup
        deleted_sessions, deleted_policies = [], []
        fake_rl = SimpleNamespace(
            delete_session=lambda u: deleted_sessions.append(u),
            delete_policy=lambda p: deleted_policies.append(p),
        )
        key_tmp = os.path.join(snap, "ext_ssh_key_test")
        with open(key_tmp, "w") as f:
            f.write("dummy")
        ctx_existing = {"session_info": {"sessionUid": "sess-1"}, "ext_ssh_key": key_tmp}
        _, left1 = T.cleanup_resources(ctx_existing, fake_rl, "user-existing-policy")
        keep_ok = (deleted_sessions == ["sess-1"] and deleted_policies == []
                   and not left1 and not os.path.exists(key_tmp))
        ctx_created = {"policy_created": True}
        _, left2 = T.cleanup_resources(ctx_created, fake_rl, "run-created-policy")
        del_ok = (deleted_policies == ["run-created-policy"] and not left2)
        check(keep_ok and del_ok,
              "cleanup_resources: preserves pre-existing policy when policy_created is unset, "
              "deletes when set, and removes ext_ssh_key")

        # ssh_tunnel_argv: '--' before target and reject target starting with '-'
        good_argv = T.ssh_tunnel_argv({"target": "user@host.example", "ssh_port": 22, "daemon_port": 8080},
                                      "/tmp/k", "/tmp/kh")(12345)
        bad_rejected = False
        try:
            T.ssh_tunnel_argv({"target": "-oProxyCommand=id", "ssh_port": 22, "daemon_port": 8080},
                              "/tmp/k", "/tmp/kh")
        except ValueError:
            bad_rejected = True
        parse_rejected = False
        try:
            T.parse_external_groups("ext=-badhost:22")
        except SystemExit:
            parse_rejected = True
        check(good_argv[-2:] == ["--", "user@host.example"] and bad_rejected and parse_rejected,
              "ssh_tunnel_argv: passes '--' before target and rejects leading '-'")

        # serving-proxy allowlist probe removed
        check(not any("allowlist" in name and "probe" in name for name in dir(T)),
              "no serving-proxy allowlist probe is defined in byot_grpo_fsdp")

        # rank0_call KeyboardInterrupt: calls on_stop, never calls broadcast, re-raises
        stopped, broadcasted, raised_kbi = [], [], False
        orig_wait = T.threading.Event.wait

        def fake_wait(self, timeout=None):
            if timeout is not None:
                raise KeyboardInterrupt()
            return orig_wait(self, timeout)

        try:
            T.threading.Event.wait = fake_wait
            T.rank0_call(lambda: T.time.sleep(0.05), 0, lambda b: broadcasted.append(b),
                         on_stop=lambda: stopped.append(True))
        except KeyboardInterrupt:
            raised_kbi = True
        finally:
            T.threading.Event.wait = orig_wait
        check(raised_kbi and bool(stopped) and not broadcasted,
              "rank0_call: KeyboardInterrupt calls on_stop and re-raises without calling broadcast")

        # safe_prob overflow/non-finite guard
        probs_ok = (T.safe_prob(None) == 0.0 and T.safe_prob(float("inf")) == 0.0
                    and T.safe_prob(float("-inf")) == 0.0 and T.safe_prob(float("nan")) == 0.0
                    and T.safe_prob(-1e4) == 0.0 and T.safe_prob(1e4) == 1.0
                    and math.isclose(T.safe_prob(-1.0), math.exp(-1.0)))
        check(probs_ok, "safe_prob: guards non-finite and extreme logprobs without OverflowError")

        # metrics_key public configurable prefix & SESSION_GPU default
        mk = T.metrics_key()
        prev_prefix = os.environ.get("BYOT_METRICS_PREFIX")
        try:
            os.environ["BYOT_METRICS_PREFIX"] = "custom-metrics"
            mk_custom = T.metrics_key()
        finally:
            if prev_prefix is None:
                os.environ.pop("BYOT_METRICS_PREFIX", None)
            else:
                os.environ["BYOT_METRICS_PREFIX"] = prev_prefix
        check(mk.startswith("byot-fsdp/") and mk_custom.startswith("custom-metrics/")
              and (os.environ.get("BYOT_SESSION_GPU") or T.SESSION_GPU == "A100"),
              f"defaults: metrics_key={mk}, custom={mk_custom}, SESSION_GPU={T.SESSION_GPU}")

    flag = torch.tensor([0 if ok else 1])
    dist.all_reduce(flag)
    if rank == 0:
        print("SELFTEST", "OK" if flag.item() == 0 else "FAILED", flush=True)
    dist.destroy_process_group()
    sys.exit(int(flag.item() != 0))


def _plain(snap):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32)
    m.config.use_cache = False
    return m


if __name__ == "__main__":
    main()
