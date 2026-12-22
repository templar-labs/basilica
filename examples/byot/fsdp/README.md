# FSDP2 GRPO trainer for BYOT

`byot_grpo_fsdp.py` is the trainer that produced our Qwen3-30B-A3B BYOT runs:
GRPO against a Basilica rollout fleet, with the trainer sharded across the
eight GPUs of one box by FSDP2. `selftest_fsdp.py` is its CPU self-test, so the
whole thing can be reviewed and exercised without a GPU and without a Basilica
account. `router_replay.py` holds the MoE router replay and fp32 router that two
of its flags switch on, kept beside it because that is one of the off-policy
corrections this example exists to be built on. One warning if router replay is
why you are here: that flag needs a change to this trainer before it runs at all
against today's SDK, and the experiment flags section below says exactly what.

## Which trainer this is

Three files in this directory get called "the trainer", and they are not the same
thing. If you landed here from a link, check you are in the right place:

| | What it is |
|---|---|
| `../byot_grpo_minimal.py` (179 lines) | The whole BYOT contract as a short single-GPU GRPO loop, meant to be copied as a starting point. |
| `../byot_grpo.py` (645 lines) | Its fuller sibling: the single-GPU trainer `../byot-train.sh` runs by default, with per-step staleness, logprob-gap and usage checks. Both of these are the ones the tester guide walks through. |
| **`byot_grpo_fsdp.py` (this one)** | The sharded descendant of those two. Same loop, but FSDP2 across the GPUs of one box, which is what makes 30B fit. This is the file that ran the 30B study, so it is also the one carrying that study's switches. |

If you want to understand the contract, read the first one. If you want to train
something large, or to build on what we actually ran, read this one.

## What this is, and what it is not

- It is the file we actually ran. The numbers further down came out of this
  code, so it is kept as it ran rather than tidied into something nicer.
- It is **not** a product component and nothing on the platform imports it. It
  is an example: read it, copy from it, or fork it into a real trainer.
- It is **one file on purpose** (heavily commented, and most functions carry a
  docstring that says why), so the whole loop can be read in one sitting with no
  indirection. A regular trainer built on it will want that split up; this one
  deliberately is not.
- It is a **single-box** trainer. One `torchrun` over the local GPUs, FSDP2 for
  the sharding, no multi-node rendezvous.
- It **creates and deletes its own policy and rollout session(s)**. Rank 0
  creates the policy, brings up `BYOT_REPLICAS` session replicas of the shape
  the `BYOT_SESSION_*` variables ask for, publishes the step-0 anchor, waits
  for the fleet to serve it, and in its `finally` deletes every session and the
  policy. It does not attach to a session somebody else made, and there is no
  mode in which it leaves one behind on purpose.
- It needs a **bucket you own** (the weights never pass through the platform)
  and a staging API key.

## The loop

Per step, on rank 0: ask the fleet for `BYOT_PROMPTS` prompts x 8 samples with
their sampler logprobs, score them, centre the advantages inside each GRPO
group. Then on every rank: one clipped policy-gradient update against the
sampler's own logprobs, over this rank's slice of the sequences. Then rank 0
again: gather the new weights and publish them as a sparse patch, and wait for
the fleet to acknowledge the new revision before the next batch is sampled.

The module docstring explains the five things that change at 30B (memory and
why FSDP2 shards the optimizer state, the meta-device load where each rank
reads only its own slice of the safetensors, rank 0 as the only process that
talks to the platform, the one-tensor-at-a-time gather for publishing, and the
MoE every-expert patch that keeps the gradient collectives aligned). Read that
first; it is the part worth reading twice.

## Verification: the CPU self-test

```bash
cd public/examples/byot/fsdp
GLOO_SOCKET_IFNAME=lo0 \
uv run --no-project -q --with torch --with "transformers>=4.51,<5" --with safetensors \
  python -m torch.distributed.run --nnodes 1 --nproc-per-node 2 \
  --master-addr 127.0.0.1 --master-port 29551 selftest_fsdp.py
```

`GLOO_SOCKET_IFNAME=lo` on Linux (`lo0` is the macOS loopback). No GPU, no
network, no Basilica account, no model download: it builds a tiny random
Qwen3-MoE checkpoint in a temporary directory and shards that. It prints one
`PASS` line per check and `SELFTEST OK` at the end, and exits non-zero on the
first failure.

What it proves, per rank count and micro-batch size:

1. the sharded meta-device load gathers back the checkpoint bit for bit;
2. the sharded gradients equal an unsharded single-process reference of the
   same GRPO loss, including the loss scaling by world size, uneven slices and
   the zero-weighted dummy passes (last run: worst relative error 8.5e-7);
3. every expert parameter has a gradient on every rank, which is the MoE
   collective rule the trainer patches the model for;
4. after an optimizer step the gather returns the checkpoint's own names and
   shapes, which is what the fleet's vLLM loads;
5. every off-policy correction (`none`, `tis`, `mis`, `sc`, `sc_mis`) matches
   the unsharded reference, so the correction arms differ in the maths and not
   in the sharding;
6. the tolerance gate's sharded decision equals the unsharded one, and a fully
   gated batch skips the update without breaking the following step;
7. `router_replay.replay()` stays active across backward recomputation under
   gradient checkpointing and matches an uncheckpointed reference;
8. `patch_chunked_logprobs()` patches both `Qwen3MoeForCausalLM` and dense
   `Qwen3ForCausalLM` and handles empty completions without crashing;
9. safety and guard regressions (`policy_created` cleanup guard, SSH tunnel
   argument hardening, `rank0_call` Ctrl-C handling, `safe_prob` overflow guard).

`SELFTEST_NO_PATCH=1` skips the every-expert patch, and rank 1 then aborts in
its first backward pass. That is the self-test demonstrating why the patch has
to be there.

## A GPU smoke test with no platform involved

`BYOT_TRAINER_ONLY=1` runs the training side on synthetic full-length batches:
no policy, no session, no publish, no API key. It reports step time, peak GPU
memory and what one bf16 gather would cost. This is the cheapest way to find
out whether a model and a box fit together before spending a session on it.

## Environment surface

96 environment names in all, four of which are torch and Hugging Face plumbing
the file sets for itself (`PYTORCH_CUDA_ALLOC_CONF`, `HF_HUB_DISABLE_XET`,
`LOCAL_RANK`, `LOCAL_WORLD_SIZE`). The rest fall into four groups, and only the
first two matter for an ordinary run.

### Credentials and endpoint (required unless noted)

| Variable | Meaning |
|---|---|
| `BASILICA_STAGING_API_KEY` | staging API key |
| `BASILICA_API_URL` | default `https://api-staging.basilica.ai` |
| `BYOT_BUCKET`, `BYOT_ENDPOINT` | your bucket and its S3 endpoint |
| `BYOT_ACCESS_KEY_ID`, `BYOT_SECRET_ACCESS_KEY` | read-write key for that bucket |

### The knobs that matter

| Variable | Default | Meaning |
|---|---|---|
| `BYOT_MODEL` | `Qwen/Qwen3-30B-A3B` | any Qwen3 dense or MoE checkpoint |
| `BYOT_TASK` | `gsm8k` | `gsm8k`, `countdown` or `dapo` |
| `BYOT_TRAIN_STEPS` (or `STEPS`) | 20 | training steps |
| `BYOT_PROMPTS` | 8 | prompts per step; 8 samples each (the GRPO group) |
| `BYOT_LR` | 1e-6 | AdamW learning rate |
| `BYOT_MICRO_BATCH` | 2 | sequences per forward pass, per rank |
| `BYOT_MAX_TOKENS` | 384 | answer length cap |
| `BYOT_THINKING` | off | Qwen3 thinking mode (long reasoning) |
| `BYOT_CPU_OFFLOAD` | off | FSDP2 CPU offload, for a box that is short of GPU memory |
| `BYOT_POLICY` | random | policy name; a fresh random one per run otherwise |
| `BYOT_EVAL_PROMPTS`, `BYOT_EVAL_EVERY` | 128, 5 | the fixed greedy evaluation set and its period |
| `BYOT_K3_SYNC_EVERY` | 5 | every Nth batch is sampled at the trainer's current weights, so its mismatch measures numerics with no staleness in it |
| `BYOT_SESSION_GPU`, `BYOT_SESSION_GPUS` | `A100`, 1 | rollout GPU type, and tensor parallel per replica |
| `BYOT_SESSION_MEMORY_GIB`, `BYOT_SESSION_CPU_CORES` | 128, 16 | per replica pod |
| `BYOT_SESSION_MIN_GPU_GB` | 80 | a 61 GB model needs an 80 GB-class GPU |
| `BYOT_REPLICAS` | 1 | rollout replicas serving the same policy |

### Timeouts, retries and the run deadline

`BYOT_CONTROL_RETRY_S` (1200), `BYOT_SESSION_READY_TIMEOUT` (3600),
`BYOT_WAIT_ACTIVE_S` (3600), `BYOT_WAIT_PROGRESS_S` (600),
`BYOT_RANK0_BEAT_S` (300), `BYOT_RANK0_LIMIT_S` (10800),
`BYOT_RUN_DEADLINE_S` (0, off), `BYOT_RUN_STEP_S` (2700), `BYOT_RUN_END_S`
(6000), `BYOT_MIN_FREE_GB` (150 on disk, 70 in memory),
`BYOT_OFFLOAD_THREADS`, `BASILICA_PUBLISH_ENCODE_THREADS`,
`BASILICA_PUBLISH_ENCODE_WORKERS`, `BYOT_PUBLISH_DIR`.

These exist because rank 0 does the platform calls while ranks 1 to 7 wait in a
collective: a rank-0 section that outlives the process group's timeout would
hang the whole box, so rank 0 heartbeats and every section has a limit above
its own bound. If you only ever run short jobs you can ignore the whole group;
on a run of a day or more they are the difference between a clean stop and a
wedged box.

### Experiment flags

Everything named `GPU_DAY_*` (the prefix is what our launcher forwarded to the
box) plus a handful of `BYOT_*` ones. Almost all of them are off by default, and
off means the trainer behaves as it did before that experiment was added. The
five exceptions, which are on or non-neutral by default because a run taught us
they should be, are `GPU_DAY_NEUTRAL_SAMPLING` (1), `GPU_DAY_OVERLONG` (`mask`),
`GPU_DAY_ANCHOR_EVERY` (10000), `GPU_DAY_ENTROPY` (1) and `GPU_DAY_EVAL_SPLIT`
(8); the first three are the ones that differ from the recorded run. Grouped by
the study they belong to:

- **Off-policy correction.** `GPU_DAY_P1_CORRECTION` (`ppo` default, else
  `none`, `tis`, `mis`, `sc`, `sc_mis`), `BYOT_TRAIN_TIS_CAP`,
  `GPU_DAY_P1_MIS_BAND`, `GPU_DAY_P1_TOPK`. `ppo` clips against the sampler's
  logprobs; the others recompute the old logprobs in the trainer (one extra
  forward per step) and let the sampler in only through an importance weight,
  optionally with score centering over the sampler's top-k. This is the group a
  correction experiment will live in.
- **Staleness.** `GPU_DAY_P1_PUBLISH_EVERY` (publish every Nth step, so
  batches come from older revisions on purpose), `GPU_DAY_PIPELINE` (the lag-1
  generation pipeline: generate batch N+1 while step N trains and publishes).
- **Mixed fleet.** `GPU_DAY_P1_SECOND_GPU` / `_SECOND_QUANT`, `_THIRD_GPU` /
  `_THIRD_QUANT` add sampler groups of other GPU types or quantizations and
  split each step's prompts between them; `GPU_DAY_P1_QUANT` sets the first
  group. `GPU_DAY_P1_EXTERNAL_GROUPS` and the `GPU_DAY_P1_EXT_*` family drive a
  sampler daemon on a box of our own over an SSH tunnel instead of a session,
  which is how non-NVIDIA accelerators got into a fleet.
- **Sampling and reward shape.** `GPU_DAY_NEUTRAL_SAMPLING` (default 1: send
  top-p 1, top-k -1, min-p 0 explicitly, so the session's own generation config
  cannot truncate the distribution the update assumes),
  `GPU_DAY_OVERLONG` / `_CACHE` (what happens to answers cut at the token cap),
  `GPU_DAY_P1_SEED`.
- **Measurement.** `GPU_DAY_ENTROPY`, `GPU_DAY_EVAL_SPLIT`, `GPU_DAY_GEN_SPLIT`,
  `GPU_DAY_GEN_TIMEOUT`, `GPU_DAY_LOGPROB_CHUNK` (logprobs in chunks for 16k
  token answers), `GPU_DAY_AIME` / `_N` / `_EVERY` / `_TEMP` (a held-out AIME
  evaluation), `GPU_DAY_PROBE_LENGTHS` / `_PROMPTS` / `_SAMPLES` / `_GEN` (a
  context-depth mismatch probe that trains nothing), `BYOT_RECORD` (write every
  batch to the bucket for offline replay).
- **Tolerance gate.** `GPU_DAY_GATE` (`off`, `group`, `seq`), `_GATE_TAU`
  (required when it is on, there is no default), `_GATE_STAT`, `_GATE_PATIENCE`.
  Drops the samples whose train/inference mismatch is too large, so one drifting
  sampler cannot steer the policy.
- **Platform paths.** `BYOT_DIRECT_FETCH` with `BYOT_RO_ACCESS_KEY_ID` /
  `BYOT_RO_SECRET_ACCESS_KEY` (sessions fetch the anchor straight from the
  bucket on a presigned URL instead of through the relay),
  `BYOT_REQUIRE_DIRECT` and `BYOT_DIRECT_DEADLINE_S` (its tripwire),
  `GPU_DAY_ANCHOR_EVERY`, `GPU_DAY_BASE_MATCH` (publish a small descriptor at
  step 0 when the weights are exactly the policy's pinned base),
  `GPU_DAY_P1_ENGINE_VLLM` (pin the session's engine line), `BYOT_METRICS_PREFIX`
  and `GPU_DAY_P1_BATCH` (metrics key prefix in your bucket).
- **Router replay.** `BYOT_ROUTER_REPLAY` and `BYOT_ROUTER_FP32` make the
  trainer's forward pass follow the experts vLLM actually routed each token to,
  and compute the router in fp32 on both sides. They live in
  `router_replay.py` next to the trainer, which is here because MoE router
  replay is one of the corrections this example is meant to be built on, and a
  flag that cannot run is no use to anyone. It is imported lazily, so the
  trainer works whether or not you use it.

  **`BYOT_ROUTER_REPLAY=1` does not run against any SDK you can get today,
  including the 0.36.8 release. Read this before planning an experiment on it.**

  This trainer asks the session for routing with `return_routed_experts=True`,
  and reads the answer as objects with `.to_numpy()`, `.layers` and `.missing`
  (`out.routed_experts[0].layers`). The SDK's routing surface, which landed on
  2026-11-23, is a different shape: the request field is `return_routing=True`,
  and `GenerateResult.routed_experts` holds base64 `.npy` strings that you decode
  through a separate module, `basilica.routing` (`decode_routed_experts`, or
  `RoutingAssembler` for a multi-turn rollout). The keyword this trainer sends
  has never existed in the SDK on any branch of this repository, and neither has
  the object shape it reads: the October runs that used router replay were driven
  by a wheel built outside this repository, so there is no SDK line you can
  install that matches the trainer.

  Worth being blunt about the consequence, so you do not spend an afternoon
  looking for a version that does not exist: the router replay results from
  those runs cannot be reproduced from this repository at all. The wheel that
  drove them is not here, so it is not in any release built from here either,
  and not in any tag you can check out. Anything you do with this flag starts
  from the change described below, and its
  numbers will be your own rather than a reproduction of ours.

  What that does when you set the flag: `generate()` takes unknown keywords as
  extras, so the request is sent without asking for routing, nothing comes back
  in `routed_experts`, and the first batch stops with an `IndexError` on
  `out.routed_experts[0]`. It fails loudly instead of quietly training on
  whatever routing the trainer would have chosen itself, which is the right way
  round, but it does fail.

  To use the flag you have to change this trainer in the two places it touches
  routing: send `return_routing=True` instead, and decode each row with
  `basilica.routing.decode_routed_experts` before handing it to
  `router_replay.batch_routing`, replacing the `.layers` and `.missing` reads.
  That change is deliberately not made here, because it cannot be verified
  without a session image that captures routing, and this file is kept as the
  one that produced the numbers above.

  `BYOT_ROUTER_FP32=1` on its own never touches that path: it changes only the
  trainer's own router maths and asks the session for
  `serving={"routerFp32": True}`, so it needs a session image with the fp32
  router and nothing from the SDK's routing surface.

## Measured results

All of this is one run, Oct 21 to 25 2026, from its own `metrics.jsonl` and
`run.log` (kept with the run record, not in this repository). Numbers below were
recomputed from those two files rather than copied from a report.

**Conditions.** Qwen3-30B-A3B. Trainer: one box, 8 GPUs, FSDP2, loaded in 50 s
with 14.2 GiB on GPU 0. Rollout: two sessions, one replica x 1 A100 each, 96
GiB, 16 cores, bf16. Task `dapo` in thinking mode, 16384 max tokens, lr 1e-6,
16 prompts x 8 samples per step, 150 steps. Correction `none` (no clipping, no
importance weight), publish every 4 steps, seed 0, prompts split half and half
between the two sessions. Step-0 anchor: 689 s to upload, Active 2079 s after
the publish.

**Evaluation.** 64 fixed DAPO problems, greedy, on the revision the fleet was
serving, at step 0, then every 20 steps, then at step 150:

| Step | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 150 |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.625 | 0.812 | **0.875** | 0.859 | **0.875** | 0.859 | 0.781 | 0.547 | 0.422 |

It learned (0.625 to 0.875, a peak first reached at step 40 and held at 80),
then collapsed below its own starting point by step 150. The collapse is visible
in the answers too: at step 0, 9% of evaluation answers were cut at the 16384
token cap and 9% had no final answer; at step 150, 56% were cut and 48% had no
final answer, with the mean answer up from 7334 to 10634 tokens. Training reward
over the same span: 0.756 mean across steps 20 to 60, 0.789 at step 120, 0.602
at 140, 0.094 at 150.

**Was it the BF16 numerics or the staleness?** Publishing every 4 steps makes
each cycle sample at lag 0, 1, 2 and 3 in turn, so the trainer-vs-sampler
divergence (k3) splits by lag. Through step 140:

| | k3 over steps 1 to 140 | after step 140 |
|---|---|---|
| lag 0 (same weights, numerics only) | 7.7e-4 to 1.6e-3, the maximum at step 137 | 1.9e-3 (141), 4.2e-3 (145), 2.4e-3 (149) |
| lag 3 (three publishes stale) | 1.1e-3 to 2.6e-2, the maximum at step 140 | 7.1e-2 (144), 1.5e-1 (148) |

The same-weights divergence stayed in the 1e-3 decade for the whole healthy
stretch and only moved once the run was already collapsing. The lag-3
divergence grew by two orders of magnitude. On that split, the collapse is a
staleness effect and not a BF16 numerics effect.

The gradient norm moved before the evaluation did: median 0.072 over steps 20 to
60, first above 5x that (0.36) at step 122, 0.95 at step 130, 2.54 at step 140,
while the evaluation was still 0.781 at step 120. So the gradient norm is the
earlier warning of the two.

**Two honest caveats on that reading.**

1. The stale part of the divergence and the gradient norm leave their baselines
   in the *same* 4-step cycle (steps 97 to 100) and then move together, cycle by
   cycle, with correlation 0.83 over steps 97 to 150 against -0.04 over steps 1
   to 96. So this run cannot say whether staleness drove the instability or
   merely tracked it; both are consistent with a feedback loop where a
   faster-moving policy makes its own stale batches worse.
2. This run is not a clean control. The sessions filled in the sampling fields
   the requests left out from the checkpoint's own generation config (top-k 20,
   top-p 0.95), so the samples came from a truncated distribution while an
   uncorrected update assumed the full one. That is exactly what
   `GPU_DAY_NEUTRAL_SAMPLING=1` now prevents, and why it defaults to on here.

**Defaults, then and now.** The run above set `BYOT_TASK=dapo`,
`BYOT_THINKING=1`, `BYOT_MAX_TOKENS=16384`, `BYOT_PROMPTS=16`, `BYOT_LR=1e-6`,
`BYOT_EVAL_PROMPTS=64`, `BYOT_EVAL_EVERY=20`, `BYOT_SESSION_GPU=A100`,
`BYOT_SESSION_MEMORY_GIB=96`, `GPU_DAY_P1_CORRECTION=none`,
`GPU_DAY_P1_PUBLISH_EVERY=4`, `GPU_DAY_P1_SECOND_GPU=A100`,
`GPU_DAY_P1_SEED=0`. Three of the file's current defaults are **not** what that
run used, because they were added or changed in response to it:
`GPU_DAY_NEUTRAL_SAMPLING` (now 1, the run had no such flag and sampled
truncated), `GPU_DAY_ANCHOR_EVERY` (now 10000; the run took the SDK's default of
30, which forced a 61 GB re-anchor at step 124 and a 63-minute step), and
`GPU_DAY_OVERLONG` (now `mask`; the run trained on cut answers with reward 0).
Reproducing that run means setting those three back to `0`, `30` and `none`.

## Scaffolding you should expect to find

A reviewer should know which parts are here because of one arm of one study,
not because a trainer needs them:

- **External sampler groups.** `ExternalSampler`, `SshTunnel`,
  `parse_external_groups`, `install_ext_credentials`, `check_external_answer`
  and the `GPU_DAY_P1_EXT_*` variables, 394 lines across ten definitions. They drive a
  sampler daemon on a box over an SSH local forward, rebuilding by hand the
  revision manifest the operator would otherwise hand a session. This existed to
  get a non-NVIDIA accelerator into one weekend's mixed fleet. A regular trainer
  does not want any of it.
- **The direct-fetch tripwire.** `DirectFetchTripwire` reads each session's
  consumer log while the fleet loads an anchor and stops the run if one falls
  back to the relay instead of using direct fetch.
- **The engine line check.** `EngineLineCore`, `check_engine_line`,
  `session_engine_line` assert which vLLM line a session came up on. That
  mattered for one comparison between engine versions.
- **The tolerance gate.** Written for a mixed-fleet arm, never on by default,
  and it refuses to start without a threshold measured for the sampler in use.
- **The context probe.** `probe_mismatch`, `code_files`, `code_prompt` sample
  answers at a range of prompt lengths and measure the logprob gap. It trains
  nothing; it answers one question about whether the mismatch grows with context
  depth.
- **AIME evaluation.** A second held-out evaluation added for one study.
- **The run deadline and retry budget.** `control`, `rank0_call`,
  `deadline_cut`, `WaitProgress` and the `BYOT_RUN_*` variables bound retry
  durations, keep non-rank-0 workers from timing out in Gloo collectives, and
  allow long runs to finish evaluation and cleanup cleanly before an outer time
  limit.
- **`GPU_DAY_` as a prefix** means only that our launcher forwarded those
  variables to the box. It carries no other meaning.

## Running it for real

This trainer always needs `torchrun`, including at one GPU: it calls
`dist.init_process_group` unconditionally, which fails with
`environment variable RANK expected, but not set` when started as plain
`python`. That matters because `../byot-train.sh` launches the trainer under
`torchrun` only when `BYOT_TRAINER_GPUS` is above 1, so pointing it at this file
with `BYOT_TRAINER_GPUS=1` cannot work. Use 2 or more, or launch `torchrun
--standalone --nproc-per-node 1` yourself.

`run-qwen3-30b.sh` in this directory is the 30B preset for `../byot-train.sh`:
it rents an 8-GPU box, uploads this file and launches it under `torchrun`. See
the parent [`README.md`](../README.md) and
[`BYOT-GUIDE.md`](../BYOT-GUIDE.md) for credentials, cost and cleanup. Direct
invocation, once a box has the dependencies and the environment:

```bash
pip install "basilica-sdk[publisher]>=0.36.1" "transformers>=4.51,<5" datasets
torchrun --nproc-per-node 8 byot_grpo_fsdp.py
```

`transformers` is pinned below 5 on purpose: v5 fuses expert weights into
tensors whose names no longer match the checkpoint, and the publisher has to
emit the checkpoint's own names, because that is what the fleet's vLLM loads.
