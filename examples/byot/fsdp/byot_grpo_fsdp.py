#!/usr/bin/env python3
"""GRPO for a large MoE model (Qwen3-30B-A3B) through a Basilica BYOT session,
with the trainer sharded across the GPUs of one box by FSDP2.

The loop is the same as byot_grpo_minimal.py: sample through the session ->
score -> PPO-clip update against the sampler's own logprobs -> publish the new
weights as a sparse patch. What changes at 30B:

- Memory. fp32 master weights + AdamW state + fp32 grads are ~16 bytes per
  parameter, ~490 GB for 30.5B parameters. FSDP2 shards all of it across the
  GPUs (8x H100 80GB: ~61 GB each), and computes in bf16.
- Loading. The model is built on the meta device (no memory) and every rank
  copies ONLY its own shard of each tensor out of the safetensors files.
- One driver. Rank 0 talks to Basilica (sampling, publishing); the sampled
  batch is broadcast and every rank trains on its slice of the sequences.
- Publishing. Weights are gathered to rank 0 one tensor at a time and cast to
  bf16 under the checkpoint's own names (~61 GB of host RAM on rank 0, plus
  what the publisher keeps to compute the next sparse patch).
- MoE routing. Different ranks route tokens to different experts. FSDP2
  reduce-scatters the gradients of a layer's parameters that got one, so an
  expert that saw tokens on one rank but not on another would desynchronise
  that collective. patch_moe_every_expert() makes every expert run on every
  forward (on an empty batch when no token picked it), so every expert
  parameter always has a gradient, zero when unused.

    pip install "basilica-sdk[publisher]>=0.36.1" "transformers>=4.51,<5" datasets
    export BASILICA_STAGING_API_KEY=... BYOT_BUCKET=... BYOT_ENDPOINT=... \
           BYOT_ACCESS_KEY_ID=... BYOT_SECRET_ACCESS_KEY=...
    torchrun --nproc-per-node 8 byot_grpo_fsdp.py

transformers is pinned below 5 because v5 fuses expert weights into tensors
whose names no longer match the checkpoint; the publisher must emit the
checkpoint's names, which is what the fleet's vLLM loads.
"""
import contextlib, datetime, hashlib, json, math, os, re, secrets, statistics, threading, time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads: Xet can stall
# Qwen3-30B on 8 x 80 GB: the AdamW step OOMed with 15 GiB reserved but unallocated
# (fragmentation after 6K-token backward passes), 2026-10-20.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor

MODEL = os.environ.get("BYOT_MODEL", "Qwen/Qwen3-30B-A3B")
STEPS = int(os.environ.get("STEPS", os.environ.get("BYOT_TRAIN_STEPS", "20")))
PROMPTS = int(os.environ.get("BYOT_PROMPTS", "8"))  # prompts per step
N, CLIP = 8, 0.2  # 8 samples per prompt (the GRPO group), PPO clip range
LR = float(os.environ.get("BYOT_LR", "1e-6"))
TASK_NAME = os.environ.get("BYOT_TASK", "gsm8k")  # gsm8k | countdown (see TASKS)
MICRO = int(os.environ.get("BYOT_MICRO_BATCH", "2"))  # sequences per forward, per rank
MAX_TOKENS = int(os.environ.get("BYOT_MAX_TOKENS", "384"))
# Qwen3 thinking mode: the chat template opens a <think> block and the model reasons at
# length before answering (long sequences, where train/inference mismatch accumulates).
# Rewards read the last answer in the text, so the reasoning before it is ignored.
THINKING = os.environ.get("BYOT_THINKING") == "1"
# Fixed evaluation: the same held-out problems, greedy, on the anchor, every
# EVAL_EVERY steps and on the last step. Per-step training reward scores a
# different batch each step, so only this shows whether the model learns.
# The default stays 128 so older launchers keep their training prompt order: the training
# stream is the rest of the data, shuffled, so its order depends on this too (countdown,
# dapo). Larger eval sets (e.g. BYOT_EVAL_PROMPTS=256) give finer resolution than 64
# problems (where one answer is 1.6 points); BYOT_EVAL_PROMPTS=64 matches the 30B run in README.md.
EVAL_PROMPTS = int(os.environ.get("BYOT_EVAL_PROMPTS", "128"))
EVAL_EVERY = int(os.environ.get("BYOT_EVAL_EVERY", "5"))  # 0: no evaluation
# Train/inference mismatch: every K3_SYNC_EVERY steps the batch is sampled at
# the trainer's CURRENT weights (wait for the latest revision, assert it), so
# its k3 measures numerics alone, with no staleness mixed in. 0: never.
K3_SYNC_EVERY = int(os.environ.get("BYOT_K3_SYNC_EVERY", "5"))
# Record every batch (token ids, sampler logprobs, rewards, advantages, served
# revision) to s3://<bucket>/byot-recordings/<policy>/ for offline replay.
RECORD = os.environ.get("BYOT_RECORD") == "1"
# Router replay (R3, router_replay.py): the session records which experts vLLM
# routed every token to and the trainer's forward pass uses the same ones. Needs
# an SDK with serving= and return_routed_experts (and a session image with the
# capture hook). The mismatch line then reports the share of routing rows whose
# experts differ from the trainer's own choice (r3 flips).
ROUTER_REPLAY = os.environ.get("BYOT_ROUTER_REPLAY") == "1"
# FP32 router (router_replay.py, install(router_fp32=True)): under FSDP mixed
# precision the gate weight is all-gathered in bf16 and its logits come out
# rounded to bf16. With this the trainer computes the gate, softmax and top-k
# in fp32 and applies fp32 routing weights, and the session is created with
# serving={"routerFp32": True} so vLLM does the same (both sides must match).
# Needs an SDK that passes serving= and a session image with the FP32 router.
ROUTER_FP32 = os.environ.get("BYOT_ROUTER_FP32") == "1"
SESSION_GPU = os.environ.get("BYOT_SESSION_GPU", "A100")
SESSION_GPUS = int(os.environ.get("BYOT_SESSION_GPUS", "1"))  # tensor parallel per replica
SESSION_MEMORY_GIB = int(os.environ.get("BYOT_SESSION_MEMORY_GIB", "128"))  # per replica pod
SESSION_CPU_CORES = int(os.environ.get("BYOT_SESSION_CPU_CORES", "16"))
# A 61 GB model needs an 80 GB-class GPU (A100 also comes in 40 GB).
SESSION_MIN_GPU_GB = int(os.environ.get("BYOT_SESSION_MIN_GPU_GB", "80"))
REPLICAS = int(os.environ.get("BYOT_REPLICAS", "1"))
SESSION_READY_TIMEOUT = int(os.environ.get("BYOT_SESSION_READY_TIMEOUT", "3600"))  # seconds, all sessions
CPU_OFFLOAD = os.environ.get("BYOT_CPU_OFFLOAD") == "1"
# Off-policy correction (GPU_DAY_P1_* prefix kept for launcher compatibility):
#   ppo     PPO clip against the sampler's own logprobs (this trainer before the study; default)
# and, with the old logprobs recomputed by the trainer (one extra forward per step) and the
# sampler entering only through an importance weight r = pi_trainer / pi_sampler:
#   none    no weight          tis  min(r, TIS_CAP)        mis  r, zeroed outside the band
#   sc      score centering over the sampler's top-k, no weight      sc_mis  MIS plus centering
CORRECTION = os.environ.get("GPU_DAY_P1_CORRECTION", "ppo")
if CORRECTION not in ("ppo", "none", "tis", "mis", "sc", "sc_mis"):
    raise SystemExit(f"GPU_DAY_P1_CORRECTION={CORRECTION!r}: use ppo, none, tis, mis, sc or sc_mis")
TIS_CAP = float(os.environ.get("BYOT_TRAIN_TIS_CAP", "2.0"))
MIS_LO, MIS_HI = (float(x) for x in os.environ.get("GPU_DAY_P1_MIS_BAND", "0.2,5").split(","))
SC = CORRECTION in ("sc", "sc_mis")
TOPK = int(os.environ.get("GPU_DAY_P1_TOPK", "32"))  # sampler top-k for score centering
# Publish every Nth step only (plus before sync and eval steps): rollouts come from older revisions.
PUBLISH_EVERY = int(os.environ.get("GPU_DAY_P1_PUBLISH_EVERY", "1"))
QUANT = os.environ.get("GPU_DAY_P1_QUANT", "bf16")  # session serving.quantization: bf16 | fp8
if QUANT not in ("bf16", "fp8"):
    raise SystemExit(f"GPU_DAY_P1_QUANT={QUANT!r}: use bf16 or fp8")
# Mixed-GPU fleet: a second session on this GPU type serves the same policy (same tensor
# parallel, memory and serving options), and each step's prompts are split half and half.
SECOND_GPU = os.environ.get("GPU_DAY_P1_SECOND_GPU", "")
SECOND_QUANT = os.environ.get("GPU_DAY_P1_SECOND_QUANT", "") or QUANT
if SECOND_QUANT not in ("bf16", "fp8"):
    raise SystemExit(f"GPU_DAY_P1_SECOND_QUANT={SECOND_QUANT!r}: use bf16 or fp8")
if SECOND_GPU and PROMPTS % 2:
    raise SystemExit(f"BYOT_PROMPTS={PROMPTS}: a mixed fleet splits each step's prompts in half, use an even number")
SEED = int(os.environ.get("GPU_DAY_P1_SEED", "0"))  # training prompt order and sampling seed
# Context-length probe (no training): after the anchor is Active, for each prompt length in
# GPU_DAY_PROBE_LENGTHS (tokens of repository code plus a coding question), sample answers from the
# fleet and measure the trainer-vs-sampler logprob gap on them, to see whether the BF16 mismatch
# grows with context depth.
PROBE_LENGTHS = [int(x) for x in os.environ.get("GPU_DAY_PROBE_LENGTHS", "").split(",") if x.strip()]
PROBE_PROMPTS = int(os.environ.get("GPU_DAY_PROBE_PROMPTS", "8"))  # prompts per length
PROBE_SAMPLES = int(os.environ.get("GPU_DAY_PROBE_SAMPLES", "4"))  # answers per prompt
PROBE_GEN = int(os.environ.get("GPU_DAY_PROBE_GEN", "1024"))  # max answer tokens
PROBE_ASK = ("The files above are from one Python repository. Pick one function in the last file, "
             "explain what it does, then write a unified diff that adds input validation to it.")
# Long answers (16K-token maths reasoning, 2026-10-21):
#   GPU_DAY_GEN_SPLIT=k     one sampling request per prompt, k in flight per session, instead of one
#                           request for the whole step (that would outlast the session client's timeout)
#   GPU_DAY_GEN_TIMEOUT     seconds the session client waits for one request (SDK default 1800)
#   GPU_DAY_LOGPROB_CHUNK=c  the trainer's logprobs c answer tokens at a time, each chunk's logits
#                           recomputed in backward, instead of a [tokens x vocab] fp32 tensor per answer
#                           (~10 GB at 16K tokens). Needs BYOT_MICRO_BATCH=1.
GEN_SPLIT = int(os.environ.get("GPU_DAY_GEN_SPLIT", "0"))
GEN_TIMEOUT = float(os.environ.get("GPU_DAY_GEN_TIMEOUT", "0"))
# How long a control-plane call that is safe to repeat (a status read, a sampling request, a publish
# the platform never recorded) keeps retrying a transient failure before the run stops; see control().
CONTROL_RETRY_S = float(os.environ.get("BYOT_CONTROL_RETRY_S", "1200"))
# Rank 0 talks to Basilica while the other ranks wait in a broadcast, which the process group ends after
# GLOO_TIMEOUT_S (a stuck training collective must still be caught within it). So rank0() sends the other
# ranks a heartbeat every RANK0_BEAT_S (no broadcast waits longer), and gives every rank-0 section a limit
# above its own bound: past it the run stops cleanly on every rank instead of waiting.
# BYOT_RANK0_LIMIT_S: the limit of each section inside the training loop (sampling, publish
# and wait, evaluation); the start and the anchor get their own, from their timeouts.
GLOO_TIMEOUT_S = 3 * 3600
RANK0_BEAT_S = float(os.environ.get("BYOT_RANK0_BEAT_S", "300"))
RANK0_LIMIT_S = float(os.environ.get("BYOT_RANK0_LIMIT_S", str(3 * 3600)))
ANCHOR_WAIT_S = 4 * 3600  # how long the anchor (step-0000, 61 GB) may take to go Active
if not 0 < RANK0_BEAT_S <= GLOO_TIMEOUT_S / 4:
    raise SystemExit(f"BYOT_RANK0_BEAT_S={RANK0_BEAT_S:g}: use a value above 0 and at most {GLOO_TIMEOUT_S / 4:g}")
# Replica replacement wait budget: BYOT_WAIT_ACTIVE_S is how long a wait for a published revision to
# go Active may take (wait_active; the anchor keeps ANCHOR_WAIT_S). The operator's ack quorum counts every
# replica, a Pending replacement for a lost one included, and that replacement fetches the anchor (61 GB,
# 9 to 23 min) and replays every patch since step-0000 (20 to 40 s each, about 75 min at step 150) before
# it acks. Past the timeout the wait raises (not transient) and the run stops. Default 3600 s.
# Every rank-0 section of the step loop may wait for a revision (the batch's
# ensure_active, the publish's wait, eval and AIME), so its limit gets the wait's extension over the default
# on top (WAIT_LIMIT_S): the limit never ends a wait inside its timeout, and with the default nothing
# changes. Ranks 1-7 get a heartbeat every RANK0_BEAT_S throughout, so gloo's timeout never meets the wait.
# BYOT_WAIT_PROGRESS_S: a progress line every that many seconds while a wait lasts (0: none).
WAIT_ACTIVE_DEFAULT_S = 3600.0
WAIT_ACTIVE_S = float(os.environ.get("BYOT_WAIT_ACTIVE_S", str(WAIT_ACTIVE_DEFAULT_S)))
WAIT_PROGRESS_S = float(os.environ.get("BYOT_WAIT_PROGRESS_S", "600"))
if WAIT_ACTIVE_S <= 0 or WAIT_PROGRESS_S < 0:
    raise SystemExit(f"BYOT_WAIT_ACTIVE_S={WAIT_ACTIVE_S:g} / BYOT_WAIT_PROGRESS_S={WAIT_PROGRESS_S:g}: "
                     "use a timeout above 0 and a progress period of 0 or more")
WAIT_LIMIT_S = RANK0_LIMIT_S + max(0.0, WAIT_ACTIVE_S - WAIT_ACTIVE_DEFAULT_S)
# Run deadline: BYOT_RUN_DEADLINE_S seconds after this process started (0 or unset:
# none) the trainer wants to be done, final eval, AIME, uploads and deletes included, well before the
# launcher's outer `timeout --signal=INT` (BYOT_MAX_RUNTIME_HOURS) cuts it off. At the top of each step it
# checks whether one more step would still leave room for the end (deadline_cut); if not, this step is the
# last: it publishes, evaluates and runs AIME as the planned last step would, then the run ends normally.
# BYOT_RUN_STEP_S: the longest step (measured: 45 min); BYOT_RUN_END_S: the end after the last step (final
# eval about 2570 s + AIME about 2770 s + usage, metrics upload and deletes).
RUN_T0 = time.time()
RUN_DEADLINE_S = float(os.environ.get("BYOT_RUN_DEADLINE_S", "0"))
RUN_STEP_S = float(os.environ.get("BYOT_RUN_STEP_S", "2700"))
RUN_END_S = float(os.environ.get("BYOT_RUN_END_S", "6000"))
if RUN_DEADLINE_S < 0 or RUN_STEP_S < 0 or RUN_END_S < 0:
    raise SystemExit("BYOT_RUN_DEADLINE_S, BYOT_RUN_STEP_S and BYOT_RUN_END_S must be 0 or more")
# BYOT_DIRECT_FETCH=1: sessions download the anchor straight from the bucket on a GET URL the relay
# presigns (storage.directFetch) instead of every byte crossing the relay. The relay signs with
# the policy's own key, so the policy is registered with a separate read-only key
# (BYOT_RO_ACCESS_KEY_ID / BYOT_RO_SECRET_ACCESS_KEY); publishing keeps the read-write key.
DIRECT_FETCH = os.environ.get("BYOT_DIRECT_FETCH") == "1"
# The direct-fetch tripwire: while the fleet loads an anchor, read each session's consumer log and
# stop the run if one falls back to the relay instead of using direct fetch. BYOT_REQUIRE_DIRECT=0
# turns it off.
REQUIRE_DIRECT = DIRECT_FETCH and os.environ.get("BYOT_REQUIRE_DIRECT", "1") != "0"
DIRECT_DEADLINE_S = float(os.environ.get("BYOT_DIRECT_DEADLINE_S", "300"))
TRIPWIRE_POLL_S = 15.0
TRIPWIRE_TAIL = 2000
LOGPROB_CHUNK = int(os.environ.get("GPU_DAY_LOGPROB_CHUNK", "0"))
if LOGPROB_CHUNK and MICRO != 1:
    raise SystemExit(f"GPU_DAY_LOGPROB_CHUNK needs BYOT_MICRO_BATCH=1, not {MICRO}")
# Mixed-fleet and DAPO training knobs. Each knob's off value matches the recorded 30B run:
#   GPU_DAY_NEUTRAL_SAMPLING=1  every request sends top_p 1, top_k -1, min_p 0 and repetition
#                           penalty 1 with its temperature. A session whose vLLM runs with
#                           --generation-config auto fills every field a request leaves out from
#                           the checkpoint (Qwen3-30B-A3B: top-k 20, top-p 0.95), so the samples
#                           came from a truncated distribution while the update assumes the full
#                           one. 0: send the temperature only (the recorded run).
#   GPU_DAY_ANCHOR_EVERY=10000  publishes between full anchors. The SDK's default 30 re-anchored
#                           (61 GB upload plus fleet load) at step 124 of the recorded run: a
#                           63-minute step. 30: the recorded run.
#   GPU_DAY_OVERLONG=mask   answers cut at BYOT_MAX_TOKENS (finish_reason "length"):
#                           mask  advantage 0, left out of their group's mean and std and of the
#                                 token normaliser (the recorded run trained on them with reward 0
#                                 until 90% of answers were cut at 16K)
#                           soft  DAPO's soft overlong punishment: no mask, the reward drops
#                                 linearly over the last GPU_DAY_OVERLONG_CACHE tokens before the
#                                 cap, to -1 at the cap
#                           none  the recorded run
#   GPU_DAY_ENTROPY=1       the trainer's mean token entropy over the completion tokens, from the
#                           logits the update computes anyway (no gradient). 0: skip it.
#   GPU_DAY_EVAL_SPLIT=8    evaluation sends one request per problem, this many in flight per
#                           session, and only to BF16 sessions when the fleet mixes BF16 and FP8
#                           (an FP8 half would confound the accuracy). 0: the recorded run (split
#                           like training with GPU_DAY_GEN_SPLIT, else one batch on the first session).
#   GPU_DAY_AIME=1          also AIME 2024 + 2025 (60 problems, GPU_DAY_AIME_N samples each at
#                           GPU_DAY_AIME_TEMP, neutral sampling), at step 0, at the last step and
#                           every GPU_DAY_AIME_EVERY steps (0: only those two), on the eval sessions.
#   GPU_DAY_BASE_MATCH=1    step 0 publishes a pulse-base-v1 descriptor (under 1 KB) instead of the
#                           61 GB anchor when the weights are exactly the policy's pinned base.
#                           Needs an SDK with basilica._base_match and a session image with
#                           base-descriptor support; an older session refuses the descriptor.
#                           0: the full anchor (the recorded run).
NEUTRAL_SAMPLING = os.environ.get("GPU_DAY_NEUTRAL_SAMPLING", "1") == "1"
ANCHOR_EVERY = int(os.environ.get("GPU_DAY_ANCHOR_EVERY", "10000"))
BASE_MATCH = os.environ.get("GPU_DAY_BASE_MATCH") == "1"
OVERLONG = os.environ.get("GPU_DAY_OVERLONG", "mask")
if OVERLONG not in ("mask", "soft", "none"):
    raise SystemExit(f"GPU_DAY_OVERLONG={OVERLONG!r}: use mask, soft or none")
OVERLONG_CACHE = int(os.environ.get("GPU_DAY_OVERLONG_CACHE", "4096"))
if OVERLONG == "soft" and not 0 < OVERLONG_CACHE < MAX_TOKENS:
    raise SystemExit(f"GPU_DAY_OVERLONG_CACHE={OVERLONG_CACHE} must be between 0 and BYOT_MAX_TOKENS={MAX_TOKENS}")
ENTROPY = os.environ.get("GPU_DAY_ENTROPY", "1") == "1"
EVAL_SPLIT = int(os.environ.get("GPU_DAY_EVAL_SPLIT", "8"))
AIME = os.environ.get("GPU_DAY_AIME") == "1"
AIME_N = int(os.environ.get("GPU_DAY_AIME_N", "4"))
AIME_EVERY = int(os.environ.get("GPU_DAY_AIME_EVERY", "0"))
AIME_TEMP = float(os.environ.get("GPU_DAY_AIME_TEMP", "1.0"))
# The share of tokens whose trainer/sampler probability ratio lies outside this band is logged for
# every correction (a fixed band, not GPU_DAY_P1_MIS_BAND, so arms stay comparable).
BAND_LO, BAND_HI = 0.2, 5.0
# Tolerance gate: leave out of an update the samples whose train/inference mismatch is
# above a threshold, so one sampler that drifts (a bad node, an FP8 session, a broken kernel) cannot
# steer the policy. Off by default: every arm before it trains exactly as it did.
#   GPU_DAY_GATE=off|group|seq
#     group  per update, the token-mean mismatch of each sampler group (batch["group"]: the session
#            half of the prompts on a mixed fleet; one group on a single session) over the whole batch,
#            summed across ranks before anyone decides. A group above GPU_DAY_GATE_TAU drops all its
#            sequences: advantage 0 and its tokens out of the normaliser ntok. GRPO groups never mix
#            sessions, so every kept GRPO group is whole. When every group trips, the update is
#            skipped (no optimizer step; the unchanged weights still publish on schedule, so the
#            revision chain and every wait for step-N stay as they are).
#     seq    per sequence: drop the sequences whose own token-mean statistic is above tau (with
#            GPU_DAY_GATE_STAT=k1abs, |log| of the geometric-mean ratio: geometric-mean rejection).
#            Advantages stay as sampled (the dropped sequence still counted in its group's mean
#            and std). Every sequence dropped: the update is skipped as above.
#   GPU_DAY_GATE_TAU     the threshold, required when the gate is on (the run refuses to start
#                        without it: it depends on the sampler, measure it first)
#   GPU_DAY_GATE_STAT    k3 (default: mean of e^d - d - 1, the D1 k3) or k1abs (|mean d|)
#   GPU_DAY_GATE_PATIENCE N  a group that trips N updates in a row logs "GATE: session <x> out of
#                        tolerance N updates" (and again every N more); 0: no marker. Nothing is deleted.
# The statistic comes from the trainer's no-grad logprob pass: the corrections other than ppo
# already run it (old logprobs), ppo runs it only when the gate is on (one extra forward per step).
# The gate decides which sequences contribute; the correction's weights apply to those that remain.
# Evaluation and the context probe never go through the update, so they are never gated.
GATE = os.environ.get("GPU_DAY_GATE", "off")
if GATE not in ("off", "group", "seq"):
    raise SystemExit(f"GPU_DAY_GATE={GATE!r}: use off, group or seq")
GATE_STAT = os.environ.get("GPU_DAY_GATE_STAT", "k3")
if GATE_STAT not in ("k3", "k1abs"):
    raise SystemExit(f"GPU_DAY_GATE_STAT={GATE_STAT!r}: use k3 or k1abs")
GATE_TAU = float(os.environ["GPU_DAY_GATE_TAU"]) if os.environ.get("GPU_DAY_GATE_TAU") else None
if GATE != "off" and not (GATE_TAU is not None and 0 < GATE_TAU < math.inf):
    raise SystemExit(f"GPU_DAY_GATE={GATE} needs GPU_DAY_GATE_TAU, a positive {GATE_STAT} threshold "
                     f"(got {os.environ.get('GPU_DAY_GATE_TAU')!r}); there is no default")
GATE_PATIENCE = int(os.environ.get("GPU_DAY_GATE_PATIENCE", "0"))
# GPU_DAY_PIPELINE=1: the lag-1 generation pipeline. Rank 0 generates batch N+1 on the sessions,
# pinned to step-(N-1), while every rank trains, gathers and publishes step N. The SDK encodes and
# uploads step-N at once but its register waits in a hook (GenPipeline) until that generation has
# ended, so no session loads a new revision under a batch. Batch 1 and the K3 sync batches are
# generated at the top of their step, from step-(N-1), as without the pipeline (lag 0); every other
# batch has lag 1. Needs GPU_DAY_P1_PUBLISH_EVERY=1 (a step without a revision would make the next
# prefetch lag 2) and an SDK whose policy handle has _register. 0 (default): the synchronous loop.
PIPELINE = os.environ.get("GPU_DAY_PIPELINE") == "1"
PIPELINE_JOIN_S = 60.0  # how long the finally waits for the generation thread after the deletes
# Extended multi-group sampler fleet. Sampler groups beyond the first two sessions; every knob unset
# leaves the trainer as before.
#   GPU_DAY_P1_THIRD_GPU, GPU_DAY_P1_THIRD_QUANT  a third BYOT session group (same shape as the second)
#   GPU_DAY_P1_EXTERNAL_GROUPS  name=[user@]host:sshport[/daemonport], comma separated: external sampler
#                       groups. Rank 0 opens one SSH tunnel per group (kept alive,
#                       reopened when it drops) to the sampler daemon on that box's 127.0.0.1:daemonport
#                       (default GPU_DAY_P1_EXT_DAEMON_PORT 8080) and drives it like a session: GET
#                       /state, POST /load after every publish, POST /generate parsed by the SDK's own session
#                       client. /load carries the operator's manifest format (RevisionManifestFile: policy,
#                       targetRevision, expectedStateDigest, chain from the newest anchor with artifactUri and
#                       sha256 per entry), built from the publisher's own register calls (RegisterTap).
#   GPU_DAY_P1_EXT_SSH_KEY_B64  the per-run ed25519 key (base64 of the file), from the launcher on stdin;
#                       written to ~/byot/ext_ssh_key (0600) and removed from the environment
#   GPU_DAY_P1_EXT_KNOWN_HOSTS_B64  optional known_hosts (then StrictHostKeyChecking=yes, else accept-new)
#   GPU_DAY_P1_EXT_TOKEN        optional bearer token the daemons expect
#   GPU_DAY_P1_EXT_LOAD_DEADLINE_S 900   how long a batch waits for a group's ack of its revision after the
#                       /load was sent; a group without the ack sits that batch out (never older weights)
#   GPU_DAY_P1_EXT_ANCHOR_DEADLINE_S 3600  the same for step-0000 (the 61 GB anchor)
#   GPU_DAY_P1_EXT_READY_TIMEOUT_S 3600    how long the start waits for every daemon's /state ready
#   GPU_DAY_P1_EXT_GEN_DEADLINE_S 2700     how long a group samples one batch, the SDK client's own retries
#                       included; a group still sampling then sits the batch out
#   GPU_DAY_P1_EXT_GENERATE_PATH /generate the daemon's generate path (the SDK client posts the body a
#                       session gets on /v1/completions there)
# With more than one sampler group, every step row also carries per-group metrics under "group/<name>/..."
# and the run writes one kind "fleet" row first (each group's engine, vendor and device).
THIRD_GPU = os.environ.get("GPU_DAY_P1_THIRD_GPU", "")
THIRD_QUANT = os.environ.get("GPU_DAY_P1_THIRD_QUANT", "") or QUANT
if THIRD_QUANT not in ("bf16", "fp8"):
    raise SystemExit(f"GPU_DAY_P1_THIRD_QUANT={THIRD_QUANT!r}: use bf16 or fp8")
if THIRD_GPU and not SECOND_GPU:
    raise SystemExit("GPU_DAY_P1_THIRD_GPU needs GPU_DAY_P1_SECOND_GPU (sessions fill groups in order)")
EXT_DAEMON_PORT = int(os.environ.get("GPU_DAY_P1_EXT_DAEMON_PORT", "8080"))
EXT_LOAD_DEADLINE_S = float(os.environ.get("GPU_DAY_P1_EXT_LOAD_DEADLINE_S", "900"))
EXT_ANCHOR_DEADLINE_S = float(os.environ.get("GPU_DAY_P1_EXT_ANCHOR_DEADLINE_S", "3600"))
EXT_READY_TIMEOUT_S = float(os.environ.get("GPU_DAY_P1_EXT_READY_TIMEOUT_S", "3600"))
EXT_GEN_DEADLINE_S = float(os.environ.get("GPU_DAY_P1_EXT_GEN_DEADLINE_S", "2700"))
# While rank 0 samples, the other ranks wait in a broadcast that gloo ends after 3 h (init_process_group).
# An external group holds them at most its ack wait, its /state read and its sampling deadline; keep that
# under 2 h so the session groups have the rest.
if max(EXT_LOAD_DEADLINE_S, EXT_ANCHOR_DEADLINE_S) + 30 + EXT_GEN_DEADLINE_S > 2 * 3600:
    raise SystemExit("GPU_DAY_P1_EXT_{LOAD,ANCHOR}_DEADLINE_S + GPU_DAY_P1_EXT_GEN_DEADLINE_S must stay under 2 h "
                     "(the other ranks wait for rank 0's sampling, and gloo gives up after 3 h)")
EXT_GENERATE_PATH = os.environ.get("GPU_DAY_P1_EXT_GENERATE_PATH", "/generate")
# vLLM engine line selection for BYOT session groups, sent as the session create's engine block
# (e.g. engine: {"vllm": "0.33"}).
#   GPU_DAY_P1_ENGINE_VLLM  unset (default): no engine block, the create request as before, the API's
#                       default line (0.11). "0.11" or "0.33": every session create sends {"vllm": <value>}, and
#                       the trainer stops unless each session, once ready, reads back that line (GET engine.vllm,
#                       e.g. "0.33.0"). One knob for every session group, not one per group: a policy's sessions
#                       all run one line, and the API refuses a mixed create with SessionEngineMixed. The
#                       external groups report their own engine and are not affected.
# SDK 0.37's create_session has no engine parameter; create_session_on_line adds the block to the body that
# create_session builds, on its way into the SDK core (same validation, auth and transport).
ENGINE_VLLM = os.environ.get("GPU_DAY_P1_ENGINE_VLLM", "")
if ENGINE_VLLM not in ("", "0.11", "0.33"):
    raise SystemExit(f"GPU_DAY_P1_ENGINE_VLLM={ENGINE_VLLM!r}: use 0.11 or 0.33 (unset: the API's default line)")
# The API's refusals of an engine block, formatted for the stop message.
ENGINE_REFUSALS = {
    "CapabilityNotEnabled": "this API has no vLLM {line} session image configured on this deployment; "
                            "retrying cannot help",
    "SessionEngineMixed": "another live session of this policy runs a different vLLM line: every session "
                          "group of a policy must use one line; delete the other session first",
}


class EngineLineCore:
    """The SDK core with one change: the session create's JSON body gets the engine block. Everything else
    (the other calls, auth, transport) goes to the real core unchanged."""

    def __init__(self, core, engine):
        self._core, self._engine = core, engine

    def __getattr__(self, name):
        return getattr(self._core, name)

    def rl_create_session(self, body):
        d = json.loads(body)
        if d.get("engine") not in (None, self._engine):  # an SDK that sends its own engine block
            raise SystemExit(f"session create: the SDK sends engine {d['engine']!r}, GPU_DAY_P1_ENGINE_VLLM asks "
                             f"for {self._engine!r}")
        d["engine"] = self._engine
        return self._core.rl_create_session(json.dumps(d))


def create_session_on_line(rl, policy, line=None, **kw):
    """rl.create_session(policy, **kw), on vLLM line `line` (default ENGINE_VLLM). Unset: the plain SDK call.
    Set: an SDK whose create_session takes engine= gets it; else (SDK 0.37) a shallow copy of the namespace
    whose core adds the block to the body (EngineLineCore). A CapabilityNotEnabled or SessionEngineMixed refusal
    stops the run with what it means."""
    import copy, inspect
    line = ENGINE_VLLM if line is None else line
    if not line:
        return rl.create_session(policy, **kw)
    engine = {"vllm": line}
    try:
        params = inspect.signature(rl.create_session).parameters
    except (TypeError, ValueError):
        params = {}
    try:
        if "engine" in params:
            return rl.create_session(policy, engine=engine, **kw)
        core = getattr(rl, "_core", None)
        if not callable(getattr(core, "rl_create_session", None)):
            raise SystemExit(f"GPU_DAY_P1_ENGINE_VLLM={line}: this SDK's create_session takes no engine= and has no "
                             "core rl_create_session to extend; use an SDK that can send the engine block")
        ns = copy.copy(rl)
        ns._core = EngineLineCore(core, engine)
        return ns.create_session(policy, **kw)
    except Exception as e:  # noqa: BLE001 (re-raised unless it is an engine refusal)
        for code, why in ENGINE_REFUSALS.items():
            if code in str(e):
                raise SystemExit(f"session create on the vLLM {line} line refused ({code}): {why.format(line=line)}"
                                 f" [API: {str(e)[:300]}]") from None
        raise


def session_engine_record(sv, line=None):
    """A session group's engine in the kind "fleet" row: the serving settings and image the session reports, the
    vLLM version it reports (vllm) and the line asked for (line, None when GPU_DAY_P1_ENGINE_VLLM is unset)."""
    line = ENGINE_VLLM if line is None else line
    return dict(serving=sv.get("serving"), image=sv.get("image"), vllm=sv.get("vllm"), line=line or None)


def session_engine_line(info):
    """The vLLM version a session reports (GET engine.vllm, e.g. "0.33.0"), or None."""
    eng = (info or {}).get("engine")
    return eng.get("vllm") if isinstance(eng, dict) else None


def check_engine_line(uid, info, line=None):
    """The session's reported vLLM version; stops the run when line (default ENGINE_VLLM) is set and the
    session does not report that line ("0.33" accepts "0.33" and "0.33.<anything>", nothing else)."""
    line = ENGINE_VLLM if line is None else line
    got = session_engine_line(info)
    if line and not (isinstance(got, str) and (got == line or got.startswith(line + "."))):
        raise SystemExit(f"session {uid} reports engine vllm {got!r}, asked for the {line} line "
                         "(GPU_DAY_P1_ENGINE_VLLM): stopping before any rollout comes from another engine")
    return got


def parse_external_groups(spec, default_port=None):
    """GPU_DAY_P1_EXTERNAL_GROUPS -> [dict(name, target, ssh_port, daemon_port)] in the order given.
    `target` is [user@]host. Names are short lowercase words (they become metric names)."""
    default_port = EXT_DAEMON_PORT if default_port is None else default_port
    out = []
    for item in (x.strip() for x in spec.split(",")):
        if not item:
            continue
        m = re.fullmatch(
            r"([a-z][a-z0-9_]{0,15})=((?:[A-Za-z0-9_][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._-]*):(\d+)(?:/(\d+))?",
            item)
        if not m or m.group(2).startswith("-"):
            raise SystemExit(f"GPU_DAY_P1_EXTERNAL_GROUPS: {item!r} is not name=[user@]host:sshport[/daemonport]")
        out.append(dict(name=m.group(1), target=m.group(2), ssh_port=int(m.group(3)),
                        daemon_port=int(m.group(4)) if m.group(4) else default_port))
    names = [g["name"] for g in out]
    if len(set(names)) != len(names) or any(n.startswith("session") for n in names):
        raise SystemExit(f"GPU_DAY_P1_EXTERNAL_GROUPS: names must be unique and not start with 'session': {names}")
    return out


EXTERNAL = parse_external_groups(os.environ.get("GPU_DAY_P1_EXTERNAL_GROUPS", ""))


def fleet_groups(session_gpu=None, second_gpu=None, third_gpu=None, external=None):
    """The sampler groups in prompt order: the BYOT sessions first (session1 = ctx "session", ...), then
    the external groups. Each: dict(index, name, kind, key, gpu, quant[, external spec])."""
    session_gpu = SESSION_GPU if session_gpu is None else session_gpu
    second_gpu = SECOND_GPU if second_gpu is None else second_gpu
    third_gpu = THIRD_GPU if third_gpu is None else third_gpu
    external = EXTERNAL if external is None else external
    out = [dict(name="session1", kind="session", key="session", info="session_info", gpu=session_gpu, quant=QUANT)]
    if second_gpu:
        out.append(dict(name="session2", kind="session", key="session2", info="session2_info", gpu=second_gpu,
                        quant=SECOND_QUANT))
    if third_gpu:
        out.append(dict(name="session3", kind="session", key="session3", info="session3_info", gpu=third_gpu,
                        quant=THIRD_QUANT))
    for e in external:
        out.append(dict(name=e["name"], kind="external", key=f"ext:{e['name']}", info=None, gpu=None, quant=None,
                        spec=e))
    for i, g in enumerate(out):
        g["index"] = i
    return out


FLEET = fleet_groups()
# EXTENDED: the generic N-group sampling path (a third session or an external group). Without it every
# path below is the one the trainer always had.
EXTENDED = bool(THIRD_GPU or EXTERNAL)
MULTI = len(FLEET) > 1


def check_pipeline_config(pipeline, publish_every):
    """Every step must publish when pipelining, or batch N+2 would come from step-(N-1)."""
    if pipeline and publish_every != 1:
        raise SystemExit(f"GPU_DAY_PIPELINE=1 needs GPU_DAY_P1_PUBLISH_EVERY=1, not {publish_every}: "
                         "a step without a revision would make the next prefetched batch lag 2")


check_pipeline_config(PIPELINE, PUBLISH_EVERY)
METRICS = os.path.expanduser(os.environ.get("BYOT_METRICS_PATH", "~/byot/metrics.jsonl"))
ASK = "\nSolve step by step. Put the final numeric answer on the last line as '#### <number>'."


# ----------------------------------------------------------------- the model

def patch_moe_every_expert():
    """Run every expert on every forward (see the module docstring)."""
    import torch.nn.functional as F
    from transformers.models.qwen3_moe import modeling_qwen3_moe as qm

    def forward(self, hidden_states):
        b, s, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        router_logits = self.gate(x)
        weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        weights, chosen = torch.topk(weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights /= weights.sum(dim=-1, keepdim=True)
        weights = weights.to(x.dtype)
        out = torch.zeros_like(x)
        mask = F.one_hot(chosen, num_classes=self.num_experts).permute(2, 1, 0)
        for e, expert in enumerate(self.experts):
            slot, token = torch.where(mask[e])  # empty when no token chose expert e
            y = expert(x[token]) * weights[token, slot, None]
            out.index_add_(0, token, y.to(x.dtype))
        return out.view(b, s, h), router_logits

    qm.Qwen3MoeSparseMoeBlock.forward = forward


def token_entropy(lsm):
    """Entropy (nats) of each row of log-probabilities [T, V], no gradient. 512 rows at a time:
    at 16K tokens a [T, V] fp32 temporary would be ~10 GB."""
    with torch.no_grad():
        lsm = lsm.detach()
        if not lsm.shape[0]:
            return lsm.new_zeros(0)
        # 0 * -inf is NaN: a token with probability 0 adds nothing to the entropy.
        return torch.cat([-(x.exp().mul_(x)).nan_to_num_(0.0).sum(-1) for x in lsm.split(512)])


def patch_chunked_logprobs():
    """model(input_ids=[1, L], token_logprobs=(p, heads)) returns the logprob of every token
    from position p on (and of the sampler's top-k `heads` [L - p, K]), computing the vocab
    logits LOGPROB_CHUNK positions at a time under activation checkpointing. It runs inside
    the model's own forward so FSDP has the root's parameters (lm_head) gathered.
    token_logprobs=(p, heads, True) also returns each token's entropy: (that result, entropy [L - p]).
    Patches both Qwen3MoeForCausalLM and dense Qwen3ForCausalLM when present."""
    from torch.utils.checkpoint import checkpoint
    classes = []
    try:
        from transformers.models.qwen3_moe import modeling_qwen3_moe as qm
        classes.append(qm.Qwen3MoeForCausalLM)
    except ImportError:
        pass
    try:
        from transformers.models.qwen3 import modeling_qwen3 as qd
        classes.append(qd.Qwen3ForCausalLM)
    except ImportError:
        pass
    if not classes:
        raise RuntimeError("patch_chunked_logprobs: neither Qwen3MoeForCausalLM nor Qwen3ForCausalLM found")

    def _wrap(cls):
        if getattr(cls.forward, "_chunked_logprobs_patched", False):
            return
        orig = cls.forward

        def forward(self, input_ids=None, token_logprobs=None, **kw):
            if token_logprobs is None:
                return orig(self, input_ids=input_ids, **kw)
            p, heads, *more = token_logprobs
            want_ent = bool(more and more[0])
            hidden = self.model(input_ids=input_ids).last_hidden_state[0, p - 1:-1]
            target = input_ids[0, p:]
            if len(target) == 0:
                lsm = torch.log_softmax(self.lm_head(hidden).float(), -1)
                empty_lp = lsm.gather(-1, target[:, None]).squeeze(-1)
                if heads is None:
                    res = empty_lp
                else:
                    empty_hd = (lsm.gather(-1, heads) if heads.ndim == 2
                                else (empty_lp.sum() * 0.0).expand(heads.shape))
                    res = (empty_lp, empty_hd)
                return (res, token_entropy(lsm)) if want_ent else res

            def piece(h, t, hd):
                lsm = torch.log_softmax(self.lm_head(h).float(), -1)
                lp = lsm.gather(-1, t[:, None]).squeeze(-1)
                out = (lp,) if hd is None else (lp, lsm.gather(-1, hd))
                # The chunk's logits exist here only; the entropy (no gradient) is recomputed with
                # them in backward, a small cost next to the lm_head matmul.
                return out + (token_entropy(lsm),) if want_ent else out

            chunk = LOGPROB_CHUNK if LOGPROB_CHUNK > 0 else len(target)
            outs = [checkpoint(piece, hidden[c:c + chunk], target[c:c + chunk],
                               None if heads is None else heads[c:c + chunk], use_reentrant=False)
                    for c in range(0, len(target), chunk)]
            res = torch.cat([o[0] for o in outs]) if heads is None else \
                (torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs]))
            return (res, torch.cat([o[-1] for o in outs])) if want_ent else res

        forward._chunked_logprobs_patched = True
        cls.forward = forward

    for cls in classes:
        _wrap(cls)


class _PublishTimes:
    """Seconds a publish spends in the SDK's encode, upload and register, summed until take(). Wraps
    the classes' methods once (the snapshot's class exists only after the first root), so a re-anchor
    that replaces the snapshot object keeps being timed. Profiling only: the calls are unchanged."""

    def __init__(self):
        self.t = {"encode": 0.0, "upload": 0.0, "register": 0.0}
        self.done = False

    def _timed(self, key, fn):
        def run(*a, **kw):
            t = time.time()
            try:
                return fn(*a, **kw)
            finally:
                self.t[key] += time.time() - t
        return run

    def attach(self, handle):
        if self.done or getattr(handle, "_snapshot", None) is None:
            return
        snap = type(handle._snapshot)
        for cls, name, key in ((snap, "encode_step", "encode"), (type(handle), "_upload", "upload"),
                               (type(handle), "_register", "register")):
            if hasattr(cls, name):
                setattr(cls, name, self._timed(key, getattr(cls, name)))
        self.done = True

    def take(self):
        out, self.t = self.t, {k: 0.0 for k in self.t}
        return out


PUBLISH_TIMES = _PublishTimes()
# GPU_DAY_ENCODE_THREADS / GPU_DAY_ENCODE_WORKERS: map onto the SDK's publish encode settings
# (BASILICA_PUBLISH_ENCODE_THREADS / _WORKERS) when set.
for _ours, _sdk in (("GPU_DAY_ENCODE_THREADS", "BASILICA_PUBLISH_ENCODE_THREADS"),
                    ("GPU_DAY_ENCODE_WORKERS", "BASILICA_PUBLISH_ENCODE_WORKERS")):
    if os.environ.get(_ours):
        os.environ[_sdk] = os.environ[_ours]


def step0_root(handle):
    """Which step-0 root the SDK published with base match on: one HEAD for
    step-0000/anchor.base.json with the handle's own client. The trainer never deletes it."""
    from botocore.exceptions import ClientError
    key = handle._artifact_key("step-0000", "anchor.base.json")
    try:
        handle._s3_client().head_object(Bucket=handle._storage.bucket, Key=key)
        return "base descriptor"
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return "full anchor (the weights did not match the cached base)"
        return f"unknown (HEAD {key} failed: {e})"


def patch_old_sdk_upload():
    """SDKs up to 0.36.3 upload with boto3's 8 MiB parts (~7,300 for a 61 GB
    anchor) and a 60 s read timeout: R2 takes over a minute to complete that
    many parts, botocore retries the completion that already landed, and the
    publish fails with NoSuchUpload. Newer SDKs fix this (UPLOAD_PART_SIZE);
    for older ones, upload with 64 MiB parts and a 900 s read timeout."""
    import basilica.publisher as pub
    if hasattr(pub, "UPLOAD_PART_SIZE"):
        return
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    part = 64 * 2**20
    orig_client = pub.RlPolicyHandle._s3_client

    def _s3_client(self):
        if self._s3 is None:
            c = orig_client(self)
            self._s3 = pub._boto3().client(
                "s3", endpoint_url=self._storage.endpoint, region_name=self._storage.region,
                aws_access_key_id=self._storage.access_key_id,
                aws_secret_access_key=self._storage.secret_access_key,
                config=c.meta.config.merge(Config(read_timeout=900)))
        return self._s3

    def _upload(self, key, path):
        self._s3_client().upload_file(str(path), self._storage.bucket, key,
                                      Config=TransferConfig(multipart_threshold=part, multipart_chunksize=part))
        return f"s3://{self._storage.bucket}/{key}"

    pub.RlPolicyHandle._s3_client = _s3_client
    pub.RlPolicyHandle._upload = _upload
    print("SDK upload patched: 64 MiB parts, 900 s read timeout", flush=True)


def checkpoint_names(snap):
    """Tensor name -> safetensors file, straight from the checkpoint index."""
    index = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(index):
        return json.load(open(index))["weight_map"]
    from safetensors import safe_open
    with safe_open(os.path.join(snap, "model.safetensors"), "pt") as f:
        return {n: "model.safetensors" for n in f.keys()}


def build_model(snap, device, param_dtype=torch.bfloat16, cpu_offload=False):
    """The model, FSDP2-sharded over all ranks, fp32 master weights loaded from
    the checkpoint shard by shard (no rank ever holds the full fp32 model)."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(snap)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
    offload = CPUOffloadPolicy() if cpu_offload else OffloadPolicy()
    for layer in model.model.layers:  # one all-gather / reduce-scatter unit per decoder layer
        fully_shard(layer, mesh=mesh, mp_policy=mp, offload_policy=offload)
    fully_shard(model, mesh=mesh, mp_policy=mp, offload_policy=offload)
    model.to_empty(device="cpu" if cpu_offload else device)

    # Rotary tables are non-persistent buffers: not in the checkpoint, so
    # recompute what to_empty left uninitialised.
    for m in model.modules():
        if hasattr(m, "rope_init_fn"):
            inv_freq, m.attention_scaling = m.rope_init_fn(m.config, device)
            m.inv_freq = inv_freq
            m.original_inv_freq = inv_freq

    files = checkpoint_names(snap)
    params = dict(model.named_parameters())
    missing = sorted(set(params) - set(files))
    if missing:
        raise SystemExit(f"model parameters not in the checkpoint: {missing[:5]}")
    handles = {}
    with torch.no_grad():
        for name, p in params.items():
            f = handles.get(files[name]) or handles.setdefault(
                files[name], safe_open(os.path.join(snap, files[name]), "pt"))
            full = f.get_tensor(name).to(device, torch.float32)
            # src_data_rank=None: every rank slices its own shard locally.
            shard = distribute_tensor(full, p.device_mesh, p.placements, src_data_rank=None)
            p.to_local().copy_(shard.to_local())
            del full, shard
    return model


def gather_bf16(model, names):
    """The checkpoint's tensors as the fleet serves them (bf16), on rank 0.
    Every rank must call this: each tensor is one all-gather."""
    params = dict(model.named_parameters())
    rank0 = dist.get_rank() == 0
    # The device the mesh shards across (the GPU in training, CPU in the self-test).
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() \
        else torch.device("cpu")
    out = []
    with torch.no_grad():
        for n in names:
            p = params[n]
            if isinstance(p, DTensor):
                # Cast the local shard to bf16 on this rank's GPU, then gather
                # over NCCL: half the bytes of an fp32 gather, and with CPU
                # offload it avoids a gloo all-gather over host memory (638 s
                # for Qwen3-30B-A3B). Casting before the gather gives the same
                # bf16 values as casting after.
                local = p.to_local().to(device, torch.bfloat16)
                full = DTensor.from_local(local, p.device_mesh, p.placements, run_check=False,
                                          shape=p.size(), stride=p.stride()).full_tensor()
            else:
                full = p
            if rank0:
                out.append((n, full.to(torch.bfloat16).cpu()))
            del full
    return out


# ----------------------------------------------------------------- one update

def logprobs(model, seqs, plens, device, routing=None, layers=None, heads=None, entropy=None, chunked=True):
    """The trainer's logprob of each completion token. Right-padded with NO
    attention mask: under causal attention real tokens never see the padding
    after them, and a padding mask can make bf16 attention gradients NaN.
    ``routing`` (one array per sequence, from the session) replays the
    experts vLLM routed each position to. With ``entropy`` (a list), each
    sequence's per-token entropy (no gradient) is appended to it."""
    if LOGPROB_CHUNK and chunked and routing is None:  # one sequence per pass (MICRO is 1)
        out = []
        for i, (s, p) in enumerate(zip(seqs, plens)):
            x = model(input_ids=torch.tensor([s], device=device),
                      token_logprobs=(p, None if heads is None else heads[i], entropy is not None))
            if entropy is not None:
                x, ent = x
                entropy.append(ent)
            out.append(x)
        return out
    width = max(len(s) for s in seqs)
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=device)
    if routing is not None:
        import router_replay
        forced = router_replay.batch_routing(routing, [len(s) for s in seqs], width, device)
        with router_replay.replay(model, forced, layers):
            logits = model(input_ids=ids).logits
    else:
        logits = model(input_ids=ids).logits
    out = []
    for i, (s, p) in enumerate(zip(seqs, plens)):
        lsm = torch.log_softmax(logits[i, p - 1:len(s) - 1].float(), -1)
        lp = lsm.gather(-1, ids[i, p:len(s), None]).squeeze(-1)
        if entropy is not None:
            entropy.append(token_entropy(lsm))
        # With heads ([T, K] token ids per sequence): also the logprobs of the sampler's top-k.
        out.append(lp if heads is None else (lp, lsm.gather(-1, heads[i])))
    return out


def mis_weight(r):
    """Masked importance weight: r inside [MIS_LO, MIS_HI], 0 outside (inf-safe)."""
    return torch.where((r >= MIS_LO) & (r <= MIS_HI), r, torch.zeros_like(r))


def centering_weights(q_head, mask, p_head, mis=True):
    """Score centering over the sampler's head H (top-k): the subtracted score
    E_q[w s] ~= sum_H (q_v w_v - alpha p_v) s_v, the tail modelled with trainer probabilities
    rescaled by rho = (1 - sum_H q) / (1 - sum_H p), alpha = rho * f(1 / rho).
    Inputs are probabilities [T, K] with no gradient; returns c [T, K]."""
    q = q_head * mask
    p = p_head * mask
    rho = (1 - q.sum(-1)).clamp(min=1e-6) / (1 - p.sum(-1)).clamp(min=1e-6)
    if mis:
        w = mis_weight(p / q.clamp(min=1e-30)) * mask
        alpha = rho * mis_weight(1 / rho.clamp(min=1e-30))
    else:
        w, alpha = mask, rho
    return (q * w - alpha[:, None] * p) * mask


def gate_value(sum_d, sum_k3, count, stat=None):
    """The gate statistic of a set of tokens from its sums: token-mean k3, or |token-mean d|."""
    if count <= 0:  # no valid token: nothing to judge, never dropped
        return 0.0
    return (sum_k3 if (stat or GATE_STAT) == "k3" else abs(sum_d)) / count


def gate_decide(rows, groups, mode=None, tau=None, stat=None):
    """Which sequences the tolerance gate drops. `rows` is one [sum d, sum k3, tokens] per
    sequence of the batch, already summed across ranks, so every rank holds the same numbers
    and takes the same decision whatever the world size (the per-group sums are added up here
    in sequence order). Returns (drop per sequence, one dict per sampler group)."""
    mode, tau = mode or GATE, GATE_TAU if tau is None else tau
    gid = list(groups) if groups else [0] * len(rows)
    info = []
    for g in range(max(gid, default=0) + 1):
        s = [sum(r[c] for r, x in zip(rows, gid) if x == g) for c in range(3)]
        info.append(dict(group=g, k3=s[1] / max(s[2], 1.0), k1=s[0] / max(s[2], 1.0), tokens=int(s[2]),
                         seqs=gid.count(g), value=gate_value(*s, stat)))
    if mode == "group":
        drop = [info[x]["value"] > tau for x in gid]
    else:
        drop = [gate_value(*r, stat) > tau for r in rows]
    for g in info:
        g["seqs_dropped"] = sum(1 for x, d in zip(gid, drop) if d and x == g["group"])
        g["dropped"] = g["seqs"] > 0 and g["seqs_dropped"] == g["seqs"]
    return drop, info


def gate_streaks(streaks, info):
    """GPU_DAY_GATE_PATIENCE: consecutive updates each sampler group has been dropped, updated in
    place from this update's gate_decide groups. Returns the groups whose run of trips is a
    whole multiple of the patience (the updates that log the marker)."""
    while len(streaks) < len(info):
        streaks.append(0)
    for g in info:
        streaks[g["group"]] = streaks[g["group"]] + 1 if g["dropped"] else 0
    return [g["group"] for g in info if GATE_PATIENCE and streaks[g["group"]]
            and streaks[g["group"]] % GATE_PATIENCE == 0]


def grpo_backward(model, batch, device, gate=None, tau=None):
    """PPO-clip loss over this rank's slice of the batch, backpropagated.

    Every rank must run the SAME number of forward/backward passes (each one
    all-gathers and reduce-scatters every layer), so a rank that runs out of
    sequences does a zero-weighted pass on a dummy sequence. The loss is
    scaled by world size because FSDP2 averages gradients across ranks while
    the GRPO objective is a sum over all sequences / all completion tokens.
    ``gate`` and ``tau`` (default GPU_DAY_GATE, GPU_DAY_GATE_TAU) set the tolerance gate; with
    "gate_skipped_update" in the result no gradient was computed and no step must be taken.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    seqs, plens = batch["seqs"], batch["plens"]
    # Train/inference mismatch over valid completion tokens, with
    # d = trainer logprob - sampler logprob (Fireworks' convention):
    # sums of d (k1), of e^d - d - 1 (k3, estimates KL(sampler || trainer)),
    # the token count and tokens outside the clip band; plus max |d|.
    # [6] masked tokens (MIS), [7] |centering term|, [8] mean |trainer - sampler| sum,
    # [9] tokens whose ratio e^d is outside [BAND_LO, BAND_HI] (every correction; e^d is the MIS
    # weight r, the trainer's logprobs being at the same weights in both passes), [10] entropy
    # sum and [11] its token count (GPU_DAY_ENTROPY).
    stats = torch.zeros(12, device=device, dtype=torch.float64)
    # The same sums of d, k3, tokens and outside-band tokens per sampler group (batch["group"]:
    # 0 for the first session's half of the prompts, 1 for the second's on a mixed fleet).
    # (Two rows as always; one per sampler group when the fleet has more than two.)
    gstats = torch.zeros(max(2, len(FLEET)), 4, device=device, dtype=torch.float64)
    groups = batch.get("group")
    dmax = torch.zeros((), device=device, dtype=torch.float64)
    if ROUTER_REPLAY:
        import router_replay
        router_replay.reset_stats()
    gate = GATE if gate is None else gate
    tau = GATE_TAU if tau is None else tau
    mine = list(range(rank, len(seqs), world))
    passes = math.ceil(math.ceil(len(seqs) / world) / MICRO)

    def heads_of(idx):
        if not SC:
            return None
        return [torch.tensor(batch["head_ids"][i], device=device, dtype=torch.long) for i in idx]

    # The study's corrections: the old logprobs are the trainer's own (no gradient), computed
    # before any update with the same pass schedule on every rank (FSDP collectives).
    # With the tolerance gate on, the same pass (for ppo too) gives each sequence's sums of d
    # and k3 and its valid token count, the same d as the mismatch stats below, for gate_decide.
    prox, prox_head = {}, {}
    seqstat = torch.zeros(len(seqs), 3, device=device, dtype=torch.float64) if gate != "off" else None
    if CORRECTION != "ppo" or seqstat is not None:
        with torch.no_grad():
            for m in range(passes):
                idx = mine[m * MICRO:(m + 1) * MICRO]
                if not idx:
                    logprobs(model, [[0, 0]], [1], device)
                    continue
                routing = [batch["routing"][i] for i in idx] if batch.get("routing") else None
                for j, x in zip(idx, logprobs(model, [seqs[i] for i in idx], [plens[i] for i in idx], device,
                                              routing, batch.get("routing_layers"), heads_of(idx))):
                    if SC:
                        prox[j], prox_head[j] = x[0], x[1].exp()
                    elif CORRECTION != "ppo":
                        prox[j] = x
                    if seqstat is not None:
                        old = torch.tensor(batch["sampler_lp"][j], device=device)
                        d = ((x[0] if SC else x) - old)[torch.isfinite(old) & (old >= -1e3)].double()
                        seqstat[j, 0], seqstat[j, 1], seqstat[j, 2] = d.sum(), (torch.exp(d) - d - 1).sum(), d.numel()
    # The gate's decision, the same on every rank (the per-sequence sums are reduced first). Dropped
    # sequences still run below with advantage 0, so the mismatch stats keep covering the whole
    # batch; their tokens leave the normaliser (those overlong-masked were never in it).
    drop, gate_info, ntok, gone = [False] * len(seqs), None, batch["ntok"], 0
    if seqstat is not None:
        dist.all_reduce(seqstat, op=dist.ReduceOp.SUM)
        drop, gate_info = gate_decide(seqstat.tolist(), groups, gate, tau)
        kept = batch.get("kept") or [True] * len(seqs)
        gone = sum(len(seqs[i]) - plens[i] for i in range(len(seqs)) if drop[i] and kept[i])
        if gone:
            ntok = max(1, ntok - gone)
    # Nothing left to learn from: the same passes for the stats, no gradient, and the caller skips
    # the optimizer step (every rank agrees, so the collectives stay in step).
    skipped = seqstat is not None and all(drop)
    scale = world / ntok
    with torch.set_grad_enabled(not skipped):
        for m in range(passes):
            idx = mine[m * MICRO:(m + 1) * MICRO]
            if not idx:  # keep the collectives in step
                lp = logprobs(model, [[0, 0]], [1], device)[0]
                if not skipped:
                    (lp.sum() * 0.0).backward()
                continue
            loss = torch.zeros((), device=device)
            routing = [batch["routing"][i] for i in idx] if batch.get("routing") else None
            # Keep router_replay.replay() active across both forward and backward so gradient
            # checkpointing recomputation sees _r3_forced instead of falling back to own routing.
            replay_ctx = contextlib.nullcontext()
            if routing is not None:
                import router_replay
                mseqs = [seqs[i] for i in idx]
                width = max(len(s) for s in mseqs)
                forced = router_replay.batch_routing(routing, [len(s) for s in mseqs], width, device)
                replay_ctx = router_replay.replay(model, forced, batch.get("routing_layers"))
            ents = [] if ENTROPY else None
            with replay_ctx:
                for k, (j, lp) in enumerate(zip(idx, logprobs(model, [seqs[i] for i in idx], [plens[i] for i in idx],
                                                              device, heads=heads_of(idx), entropy=ents,
                                                              chunked=routing is None))):
                    if ents is not None and ents[k].numel():
                        stats[10] += ents[k].double().sum()
                        stats[11] += float(ents[k].numel())
                    if SC:
                        lp, lp_head = lp
                    old = torch.tensor(batch["sampler_lp"][j], device=device)
                    # No gradient where the sampler's logprob is non-finite or at
                    # vLLM's -9999 floor (exp would overflow; inf * 0 is NaN), and a
                    # clamped log-ratio, as PPO trainers do.
                    bad = ~torch.isfinite(old) | (old < -1e3)
                    a = 0.0 if drop[j] else batch["adv"][j]  # a gated sequence adds nothing
                    if CORRECTION == "ppo":
                        ratio = torch.exp((lp - old).masked_fill(bad, 0.0).clamp(-20.0, 20.0))
                        w = torch.ones_like(ratio)
                    else:
                        ratio = torch.exp((lp - prox[j]).clamp(-20.0, 20.0))
                        r = torch.exp((prox[j] - old).masked_fill(bad, 0.0).clamp(-20.0, 20.0))
                        if CORRECTION in ("none", "sc"):
                            w = torch.ones_like(r)
                        elif CORRECTION == "tis":
                            w = r.clamp(max=TIS_CAP)
                        else:
                            w = mis_weight(r)
                            stats[6] += ((w == 0) & ~bad).sum().double()
                        w = w.masked_fill(bad, 0.0)
                        if SC and a != 0:
                            c = centering_weights(torch.tensor(batch["head_q"][j], device=device),
                                                  torch.tensor(batch["head_m"][j], device=device),
                                                  prox_head[j], mis=CORRECTION == "sc_mis")
                            center = (c.masked_fill(bad[:, None], 0.0) * lp_head).sum(-1)
                            stats[7] += center.detach().abs().sum().double()
                            loss = loss + a * center.sum()
                    with torch.no_grad():
                        d = (lp.detach() - old)[~bad].double()
                        if d.numel():
                            k3 = (torch.exp(d) - d - 1).sum()
                            cnt = torch.tensor(float(d.numel()), device=device, dtype=torch.float64)
                            outside = ((d.exp() < BAND_LO) | (d.exp() > BAND_HI)).sum().double()
                            stats[:4] += torch.stack([d.sum(), k3, cnt,
                                                      ((d.exp() < 1 - CLIP) | (d.exp() > 1 + CLIP)).sum().double()])
                            dmax = torch.maximum(dmax, d.abs().max())
                            stats[8] += d.abs().sum()
                            stats[9] += outside
                            gstats[groups[j] if groups else 0] += torch.stack([d.sum(), k3, cnt, outside])
                    loss = loss - (w * torch.minimum(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a)).sum()
                if not skipped:
                    (loss * scale).backward()
    if ROUTER_REPLAY:
        stats[4] += router_replay.STATS["rows"]
        stats[5] += router_replay.STATS["flipped"]
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    dist.all_reduce(gstats, op=dist.ReduceOp.SUM)
    dist.all_reduce(dmax, op=dist.ReduceOp.MAX)
    n = max(stats[2].item(), 1.0)
    g = gstats.tolist()
    halves = (lambda col: [row[col] / max(row[2], 1.0) for row in g]) if groups else (lambda col: None)
    return {"k1": stats[0].item() / n, "k3": stats[1].item() / n,
            "clip": stats[3].item() / n, "dmax": dmax.item(), "tokens": int(stats[2].item()),
            "r3_flips": stats[5].item() / max(stats[4].item(), 1.0) if ROUTER_REPLAY else None,
            "masked": stats[6].item() / n, "center": stats[7].item() / n, "gap": stats[8].item() / n,
            "outside": stats[9].item() / n,
            "entropy": stats[10].item() / max(stats[11].item(), 1.0) if ENTROPY else None,
            "k1_halves": halves(0), "k3_halves": halves(1), "outside_halves": halves(3),
            "tokens_halves": [int(row[2]) for row in g] if groups else None,
            # the tolerance gate (None with it off): its per-group view, how many sequences and
            # tokens it left out, the normaliser it trained with and whether it skipped the update
            "gate": gate, "gate_tau": tau if gate != "off" else None,
            "gate_stat": GATE_STAT if gate != "off" else None, "gate_drop": gate_info,
            "gate_seq_dropped": sum(drop) if gate != "off" else None,
            "gate_tokens_dropped": gone if gate != "off" else None,
            "gate_ntok": ntok if gate != "off" else None, "gate_skipped_update": skipped}


def grad_norm(model):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    return norm.full_tensor() if isinstance(norm, DTensor) else norm


def trainer_only(model, opt, names, device):
    """BYOT_TRAINER_ONLY=1: no Basilica at all. Full-length synthetic batches
    (random tokens, the real batch shape) measure step time and peak GPU
    memory, then one bf16 gather measures what a publish would cost."""
    import resource
    rank = dist.get_rank()
    g = torch.Generator().manual_seed(0)
    vocab = model.config.vocab_size
    for step in range(1, STEPS + 1):
        box = [None]
        if rank == 0:
            seqs, plens, lps, adv = [], [], [], []
            for _ in range(PROMPTS * N):
                plen, comp = 120, int(torch.randint(MAX_TOKENS // 2, MAX_TOKENS + 1, (1,), generator=g))
                seqs.append(torch.randint(0, vocab, (plen + comp,), generator=g).tolist())
                plens.append(plen)
                lps.append((-3 * torch.rand(comp, generator=g)).tolist())
                adv.append(float(torch.randn(1, generator=g)))
            box[0] = dict(seqs=seqs, plens=plens, sampler_lp=lps, adv=adv,
                          ntok=sum(len(s) - p for s, p in zip(seqs, plens)))
        dist.broadcast_object_list(box, src=0)
        batch = box[0]
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t = time.time()
        opt.zero_grad(set_to_none=True)
        # The gate's extra pass is timed (ppo), but random sampler logprobs would trip it every
        # step: an infinite threshold keeps the update.
        grpo_backward(model, batch, device, tau=math.inf if GATE != "off" else None)
        gnorm = grad_norm(model)
        if torch.isfinite(gnorm):
            opt.step()
        torch.cuda.synchronize()
        peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30], device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        say(f"step {step:3d} trainer-only: fwd+bwd+optimizer {time.time() - t:.0f}s, "
            f"grad-norm {gnorm.item():.3f}, peak GPU memory {peak.item():.1f} GiB (max over ranks), "
            f"{batch['ntok']} completion tokens")
    t = time.time()
    weights = gather_bf16(model, names)
    if rank == 0:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB on Linux
        say(f"step gather: {len(weights)} tensors, {sum(w.numel() for _, w in weights) * 2 / 1e9:.1f} GB bf16 "
            f"in {time.time() - t:.0f}s; rank 0 peak host RSS {rss:.0f} GiB")
    del weights


# ----------------------------------------------------------------- context probe

def code_files():
    """Python sources of the installed transformers package: real repository code, offline."""
    import transformers
    root = os.path.dirname(transformers.__file__)
    out = []
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.endswith(".py"):
                path = os.path.join(d, f)
                txt = open(path, encoding="utf-8", errors="replace").read()
                if 2_000 < len(txt) < 200_000:
                    out.append((os.path.relpath(path, os.path.dirname(root)), txt))
    return out


def code_prompt(tok, files, length, j):
    """Chat prompt token ids of about `length` tokens: whole files from a different starting
    point for each j, the last one cut to fit, then PROBE_ASK."""
    def ids(content):
        return tok(tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                           tokenize=False, enable_thinking=THINKING),
                   add_special_tokens=False)["input_ids"]
    budget = length - len(ids(PROBE_ASK)) - 2
    parts, used, i = [], 0, (j * 7919 + length) % len(files)
    while used < budget:
        path, txt = files[i % len(files)]
        block = tok(f"### {path}\n```python\n{txt}\n```\n\n", add_special_tokens=False)["input_ids"]
        block = block[:budget - used]
        parts.append(tok.decode(block))
        used += len(block)
        i += 1
    return ids("".join(parts) + "\n\n" + PROBE_ASK)


def probe_mismatch(model, batch, device):
    """Trainer logprob minus sampler logprob on every answer token of `batch` (no gradient):
    the same k1 / k3 / clip / gap / max|d| as the training mismatch line. Only the answer's
    logits are computed (logits_to_keep), so a 39K-token prompt costs no 39K x vocab tensor."""
    rank, world = dist.get_rank(), dist.get_world_size()
    seqs, plens, lps = batch["seqs"], batch["plens"], batch["sampler_lp"]
    mine = list(range(rank, len(seqs), world))
    stats = torch.zeros(5, device=device, dtype=torch.float64)  # sum d, sum k3, tokens, clip, sum |d|
    dmax = torch.zeros((), device=device, dtype=torch.float64)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for m in range(math.ceil(len(seqs) / world)):  # the same number of passes on every rank
            i = mine[m] if m < len(mine) else None
            seq, p = (seqs[i], plens[i]) if i is not None else ([0, 0], 1)
            ids = torch.tensor([seq], device=device)
            logits = model(input_ids=ids, logits_to_keep=len(seq) - p + 1).logits[0, :-1]
            if i is None:
                continue
            lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[0, p:, None]).squeeze(-1)
            old = torch.tensor(lps[i], device=device, dtype=torch.float32)
            if old.numel() != lp.numel():
                raise SystemExit(f"probe: {lp.numel()} answer tokens but {old.numel()} sampler logprobs")
            d = (lp - old)[torch.isfinite(old) & (old > -1e3)].double()
            if d.numel():
                stats += torch.stack([d.sum(), (torch.exp(d) - d - 1).sum(),
                                      torch.tensor(float(d.numel()), device=device, dtype=torch.float64),
                                      ((d.exp() < 1 - CLIP) | (d.exp() > 1 + CLIP)).sum().double(),
                                      d.abs().sum()])
                dmax = torch.maximum(dmax, d.abs().max())
    peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30], device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    dist.all_reduce(dmax, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    n = max(stats[2].item(), 1.0)
    return {"k1": stats[0].item() / n, "k3": stats[1].item() / n, "tokens": int(stats[2].item()),
            "clip": stats[3].item() / n, "gap": stats[4].item() / n, "dmax": dmax.item(),
            "peak_gib": peak.item()}


# ----------------------------------------------------------------- the loop

# ----------------------------------------------------------------- the tasks
# Each task: load() -> (train rows, eval rows), prompt(row) -> the user message,
# gold(row) -> the answer, reward(text, row) -> 0.0 / 1.0.

def gsm8k_reward(text, gold):
    """1 if the last '#### <number>' in the completion equals the answer."""
    found = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    try:
        return float(bool(found) and math.isclose(float(found[-1].replace(",", "")), float(gold)))
    except ValueError:
        return 0.0


def gsm8k_load():
    from datasets import load_dataset
    train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=SEED)
    test = load_dataset("openai/gsm8k", "main", split="test")
    return train, test.select(range(min(EVAL_PROMPTS, len(test))))


def gsm8k_gold(row):
    return row["answer"].split("####")[-1].strip().replace(",", "")


def length_stats(out, texts=None):
    """Completion length, the share cut off at MAX_TOKENS (finish_reason
    "length"), and with `texts` the share with no <answer> tag: a policy
    that grows more verbose loses reward to truncation, not to wrong maths."""
    lens = [len(ids) for ids in out.token_ids] or [0]
    cut = sum(1 for r in out.finish_reasons if r == "length") / max(1, len(out.finish_reasons))
    msg = f"mean {statistics.fmean(lens):.0f} tokens, max {max(lens)}, {cut:.0%} cut at {MAX_TOKENS}"
    if texts is not None and TASK_NAME == "countdown":
        no_tag = sum(1 for t in texts if "<answer>" not in t) / max(1, len(texts))
        msg += f", {no_tag:.0%} without <answer>"
    if texts is not None and TASK_NAME == "dapo":
        none = sum(1 for t in texts if dapo_answer(t) is None) / max(1, len(texts))
        msg += f", {none:.0%} without a final answer"
    return msg


def countdown_reward(text, nums, target):
    """1 if the last <answer>...</answer> is an arithmetic expression that uses
    each of `nums` exactly once and evaluates to `target`. The expression may
    only contain digits, + - * / ( ) . and whitespace (no names, no '**'), so
    eval() cannot reach anything but integer arithmetic on the given numbers."""
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if not m:
        return 0.0
    eq = " ".join(m[-1].split("=")[0].split())  # one line: eval() rejects bare newlines
    if not eq or len(eq) > 100 or "**" in eq or not re.fullmatch(r"[\d+\-*/().\s]+", eq):
        return 0.0
    if sorted(int(x) for x in re.findall(r"\d+", eq)) != sorted(nums):
        return 0.0
    try:
        v = eval(eq, {"__builtins__": {}}, {})  # noqa: S307 (input restricted above)
        return float(abs(v - target) < 1e-5)
    except Exception:  # noqa: BLE001 (ZeroDivisionError, OverflowError, SyntaxError, ...)
        return 0.0


def countdown_load():
    """Single train split: the LAST EVAL_PROMPTS rows are the fixed eval set,
    the rest (shuffled, seed 0) is the training stream."""
    from datasets import load_dataset
    ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    cut = len(ds) - EVAL_PROMPTS
    return ds.select(range(cut)).shuffle(seed=SEED), ds.select(range(cut, len(ds)))


def dapo_answer(text):
    """The final answer: the last 'Answer: ...' (else the last \\boxed{...}) after the thinking.
    An answer cut off inside its thinking has none."""
    if "<think>" in text and "</think>" not in text:
        return None
    text = text.split("</think>")[-1]
    found = re.findall(r"Answer:\s*(.+)", text) or re.findall(r"\\boxed\{([^{}]*)\}", text)
    return found[-1] if found else None


def dapo_norm(a):
    a = a.strip().strip("$").strip()
    m = re.fullmatch(r"\\boxed\{(.*)\}", a)
    a = (m.group(1) if m else a).strip().rstrip(".").replace(",", "").replace(" ", "")
    return a


def dapo_reward(text, gold):
    """1 if the final answer equals the (integer) ground truth."""
    a = dapo_answer(text)
    if a is None:
        return 0.0
    a, g = dapo_norm(a), dapo_norm(str(gold))
    try:
        return float(a == g or math.isclose(float(a), float(g)))
    except ValueError:
        return 0.0


def dapo_load():
    """DAPO-Math-17k: 1.79M rows, each problem repeated ~100 times; keep the first copy of each.
    The LAST EVAL_PROMPTS problems are the fixed eval set, the rest (shuffled) the training stream."""
    from datasets import load_dataset
    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    seen, keep = set(), []
    for i, info in enumerate(ds["extra_info"]):
        if info["index"] not in seen:
            seen.add(info["index"])
            keep.append(i)
    ds = ds.select(keep)
    cut = len(ds) - EVAL_PROMPTS
    return ds.select(range(cut)).shuffle(seed=SEED), ds.select(range(cut, len(ds)))


# AIME (GPU_DAY_AIME): rows in DAPO-Math-17k's shape, so the dapo prompt and reward apply as is.
#   BytedTsinghua-SIA/AIME-2024  split train, 960 rows = the 30 problems x 32 copies; prompt[0].content
#                                is already the DAPO prompt; reward_model.ground_truth; extra_info.index
#                                (0-29) names the problem
#   MathArena/aime_2025          split train, 30 rows: problem_idx (1-30), problem, answer (int)
DAPO_ASK = ("Solve the following math problem step by step. The last line of your response should be of the "
            "form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{}\n\n"
            "Remember to put your answer on its own line after \"Answer:\".")


def aime24_rows(records):
    """The first copy of each AIME 2024 problem, in problem order."""
    first = {}
    for r in records:
        first.setdefault(r["extra_info"]["index"], r)
    return [dict(prompt=[{"role": "user", "content": r["prompt"][0]["content"]}],
                 reward_model={"ground_truth": str(r["reward_model"]["ground_truth"])})
            for _, r in sorted(first.items())]


def aime25_rows(records):
    """AIME 2025 problems wrapped in the DAPO prompt, in problem order."""
    return [dict(prompt=[{"role": "user", "content": DAPO_ASK.format(r["problem"])}],
                 reward_model={"ground_truth": str(r["answer"])})
            for r in sorted(records, key=lambda r: r["problem_idx"])]


def aime_load():
    """{"aime24": rows, "aime25": rows}. load_dataset caches to the box's HF cache, like DAPO's data."""
    from datasets import load_dataset
    return {"aime24": aime24_rows(load_dataset("BytedTsinghua-SIA/AIME-2024", split="train")),
            "aime25": aime25_rows(load_dataset("MathArena/aime_2025", split="train"))}


def sampling(temperature):
    """The sampling fields of a generate call (GPU_DAY_NEUTRAL_SAMPLING): the full distribution
    at `temperature` (0: greedy), whatever the checkpoint's generation_config says."""
    if not NEUTRAL_SAMPLING:
        return {"temperature": temperature}
    return {"temperature": temperature, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}


def overlong_penalty(length, cap, cache):
    """DAPO's soft overlong punishment: 0 up to cap - cache tokens, then down linearly to -1 at the cap."""
    start = cap - cache
    if length <= start:
        return 0.0
    return (start - length) / cache if length <= cap else -1.0


def group_advantages(rewards, lengths, truncated, n=N, mode=None, cap=None, cache=None):
    """GRPO advantages, one group per n consecutive samples, with the overlong handling `mode`
    (default OVERLONG). Returns (advantages, kept, shaped rewards): `kept` says which samples
    count in the token normaliser. mask: a truncated sample gets advantage 0 and is left out
    of its group's mean and std; a group with fewer than two kept samples, or with equal
    rewards, gets advantage 0 throughout (never NaN). soft: the rewards are shaped first."""
    mode = mode or OVERLONG
    cap = MAX_TOKENS if cap is None else cap
    cache = OVERLONG_CACHE if cache is None else cache
    shaped = ([r + overlong_penalty(n_tok, cap, cache) for r, n_tok in zip(rewards, lengths)]
              if mode == "soft" else list(rewards))
    kept = [not t for t in truncated] if mode == "mask" else [True] * len(rewards)
    adv = []
    for g in range(0, len(rewards), n):
        members = range(g, min(g + n, len(rewards)))
        group = [shaped[i] for i in members if kept[i]]
        mean = statistics.fmean(group) if group else 0.0
        std = statistics.pstdev(group) if len(group) > 1 else 0.0
        adv += [(shaped[i] - mean) / (std + 1e-4) if std and kept[i] else 0.0 for i in members]
    return adv, kept, shaped


def cut_and_length(token_ids, finish_reasons):
    """The share of answers cut at the cap (finish_reason "length") and the mean answer length."""
    lens = [len(x) for x in token_ids]
    cut = sum(1 for r in finish_reasons if r == "length") / max(1, len(finish_reasons))
    return cut, (statistics.fmean(lens) if lens else 0.0)


def eval_session_keys(quants):
    """Which sessions evaluate, given each session key's quantization: on a fleet that mixes
    BF16 and FP8 only the BF16 ones (an FP8 half would confound the accuracy), else all."""
    if len(set(quants.values())) > 1:
        return [k for k, q in quants.items() if q == "bf16"]
    return list(quants)


TASKS = {
    "gsm8k": dict(
        load=gsm8k_load,
        prompt=lambda row: row["question"] + ASK,
        gold=gsm8k_gold,
        reward=lambda text, row: gsm8k_reward(text, gsm8k_gold(row))),
    "countdown": dict(
        load=countdown_load,
        prompt=lambda row: (f"Using the numbers {list(row['nums'])}, create an equation that equals "
                            f"{row['target']}. You can use + - * / and each number exactly once. "
                            "Show your work, then give only the equation inside <answer></answer>."),
        gold=lambda row: row["target"],
        reward=lambda text, row: countdown_reward(text, list(row["nums"]), row["target"])),
    "dapo": dict(
        load=dapo_load,
        prompt=lambda row: row["prompt"][0]["content"],  # asks for a last line 'Answer: ...'
        gold=lambda row: row["reward_model"]["ground_truth"],
        reward=lambda text, row: dapo_reward(text, row["reward_model"]["ground_truth"])),
}
if TASK_NAME not in TASKS:
    raise SystemExit(f"BYOT_TASK={TASK_NAME!r}: expected one of {', '.join(TASKS)}")
TASK = TASKS[TASK_NAME]


# Transient control-plane, gateway, and transport errors that are safe to retry.
# The SDK retries reads on 502/503/504 and transport errors for up to 2 minutes;
# this broader retry pattern also covers transient 403/429/500 gateway responses,
# temporary backend unavailability, and optimistic-concurrency conflicts on publish.
_TRANSIENT = re.compile(
    r"HTTP (403|429|50[0234])\b|status 50[0234]\b|ServiceUnavailable"
    r"|Service temporarily unavailable|Unauthorized|Internal server error"
    r"|client error \((SendRequest|Connect)\)|error sending request|unreachable"
    r"|Connection (reset|refused|closed|aborted)|Request timeout|operation timed out"
    # Optimistic-concurrency conflict on revision publish: nothing was recorded, so retrying is safe.
    r"|concurrent publish detected", re.IGNORECASE)


def transient(e):
    return isinstance(e, (ConnectionError, TimeoutError)) or bool(_TRANSIENT.search(f"{type(e).__name__}: {e}"))


def control(what, fn, budget=None, stop=None, retry=None):
    """fn(), retrying a transient failure with backoff (5 s doubling to 60 s) for up to `budget`
    seconds (default CONTROL_RETRY_S); anything else, or the last failure once the budget is spent,
    is raised unchanged. Only for calls that are safe to repeat. The budget counts one outage, from
    the end of its first failing call: what that call ran before it failed (a 61 GB anchor wait) is
    not counted, so a long wait that then hits an outage still gets all of it. Only a call that
    returns ends the outage; every retry counts in full, the SDK client's own retries inside it
    included, so one outage costs at most the budget plus one call after its first failure. `stop()` true
    (the tripwire fired, or the run is stopping) raises the failure at once: the run is being torn
    down, not retried. `retry(e)` true retries a failure that is not transient (a pinned request's
    409 from a replica still catching up, stale_older); a RevisionRejected is never retried."""
    budget = CONTROL_RETRY_S if budget is None else budget
    t0, attempt = None, 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 (re-raised unless transient)
            if t0 is None:
                t0 = time.time()
            left = budget - (time.time() - t0)
            # A refused revision is final whatever its detail says (a shim's "HTTP 503" would
            # otherwise read as transient and repeat the wait for the whole budget). By name: PyPI's
            # 0.36.4 has no RevisionRejected class to import.
            final = type(e).__name__ == "RevisionRejected"
            again = transient(e) or (retry is not None and retry(e))
            if final or not again or left <= 0 or (stop is not None and stop()):
                raise
            attempt += 1
            wait = min(60.0, 5.0 * 2 ** min(attempt - 1, 4), left)
            print(f"note: {what} failed ({type(e).__name__}: {str(e)[:120]!r}); retry {attempt} in "
                  f"{wait:.0f}s, {left / 60:.1f} min of the {budget / 60:.0f} min budget left", flush=True)
            time.sleep(wait)


def delete_quietly(what, fn):
    """A cleanup delete through control(): True once it is gone (or never existed), False if it
    may still be up. Never raises, so one failed delete does not keep the next resource alive."""
    try:
        control(what, fn)
        return True
    except Exception as e:  # noqa: BLE001
        if re.search(r"not found|404", str(e), re.I):
            return True
        print(f"{what} failed: {e}", flush=True)
        return False


def wait_revision(handle, rev, uids, timeout, stop=None):
    """handle.wait_until_active(rev) through control(), on each session of `uids` in turn (one: no
    session=). One deadline, `timeout` from now, covers every session and every retry: a retry after an
    outage gets what is left of it, not a fresh timeout, and a wait past it raises (not transient), so
    the whole wait ends within `timeout` plus one status read."""
    end = time.time() + timeout

    def until_active(uid=None):
        left = end - time.time()
        if left <= 0:
            raise RuntimeError(f"revision {rev!r} did not activate within {timeout:.0f}s (retries included)")
        return handle.wait_until_active(rev, timeout=left, **({"session": uid} if uid else {}))

    if len(uids) == 1:
        control(f"wait for {rev}", until_active, stop=stop)
        return
    for uid in uids:
        control(f"wait for {rev} on {uid[:8]}", lambda uid=uid: until_active(uid), stop=stop)


class WaitProgress:
    """While a wait for `rev` runs (a with block), log one line every every_s seconds: how long it
    has waited out of `timeout`, and describe() (best effort: a failing read is reported, never raised).
    every_s 0: nothing. A daemon thread, so a wait that ends early or raises leaves nothing behind."""

    def __init__(self, rev, timeout, describe, every_s=None, clock=time.time, out=None):
        self.rev, self.timeout, self.describe = rev, timeout, describe
        self.every_s = WAIT_PROGRESS_S if every_s is None else every_s
        self.clock, self.out = clock, out or (lambda s: print(s, flush=True))
        self.done, self.lines = threading.Event(), 0

    def line(self):
        try:
            what = self.describe()
        except Exception as e:  # noqa: BLE001 (progress is informational)
            what = f"status read failed: {type(e).__name__}: {str(e)[:120]}"
        self.lines += 1
        self.out(f"wait for {self.rev}: {(self.clock() - self.t0) / 60:.0f} min of {self.timeout / 60:.0f}; {what}")

    def __enter__(self):
        self.t0 = self.clock()
        if self.every_s > 0:
            def run():
                while not self.done.wait(self.every_s):
                    self.line()
            threading.Thread(target=run, name=f"wait-progress-{self.rev}", daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        return False


def deadline_cut(step, now, t0=None, deadline_s=None, step_s=None, end_s=None):
    """Return None, or a dict explaining why step `step` must be the run's last. Checked at the top of the
    step, so it looks one step ahead: the run goes on only while step `step`, one more step and the end (final
    eval, AIME, uploads, deletes) still fit before the deadline, i.e. while 2 x step_s + end_s remain. Then the
    step the cut falls on still fits with the end (the previous check left at least that), and no step is
    started that would push the end past the deadline. deadline_s 0: never."""
    t0 = RUN_T0 if t0 is None else t0
    deadline_s = RUN_DEADLINE_S if deadline_s is None else deadline_s
    step_s = RUN_STEP_S if step_s is None else step_s
    end_s = RUN_END_S if end_s is None else end_s
    if not deadline_s:
        return None
    left, need = t0 + deadline_s - now, 2 * step_s + end_s
    if left >= need:
        return None
    return dict(stop_reason="deadline", deadline=True, step=step, left_s=round(left, 1), need_s=need,
                deadline_s=deadline_s, step_s=step_s, end_s=end_s, elapsed_s=round(now - t0, 1))


def rank0_call(fn, rank, broadcast, limit_s=None, beat_s=None, on_stop=None, what="rank 0", clock=time.time):
    """Run fn on rank 0 and hand every rank ("ok", result) or ("err", reason), through `broadcast` (a
    broadcast_object_list from rank 0). fn runs in a daemon thread; until it ends, rank 0 broadcasts
    ("beat", seconds) every beat_s (RANK0_BEAT_S), so no rank waits in one broadcast longer than that,
    whatever fn waits for. Past limit_s (None: no limit), rank 0 calls on_stop() (the run's stop event:
    fn's retries end) and broadcasts an error at once without waiting for fn. On KeyboardInterrupt
    (SIGINT under torchrun hits all ranks), rank 0 calls on_stop() and re-raises immediately without
    calling broadcast so finally cleanup executes instead of hanging in Gloo. Other ranks loop until
    they get the result."""
    beat_s = RANK0_BEAT_S if beat_s is None else beat_s
    if rank != 0:
        while True:
            box = [None]
            broadcast(box)
            if box[0][0] != "beat":
                return box[0]
    done, out, t0 = threading.Event(), [None], clock()

    def run():
        try:
            out[0] = ("ok", fn())
        except BaseException as e:  # noqa: BLE001 (handed to every rank)
            out[0] = ("err", f"{type(e).__name__}: {e}")
        finally:
            done.set()

    threading.Thread(target=run, name="rank0-call", daemon=True).start()
    while True:
        left = None if limit_s is None else t0 + limit_s - clock()
        try:
            done.wait(beat_s if left is None else max(0.0, min(beat_s, left)))
        except KeyboardInterrupt:
            if on_stop is not None:
                on_stop()
            raise
        if done.is_set():
            box = [out[0]]
        elif limit_s is not None and clock() - t0 >= limit_s:
            why = (f"RankZeroLimit: {what} still running after {clock() - t0:.0f}s (limit {limit_s:.0f}s); "
                   "stopping every rank")
            if on_stop is not None:
                on_stop()
            box = [("err", why)]
        else:
            broadcast([("beat", clock() - t0)])
            continue
        broadcast(box)
        return box[0]


_TRIP_POSITIVE = "direct fetch: presigned URL issued; fetching from the bucket"
_TRIP_FALLBACK = (
    "direct fetch unavailable; using the relay",
    "direct fetch: the relay does not list this artifact yet; using the relay",
    "direct fetch: bucket host refused; using the relay",
    "direct fetch latched to the relay for the rest of this fetch",
)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_URL = re.compile(r"https?://\S+")  # a presigned URL is a credential: never print one


def log_messages(raw):
    """The messages of a deployment-logs answer (SSE `data: {"message": ...}` lines), ANSI codes
    stripped. Anything else in the answer (an error body, a blank line) is skipped."""
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        try:
            msg = json.loads(line[6:]).get("message")
        except (ValueError, AttributeError):
            continue
        if isinstance(msg, str):
            yield _ANSI.sub("", msg)


def classify(message, rev):
    """'pos', 'fb' or None for one consumer message about revision `rev` (only lines that
    carry `revision=<rev>` as a whole field count)."""
    if not re.search(rf"\brevision={re.escape(rev)}(?=\s|$)", message):
        return None
    if _TRIP_POSITIVE in message:
        return "pos"
    if any(f in message for f in _TRIP_FALLBACK):
        return "fb"
    return None


class DirectFetchTripwire:
    """Direct-fetch verification for one anchor `rev`. `read_logs(uid)` returns a session's
    raw log answer or raises; `poll()` returns why the run must stop, or None."""

    def __init__(self, read_logs, uids, rev, deadline_s=None, clock=time.monotonic):
        self.read_logs, self.uids, self.rev, self.clock = read_logs, list(uids), rev, clock
        self.deadline_s = DIRECT_DEADLINE_S if deadline_s is None else deadline_s
        self.t0 = clock()
        self.evidence = {u: False for u in self.uids}
        self.last_read = {u: self.t0 for u in self.uids}

    def poll(self):
        now = self.clock()
        for uid in self.uids:
            try:
                raw = self.read_logs(uid)
            except Exception as e:  # noqa: BLE001 (unreadable is no evidence, not an error)
                print(f"note: tripwire could not read {uid[:8]}'s log ({type(e).__name__})", flush=True)
                if now - self.last_read[uid] >= self.deadline_s:
                    return f"session {uid[:8]}: logs unreadable for {now - self.last_read[uid]:.0f}s"
                continue
            self.last_read[uid] = now
            for msg in log_messages(raw):
                kind = classify(msg, self.rev)
                if kind == "fb":
                    # Put `reason=` first so it survives truncation after a long artifact URI.
                    why = re.search(r"\breason=(.*)$", msg.strip())
                    head = f"reason={why.group(1)[:300]} | " if why else ""
                    return f"session {uid[:8]}: {_URL.sub('<url>', head + msg.strip())[:1200]}"
                if kind == "pos":
                    self.evidence[uid] = True
        missing = [u[:8] for u in self.uids if not self.evidence[u]]
        if missing and now - self.t0 >= self.deadline_s:
            return (f"no evidence of direct fetch of {self.rev} from session(s) {', '.join(missing)} "
                    f"within {self.deadline_s:.0f}s")
        return None


def watch_anchor(tripwire, wait, abort, poll_s=TRIPWIRE_POLL_S):
    """Run `wait(stop)` (the wait for the anchor to go Active) in a thread and poll `tripwire`
    every `poll_s` until it returns. On a trip, call `abort(reason)` (delete the sessions
    and the policy) and raise SystemExit with the reason without waiting for the wait: it polls
    the revision and ends only once the policy is gone, so a failed policy delete would hold the
    run for the wait's whole timeout. `stop()` turns true at the trip, so the wait retries no more."""
    import threading
    tripped, failed = [], []

    def run():
        try:
            wait(lambda: bool(tripped))
        except BaseException as e:  # noqa: BLE001 (re-raised in the caller's thread)
            failed.append(e)

    thread = threading.Thread(target=run, name="anchor-wait", daemon=True)
    thread.start()
    while thread.is_alive():
        reason = tripwire.poll()
        if reason:
            tripped.append(reason)
            print(f"direct-fetch tripwire: {reason}; stopping the run", flush=True)
            abort(reason)
            raise SystemExit(f"direct-fetch tripwire: {reason}")
        thread.join(poll_s)
    if failed:
        raise failed[0]


# The consumer's 409 for a pinned request: 'revision "step-0004" is not what
# this session serves (serving: step-0003) ...', or (serving: <base model>) on a replica that loaded nothing.
_STALE_SERVING = re.compile(r"\(serving: (?:step-(\d+)|<base model>)\)")


def stale_older(e, want):
    """A pinned request (`want`, "step-NNNN") refused with 409 StaleRevision by a replica that serves an
    OLDER revision or the base model: a replica still loading `want`, or a replacement pod replaying
    toward it. That clears on its own, so it is retried. A 409 naming a newer revision
    means a revision ordering error and is not retried; neither is a 409 whose text does not parse."""
    is_409 = "StaleRevision" in type(e).__name__ + str(e) or "409" in str(e)
    if want is None or not is_409:
        return False
    m, w = _STALE_SERVING.search(str(e)), re.fullmatch(r"step-(\d+)", str(want))
    if m is None or w is None:
        return False
    return m.group(1) is None or int(m.group(1)) < int(w.group(1))


class RunStopping(Exception):
    """A session request not sent because the run is stopping (the finally set the stop event)."""


class GroupDeadline(Exception):
    """An external group's sampling passed its batch deadline (EXT_GEN_DEADLINE_S):
    the group sits the batch out, and none of its requests is sent or retried after the deadline."""


_GROUP_DEADLINE = threading.local()  # .t: the batch deadline (time.time()) of an external group's request thread


def past_group_deadline():
    t = getattr(_GROUP_DEADLINE, "t", None)
    return t is not None and time.time() >= t


def harden_generate(session, label, stop=None):
    """Route every session.generate call through control(): sampling is safe to repeat. A pinned
    request (revision=) refused because its replica still serves an older revision is retried too
    (every request is pinned, with the pipeline and without). `stop()` true: no new request is
    sent and none is retried, so a torn-down run is not retried for CONTROL_RETRY_S against deleted
    sessions. The same holds past the batch deadline of an external group's request
    thread (generate_groups)."""
    gen = session.generate

    def generate(*a, **kw):
        if stop is not None and stop():
            raise RunStopping(f"{label}: the run is stopping; request not sent")
        want = kw.get("revision")

        def once():
            if past_group_deadline():
                raise GroupDeadline(f"{label}: the group's batch deadline passed; request not sent")
            return gen(*a, **kw)

        return control(f"{label} sampling request", once,
                       stop=lambda: (stop is not None and stop()) or past_group_deadline(),
                       retry=lambda e: stale_older(e, want))

    session.generate = generate
    return session


def publish_retrying(session, rl, policy, weights, rev):
    """session.publish(weights, rev) through control(). A failed publish leaves the handle as it was
    and deletes what it uploaded, so it is repeated only after the platform confirms it has no
    `rev`: a revision recorded by the failed attempt points at an object that is gone."""
    tried = [False]

    def once():
        if tried[0]:
            try:
                rl.get_revision(policy, rev)
            except KeyError:  # the SDK's not-found
                pass
            else:
                raise SystemExit(f"{rev}: the platform recorded the revision although its publish failed; "
                                 f"its artifact was cleaned up, so the run stops here")
        tried[0] = True
        return session.publish(weights, revision=rev)

    return control(f"publish {rev}", once)


# ----------------------------------------------------------------- sampler groups

def split_bounds(n_prompts, n_groups):
    """Prompt boundaries of the groups: group g samples prompts [b[g], b[g + 1]). The same for every step
    and every arm with the same number of groups; with two groups it is the half split the trainer always
    had ([0, n // 2, n])."""
    return [n_prompts * i // n_groups for i in range(n_groups + 1)]


class RegisterTap:
    """The body of every revision the publisher registered (revision, parentRevision, artifact uri and
    sha256, expectedStateDigest), by revision: the manifest an external sampler loads. Wraps
    type(handle)._register like _PublishTimes and the pipeline hold; records only a register that
    returned (a failed one registered nothing)."""

    def __init__(self):
        self.by_rev, self.order = {}, []
        self.lock = threading.Lock()

    def install(self, handle):
        cls = type(handle)
        orig = getattr(cls, "_register", None)
        if not callable(orig):
            raise SystemExit(f"external sampler groups: {cls.__name__} has no _register to read the manifest from "
                             "(SDK drift)")
        if getattr(orig, "_register_tap", None) is self:
            return
        tap = self

        def _register(h, revision, parent, uri, sha256, state_digest, *a, **kw):
            resp = orig(h, revision, parent, uri, sha256, state_digest, *a, **kw)
            tap.record(revision, parent, uri, sha256, state_digest)
            return resp

        _register._register_tap = self
        cls._register = _register

    def record(self, revision, parent, uri, sha256, state_digest):
        body = {"revision": revision, "artifact": {"uri": uri, "sha256": sha256},
                "expectedStateDigest": state_digest}
        if parent is not None:
            body["parentRevision"] = parent
        with self.lock:
            if revision not in self.by_rev:
                self.order.append(revision)
            self.by_rev[revision] = body

    def manifest(self, rev, policy=None):
        """The manifest for /load, in the operator's RevisionManifestFile format (what a session's consumer
        loads, and what the sampler daemon validates): policy, targetRevision, its expectedStateDigest, and
        `chain`, every registered revision from the newest chain root (an anchor or a step-0 base descriptor:
        a register without a parent) up to rev, each {revision, parentRevision (not on the root),
        artifactUri, sha256, expectedStateDigest}. A daemon that missed a load replays from wherever it is."""
        with self.lock:
            if rev not in self.by_rev:
                raise KeyError(f"{rev} was never registered by this trainer")
            chain = []
            for r in self.order[:self.order.index(rev) + 1]:
                body = self.by_rev[r]
                if body.get("parentRevision") is None:
                    chain = []
                entry = {"revision": body["revision"], "artifactUri": body["artifact"]["uri"],
                         "sha256": body["artifact"]["sha256"], "expectedStateDigest": body["expectedStateDigest"]}
                if body.get("parentRevision") is not None:
                    entry["parentRevision"] = body["parentRevision"]
                chain.append(entry)
        out = {"activation": "async", "targetRevision": rev, "expectedStateDigest": chain[-1]["expectedStateDigest"],
               "chain": chain}
        if policy is not None:
            out["policy"] = policy
        return out


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SshTunnel:
    """One SSH local forward 127.0.0.1:local_port -> the sampler box's 127.0.0.1:daemon_port, with a keeper
    thread that reopens it when the ssh process exits (backoff 2 s doubling to 60 s). `argv` (a function of
    the local port) is the command; the trainer's is ssh_tunnel_argv, a test passes a local forwarder."""

    def __init__(self, name, argv, local_port=None, clock=time.monotonic, sleep=time.sleep, backoff=2.0):
        import subprocess
        self.name, self.argv, self.clock, self.sleep, self.backoff0 = name, argv, clock, sleep, backoff
        self.local_port = local_port or free_port()
        self.proc, self.reconnects, self.stopped = None, 0, threading.Event()
        self.lock = threading.Lock()
        self._popen = subprocess.Popen
        self.keeper = None

    def _spawn(self):
        import subprocess
        import tempfile
        if getattr(self, "err", None) is not None:
            self.err.close()
        self.err = tempfile.TemporaryFile()  # ssh's stderr: a file, so a chatty ssh never blocks on a pipe
        self.proc = self._popen(self.argv(self.local_port), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=self.err)
        self.spawned = self.clock()

    def start(self):
        with self.lock:
            self._spawn()
        self.keeper = threading.Thread(target=self._keep, name=f"tunnel-{self.name}", daemon=True)
        self.keeper.start()
        return self

    def _keep(self):
        backoff = self.backoff0
        while not self.stopped.is_set():
            proc = self.proc
            try:
                rc = proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001 (TimeoutExpired: still up)
                if self.clock() - self.spawned > 60:  # a tunnel that held for a minute starts the backoff over
                    backoff = self.backoff0
                continue
            if self.stopped.is_set():
                return
            err = ""
            try:
                self.err.seek(0)  # (None after stop(): the except below)
                lines = self.err.read().decode(errors="replace").strip().splitlines()
                err = _URL.sub("<url>", lines[-1])[:200] if lines else ""
            except Exception:  # noqa: BLE001
                pass
            print(f"external {self.name}: tunnel exited ({rc}{': ' + err if err else ''}); reopening in "
                  f"{backoff:.0f}s", flush=True)
            if self.stopped.wait(backoff):
                return
            backoff = min(60.0, backoff * 2)
            with self.lock:
                if not self.stopped.is_set():
                    self._spawn()
                    self.reconnects += 1

    def reachable(self, timeout=2.0):
        import socket
        try:
            with socket.create_connection(("127.0.0.1", self.local_port), timeout=timeout):
                return True
        except OSError:
            return False

    def wait_up(self, timeout):
        t = self.clock()
        while not self.reachable():
            if self.clock() - t > timeout:
                return False
            self.sleep(0.5)
        return True

    def stop(self):
        self.stopped.set()
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    self.proc.kill()
            if getattr(self, "err", None) is not None:
                self.err.close()
                self.err = None


def ssh_tunnel_argv(spec, key_path, known_hosts):
    """The ssh command of one group's tunnel: no shell, no command, keep-alives, fail when the forward
    cannot bind. The key is the per-run key only (IdentitiesOnly), never an agent's."""
    target = spec["target"]
    if not isinstance(target, str) or not target or target.startswith("-"):
        raise ValueError(f"invalid SSH target {target!r}: must not be empty or start with '-'")
    strict = "yes" if known_hosts and os.path.exists(known_hosts) and os.path.getsize(known_hosts) else "accept-new"

    def argv(local_port):
        return ["ssh", "-N", "-i", key_path, "-p", str(spec["ssh_port"]),
                "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=20",
                "-o", f"StrictHostKeyChecking={strict}", "-o", f"UserKnownHostsFile={known_hosts}",
                "-L", f"127.0.0.1:{local_port}:127.0.0.1:{spec['daemon_port']}", "--", target]
    return argv


def install_ext_credentials(home=None, environ=None):
    """GPU_DAY_P1_EXT_SSH_KEY_B64 / _KNOWN_HOSTS_B64 -> files under ~/byot (0600), both variables removed
    from the environment (no child process inherits the key). Returns (key path, known_hosts path)."""
    from base64 import b64decode
    environ = os.environ if environ is None else environ
    home = os.path.expanduser("~/byot") if home is None else home
    os.makedirs(home, exist_ok=True)
    key_b64 = environ.pop("GPU_DAY_P1_EXT_SSH_KEY_B64", "")
    kh_b64 = environ.pop("GPU_DAY_P1_EXT_KNOWN_HOSTS_B64", "")
    if not key_b64:
        raise SystemExit("GPU_DAY_P1_EXTERNAL_GROUPS needs GPU_DAY_P1_EXT_SSH_KEY_B64 (the per-run key)")
    key, kh = os.path.join(home, "ext_ssh_key"), os.path.join(home, "ext_known_hosts")
    for path, data in ((key, b64decode(key_b64)), (kh, b64decode(kh_b64) if kh_b64 else b"")):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(path, 0o600)
    return key, kh


class DaemonError(RuntimeError):
    """An error answer of a sampler daemon: HTTP status, the error's type and message (the daemon's
    {"error": {"type", "message"}, "revision", "digest", "fault"}), and the revision it still serves."""

    def __init__(self, name, method, path, status, raw):
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        err = body.get("error") if isinstance(body.get("error"), dict) else {}
        self.status, self.kind = status, err.get("type") or err.get("code") or "unknown"
        self.message = err.get("message") or raw[:300].decode(errors="replace")
        self.serving, self.fault = body.get("revision"), body.get("fault")
        super().__init__(f"{name} {method} {path}: HTTP {status} {self.kind}: {self.message[:300]} (serving "
                         f"{self.serving or '<base model>'}{', faulted' if self.fault else ''})")


class ExternalSampler:
    """One external sampler group: its daemon reached at `base_url` (the tunnel's
    local end). generate() is the SDK's own session client (RlSessionClient, its request body and its
    GenerateResult parsing), posting to EXT_GENERATE_PATH. load() runs in this group's load thread, one
    revision at a time in publish order; wait_ack(rev, deadline) is what a batch pinned to rev waits on."""

    def __init__(self, name, base_url, token="", client_factory=None, clock=time.time, generate_timeout=None,
                 http_timeout=60.0):
        self.name, self.base, self.token, self.clock = name, base_url.rstrip("/"), token, clock
        self.http_timeout = http_timeout
        self.cond = threading.Condition()
        self.acked, self.acked_digest = None, None  # the newest revision the daemon confirmed with its digest
        self.status = {}  # rev -> "pending" | "acked" | "failed: ..."
        self.sent_at, self.load_s = {}, {}
        self.queue, self.thread, self.stopped = [], None, False
        self.engine, self.loads_failed = None, 0
        factory = client_factory or sdk_session_client
        self.client = factory(self.base, token or "none", generate_timeout)

    # -- HTTP to the daemon (state and load; generate goes through the SDK client)
    def _http(self, method, path, body=None, timeout=None):
        import urllib.error
        import urllib.request
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"content-type": "application/json",
                                              **({"authorization": f"Bearer {self.token}"} if self.token else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.http_timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise DaemonError(self.name, method, path, e.code, e.read()) from None

    def state(self, timeout=None):
        return self._http("GET", "/state", timeout=timeout)

    def wait_ready(self, timeout, poll_s=10.0, sleep=time.sleep, policy=None):
        """Wait for /state ready. A daemon pinned to another policy (an earlier run's, e.g. the smoke's)
        that does not allow a switch would refuse every /load of this run: stop here instead."""
        t, last = self.clock(), None
        while True:
            try:
                st = self.state(timeout=30)
                pinned = st.get("policy")
                if policy is not None and pinned not in (None, policy) and not st.get("allowPolicySwitch"):
                    raise SystemExit(f"external {self.name}: the daemon is pinned to policy {pinned!r}, this run "
                                     f"publishes {policy!r}; restart it with --allow-policy-switch or a fresh data dir")
                if st.get("ready"):
                    self.engine = st.get("engine")
                    return st
                last = f"not ready (revision {st.get('revision')})"
            except Exception as e:  # noqa: BLE001 (a daemon still starting, or the tunnel coming up)
                last = f"{type(e).__name__}: {str(e)[:200]}"
            if self.clock() - t > timeout:
                raise SystemExit(f"external {self.name}: not ready after {timeout / 60:.0f} min ({last})")
            sleep(poll_s)

    # -- loads
    def start(self):
        self.thread = threading.Thread(target=self._loads, name=f"load-{self.name}", daemon=True)
        self.thread.start()
        return self

    def submit_load(self, rev, manifest, deadline_s):
        """Queue POST /load for rev (returns at once). The load is sent when the ones before it finished."""
        with self.cond:
            self.status[rev] = "pending"
            self.sent_at[rev] = self.clock()
            self.queue.append((rev, manifest, deadline_s))
            self.cond.notify_all()

    def _loads(self):
        while True:
            with self.cond:
                while not self.queue and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                rev, manifest, deadline_s = self.queue.pop(0)
            t = self.clock()
            try:
                body = {"revision": rev, "manifest": manifest, "expectedStateDigest": manifest["expectedStateDigest"]}
                while True:
                    try:
                        out = self._http("POST", "/load", body, timeout=max(1.0, t + deadline_s - self.clock()))
                        break
                    except DaemonError as e:
                        # A load the trainer gave up on (its HTTP wait hit the deadline) still runs on the
                        # daemon; the next one waits for it inside this revision's deadline.
                        if e.kind != "LoadInProgress" or self.stopped or self.clock() + 5 > t + deadline_s:
                            raise
                        time.sleep(5)
                if out.get("revision") != rev:
                    raise RuntimeError(f"acked {out.get('revision')!r}, not {rev}")
                if out.get("digest") != manifest["expectedStateDigest"]:
                    raise RuntimeError(f"digest {str(out.get('digest'))[:40]} != expected "
                                       f"{manifest['expectedStateDigest'][:40]}")
                result = "acked"
            except Exception as e:  # noqa: BLE001 (the group sits out the batches pinned to rev)
                result = f"failed: {type(e).__name__}: {str(e)[:300]}"
            with self.cond:
                self.load_s[rev] = self.clock() - t
                self.status[rev] = result
                if result == "acked":
                    self.acked, self.acked_digest = rev, manifest["expectedStateDigest"]
                else:
                    self.loads_failed += 1
                self.cond.notify_all()
            print(f"external {self.name}: load {rev} {result} in {self.load_s[rev]:.0f}s", flush=True)

    def wait_ack(self, rev, deadline_s, stop=None):
        """True once the daemon acked rev; False when the load failed, was never sent, or no ack came within
        deadline_s of sending it. Never waits for anything but rev."""
        with self.cond:
            if rev not in self.status:
                return False
            end = self.sent_at[rev] + deadline_s
            while self.status[rev] == "pending":
                left = end - self.clock()
                if left <= 0 or (stop is not None and stop()):
                    return False
                self.cond.wait(min(left, 5.0))
            return self.status[rev] == "acked" and self.acked == rev

    def stop(self):
        with self.cond:
            self.stopped = True
            self.cond.notify_all()


def sdk_session_client(base_url, token, timeout=None):
    """The SDK's RlSessionClient pointed at an external daemon: the same request body and GenerateResult
    parsing as a session, the generate POST going to EXT_GENERATE_PATH instead of /v1/completions."""
    from basilica.session import RlSessionClient

    class ExternalSessionClient(RlSessionClient):
        def _post_json(self, path, body):
            return super()._post_json(EXT_GENERATE_PATH if path == "/v1/completions" else path, body)

    return ExternalSessionClient(base_url, token, **({"timeout": timeout} if timeout else {}))


def write_stop_marker(path, step, reason, clock=time.time):
    """Write a stop marker row to metrics.jsonl: {"kind": "stop", "step": N,
    "reason": R, "t": epoch}. R is "deadline" for a time-capped stop or "steps" for the planned end;
    no reward or gnorm fields (step-row readers skip rows with a kind)."""
    with open(path, "a") as f:
        f.write(json.dumps({"kind": "stop", "step": step, "reason": reason, "t": clock()}) + "\n")


def deadline_stop(step, why, metrics_path, clock=time.time):
    """Rank 0, inside the cut step's section (run_steps' on_deadline): the log line and the stop
    marker, written now so a run whose end then fails still reads as time-capped, not as a crash."""
    print(f"deadline: stopping after step {step} to finish eval before the wall ({why['left_s'] / 60:.0f} min left "
          f"of the run's {why['deadline_s'] / 3600:.2f} h; one more step and the end need up to "
          f"{why['need_s'] / 60:.0f} min); step {step} is the last of {STEPS}: publish, final eval, AIME, "
          "uploads and cleanup follow", flush=True)
    write_stop_marker(metrics_path, step, "deadline", clock)


class ExternalAnswerInvalid(ValueError):
    """An external group's answer is malformed or inconsistent (wrong revision, misaligned
    columns, a wrong number of choices, logprobs that do not match the tokens). generate_groups skips that
    group for the batch, as a request failure or the batch deadline does (counted in group/<name>/skipped);
    none of its answers is used. A BYOT session group's malformed answer still stops the run. Not transient
    (a ValueError whose text matches nothing in _TRANSIENT): never retried."""


def check_choice_revisions(out, want):
    """Every choice of an external answer is from `want`: the result's servedRevision and, when the daemon
    reports one per choice, each choice's own. ExternalAnswerInvalid otherwise (the group sits the batch out)."""
    seen = {out.served_revision}
    for c in (getattr(out, "raw", None) or {}).get("choices") or []:
        for k in ("servedRevision", "served_revision", "revision"):
            if c.get(k) is not None:
                seen.add(c[k])
    if seen != {want}:
        raise ExternalAnswerInvalid(f"external answer pinned to {want} but served by {sorted(map(str, seen))}")


def check_external_answer(out, want, prompts, n, required=()):
    """One external request's answer (`prompts` prompts, n choices each), checked before any of it
    is used: every choice from `want`, n x prompts choices, token_ids / logprobs / finish_reasons aligned per
    choice, each choice's logprobs one real number per sampled token (grpo_backward builds a tensor of them on
    every rank: a None or a short row would stop all ranks), and every column in `required` (an opt-in the
    request asked for) present for every choice. ExternalAnswerInvalid on the first problem."""
    check_choice_revisions(out, want)
    ids, lps, fins = (list(getattr(out, c, None) or []) for c in ("token_ids", "logprobs", "finish_reasons"))
    if len(ids) != prompts * n:
        raise ExternalAnswerInvalid(f"{len(ids)} choices for {prompts} prompts x {n}")
    if len(lps) != len(ids) or len(fins) != len(ids):
        raise ExternalAnswerInvalid(f"{len(ids)} choices but {len(lps)} logprobs rows and {len(fins)} finish reasons")
    for i, (t, lp) in enumerate(zip(ids, lps)):
        if t is None or lp is None or len(lp) != len(t):
            raise ExternalAnswerInvalid(f"choice {i}: {None if t is None else len(t)} tokens but "
                                        f"{None if lp is None else len(lp)} logprobs")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in lp):
            raise ExternalAnswerInvalid(f"choice {i}: a logprob that is not a number")
    for c in required:
        v = list(getattr(out, c, None) or [])
        if len(v) != len(ids):
            raise ExternalAnswerInvalid(f"{c}: {len(v)} rows for {len(ids)} choices (asked for)")


def group_metrics(fleet, group_of, rewards, mm, lag, skipped=None, extra=None, prev_skips=None):
    """Per sampler group, flat "group/<name>/<metric>" keys for one step row: rollouts, reward mean,
    training-batch k3 and k1 (the step's rollouts against the trainer's weights), the same-weights k3 and
    k1 (the same numbers when the batch has lag 0: batch 1 and the K3 sync batches; None otherwise),
    tokens, skipped (1/0) and skipped_total; `extra` adds per-group timings ({name: {metric: value}})."""
    out = {}
    skipped = skipped or {}
    for g in fleet:
        i, name = g["index"], g["name"]
        mine = [r for r, x in zip(rewards, group_of) if x == i]
        tokens = (mm.get("tokens_halves") or [0] * len(fleet))[i] if mm.get("tokens_halves") else 0
        k3 = mm["k3_halves"][i] if mm.get("k3_halves") and tokens else None
        k1 = mm["k1_halves"][i] if mm.get("k1_halves") and tokens else None
        skip = 1 if skipped.get(name) else 0
        total = (prev_skips or {}).get(name, 0) + skip
        if prev_skips is not None:
            prev_skips[name] = total
        out.update({f"group/{name}/rollouts": len(mine),
                    f"group/{name}/reward": statistics.fmean(mine) if mine else None,
                    f"group/{name}/k3": k3, f"group/{name}/k1": k1, f"group/{name}/tokens": tokens,
                    f"group/{name}/sw_k3": k3 if lag == 0 else None,
                    f"group/{name}/sw_k1": k1 if lag == 0 else None,
                    f"group/{name}/skipped": skip, f"group/{name}/skipped_total": total})
        if skip and isinstance(skipped.get(name), str):
            out[f"group/{name}/skip_reason"] = skipped[name][:300]
        for k, v in ((extra or {}).get(name) or {}).items():
            out[f"group/{name}/{k}"] = v
    return out


def combine_group_outputs(fleet, outs, n):
    """One generate-shaped result from per-group results (`outs[g]` None for a skipped group), in prompt
    order, with `group_of` per choice and each group's served revision. A group's choices are n per
    prompt, prompt-major, as the session returns them."""
    from types import SimpleNamespace
    cols = ("token_ids", "logprobs", "finish_reasons", "top_logprob_ids", "top_logprobs", "routed_experts")
    res = {c: [] for c in cols}
    group_of, served = [], []
    for g in fleet:
        parts = outs[g["index"]]
        if parts is None:
            served.append(None)
            continue
        revs = {p.served_revision for p in parts}
        if len(revs) > 1:
            print(f"note: group {g['name']}'s requests were served by {sorted(map(str, revs))}", flush=True)
        served.append(min(map(str, revs)) if revs else None)
        for p in parts:
            k = len(p.token_ids or [])
            for c in cols:
                v = list(getattr(p, c, None) or [])
                if c in ("token_ids", "logprobs", "finish_reasons") and len(v) != k:
                    raise SystemExit(f"group {g['name']}: {len(v)} {c} for {k} choices")
                res[c] += v
            group_of += [g["index"]] * k
    for c in ("top_logprob_ids", "top_logprobs", "routed_experts"):
        if res[c] and len(res[c]) != len(group_of):  # an opt-in column only some groups returned
            raise SystemExit(f"{c}: {len(res[c])} rows for {len(group_of)} choices (a group did not return it)")
    return SimpleNamespace(**res, group_of=group_of, served_groups=served,
                           served_revision=served[0], served2=served[1] if len(served) > 1 else None)


def external_gate(ext, src, deadline_s, stop=None):
    """Whether external group `ext` samples a batch pinned to `src`: its daemon acked src (waiting at most
    deadline_s from the /load) and its /state still serves src with that digest. Returns (ok, why, timing);
    a group that is not ok sits the batch out (never sampled at older weights)."""
    t = time.time()
    ok = ext.wait_ack(src, deadline_s, stop=stop)
    why = None if ok else f"no ack of {src}: {ext.status.get(src, 'load never sent')}"
    if ok:
        try:
            st = ext.state(timeout=30)
            if st.get("revision") != src or not st.get("ready") or st.get("digest") != ext.acked_digest:
                why = (f"/state says revision {st.get('revision')}, ready {st.get('ready')}, digest "
                       f"{'matches' if st.get('digest') == ext.acked_digest else 'differs'}")
        except Exception as e:  # noqa: BLE001 (the daemon or its tunnel is down: skip, never stale)
            why = f"/state failed: {type(e).__name__}: {str(e)[:200]}"
    return why is None, why, dict(ack_wait_s=time.time() - t, load_s=ext.load_s.get(src))


def daemon_futures(calls, n, deadline=None):
    """Run the zero-argument `calls` at most n at a time, in order, on daemon threads; a Future each. For a
    sampler group's requests: one left running when its group failed or passed its deadline never holds
    the interpreter's exit (a ThreadPoolExecutor's workers do). A cancelled future's call never starts.
    Each thread carries `deadline` (None: none) as its batch deadline (past_group_deadline)."""
    import concurrent.futures as cf
    futs = [cf.Future() for _ in calls]
    todo, lock = list(zip(futs, calls)), threading.Lock()

    def worker():
        _GROUP_DEADLINE.t = deadline
        while True:
            with lock:
                if not todo:
                    return
                f, fn = todo.pop(0)
            if not f.set_running_or_notify_cancel():
                continue
            try:
                f.set_result(fn())
            except BaseException as e:  # noqa: BLE001 (raised by group_results)
                f.set_exception(e)

    for i in range(min(max(1, n), len(calls))):
        threading.Thread(target=worker, name=f"group-gen-{i}", daemon=True).start()
    return futs


def group_results(futs, until=None):
    """The results of a group's futures in order once all are done. Its first failure is raised as soon
    as it happens, GroupDeadline when time.time() reaches `until` (None: never) first; either way the
    calls not started yet are cancelled (the ones running are left behind)."""
    import concurrent.futures as cf
    try:
        timeout = None if until is None else max(0.0, until - time.time())
        done, pending = cf.wait(futs, timeout=timeout, return_when=cf.FIRST_EXCEPTION)
        for f in futs:
            if f in done and f.exception() is not None:
                raise f.exception()
        if pending:
            raise GroupDeadline(f"{len(pending)} of {len(futs)} requests still running after "
                                f"{EXT_GEN_DEADLINE_S:.0f}s")
        return [f.result() for f in futs]
    finally:
        for f in futs:
            f.cancel()


def generate_groups(fleet, clients, exts, prompts, src, split, stop=None, **kw):
    """EXTENDED training sampling, every request pinned to `src`: group g samples prompts
    split_bounds[g]..[g + 1] (`split` requests in flight per group, one per prompt; 0: one request per
    group) through clients[g["key"]] (a session client, or an external group's SDK client). An external
    group samples only when external_gate passes (EXT_LOAD_DEADLINE_S after its /load,
    EXT_ANCHOR_DEADLINE_S for step-0000); otherwise it is skipped and its prompts are not sampled. It is
    also skipped when a request fails after its retries or when it is still sampling EXT_GEN_DEADLINE_S
    after the requests went out: its requests stop retrying at that deadline, and
    whatever they return later is never used. A session group's failure is raised as soon as it happens
    (its other requests are left to the stop event), so rank 0 never waits for them.
    Returns combine_group_outputs' result plus `skipped` {name: why} and `group_timing`."""
    bounds = split_bounds(len(prompts), len(fleet))
    skipped, timing, outs, live = {}, {}, [None] * len(fleet), []
    for g in fleet:
        if g["kind"] == "external":
            deadline = EXT_ANCHOR_DEADLINE_S if src == rev_name(0) else EXT_LOAD_DEADLINE_S
            ok, why, timing[g["name"]] = external_gate(exts[g["name"]], src, deadline, stop)
            if not ok:
                skipped[g["name"]] = why
                print(f"external {g['name']}: skipped for this batch ({why})", flush=True)
                continue
        live.append(g)
    t0, ends, lock = time.time(), {}, threading.Lock()
    until = t0 + EXT_GEN_DEADLINE_S  # every external group's sampling ends by then
    # The opt-in columns this batch asked for: an external answer without them is malformed.
    required = ((("top_logprob_ids", "top_logprobs") if kw.get("top_logprobs") else ())
                + (("routed_experts",) if kw.get("return_routed_experts") else ()))

    def one(g, xs):
        extra = {"return_serving_info": True} if g["kind"] == "external" else {}
        out = clients[g["key"]].generate(token_ids=xs, revision=src, **kw, **extra)
        if g["kind"] == "external":  # a malformed answer skips the group (ExternalAnswerInvalid)
            check_external_answer(out, src, len(xs), kw.get("n", 1), required)
            for c in ("top_logprob_ids", "top_logprobs", "routed_experts"):
                if c not in required and getattr(out, c, None):  # not asked for: never reaches combine's check
                    setattr(out, c, [])
        with lock:
            ends[g["index"]] = max(ends.get(g["index"], 0.0), time.time())
        return out

    futs = {}
    try:
        for g in live:
            mine = prompts[bounds[g["index"]]:bounds[g["index"] + 1]]
            chunks = [[x] for x in mine] if split else [mine]
            futs[g["index"]] = daemon_futures([lambda g=g, c=c: one(g, c) for c in chunks], split or 1,
                                              until if g["kind"] == "external" else None)
        for g in live:
            try:
                outs[g["index"]] = group_results(futs[g["index"]], until if g["kind"] == "external" else None)
            except Exception as e:  # noqa: BLE001 (an external group's failure after its retries, its deadline or a malformed answer: skip it)
                if g["kind"] != "external" or isinstance(e, RunStopping):
                    raise
                outs[g["index"]] = None  # none of its answers is used, whatever revision they came from
                why = ("deadline" if isinstance(e, GroupDeadline) else
                       "invalid answer" if isinstance(e, ExternalAnswerInvalid) else "generate failed")
                skipped[g["name"]] = f"{why}: {type(e).__name__}: {str(e)[:200]}"
                print(f"external {g['name']}: skipped for this batch ({skipped[g['name']]})", flush=True)
    finally:  # a failure raised before every group was collected: nothing more is started
        for fs in futs.values():
            for f in fs:
                f.cancel()
    for g in live:
        timing.setdefault(g["name"], {})["gen_s"] = ends.get(g["index"], t0) - t0
    res = combine_group_outputs(fleet, outs, kw.get("n", 1))
    res.skipped, res.group_timing = skipped, timing
    return res


def prompt_index(fleet, served_groups, n_prompts, n):
    """The prompt of every answer of a generate_groups batch: the groups that sampled, in order, n answers
    per prompt of their share."""
    bounds = split_bounds(n_prompts, len(fleet))
    return [j for g in fleet if served_groups[g["index"]] is not None
            for j in range(bounds[g["index"]], bounds[g["index"] + 1]) for _ in range(n)]


# ----------------------------------------------------------------- the step loop

def rev_name(n):
    return f"step-{n:04d}"


def k3_sync(k):
    """Batch k is a K3 sync batch (BYOT_K3_SYNC_EVERY): sampled at the trainer's current weights, so its
    k3 is train/inference mismatch alone, with no step of policy drift in it."""
    return bool(K3_SYNC_EVERY and k > 1 and k % K3_SYNC_EVERY == 0)


def prefetched(k, pipeline, steps):
    """With the pipeline, batch k is generated during step k-1, from step-(k-2) (lag 1). Batch 1 (from
    the anchor) and the K3 sync batches are drained: generated at the top of step k from step-(k-1).
    Nothing past the last step."""
    return bool(pipeline and 1 < k <= steps and not k3_sync(k))


def aime_due(step, steps):
    return bool(AIME and (step == steps or (AIME_EVERY and step % AIME_EVERY == 0)))


def eval_due(step, steps):
    return bool(EVAL_EVERY and (step % EVAL_EVERY == 0 or step == steps))


def publish_due(step, steps):
    """Publish every PUBLISH_EVERY steps, and always before a sync step, an eval and the end (those wait
    for this revision)."""
    return bool(step % PUBLISH_EVERY == 0 or step == steps
                or (K3_SYNC_EVERY and (step + 1) % K3_SYNC_EVERY == 0)
                or (EVAL_EVERY and step % EVAL_EVERY == 0) or aime_due(step, steps))


class HoldAborted(Exception):
    """The register hook refused to register: the generation it held for failed, or the run
    is stopping. The SDK then rolls back the encode and deletes the upload. Not transient: its text,
    which the SDK wraps in PublishError, matches nothing in _TRANSIENT, so control() raises it at once."""


class GenPipeline:
    """Rank 0's generation thread and the register hold. The thread only runs fn(k, src) (session
    requests) and stores its own result; training and publishing stay on the main thread. `idle` is set
    whenever no generation runs, and by stop(), so the hold never outlives the run."""

    def __init__(self, stop_event=None, clock=time.time, poll_s=1.0):
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.clock, self.poll_s = clock, poll_s
        self.idle = threading.Event()
        self.idle.set()
        self.thread = None
        self.k = self.src = self.result = self.error = None
        self.t0 = self.t1 = None
        self.hold_rev, self.hold_t0, self.hold_s = None, None, 0.0

    def stopping(self):
        return self.stop_event.is_set()

    def start(self, k, src, fn):
        """Generate batch k, every request pinned to `src`, in a daemon thread (interpreter exit never
        waits for a hung HTTP read)."""
        if self.k is not None or not self.idle.is_set():
            raise RuntimeError(f"pipeline: batch {k} asked for while batch {self.k} is pending")
        self.k, self.src, self.result, self.error = k, src, None, None
        self.t0, self.t1 = self.clock(), None
        self.idle.clear()

        def run():
            try:
                self.result = fn(k, src)
            except BaseException as e:  # noqa: BLE001 (raised in the main thread: take() or the hold)
                self.error = e
            finally:
                self.t1 = self.clock()
                print(f"pipeline: batch {k} " + (f"generated from {src} in {self.t1 - self.t0:.0f}s"
                                                 if self.error is None else
                                                 f"failed after {self.t1 - self.t0:.0f}s: "
                                                 f"{type(self.error).__name__}: {str(self.error)[:300]}"),
                      flush=True)
                self.idle.set()

        print(f"pipeline: batch {k} generating in the background from {src}", flush=True)
        self.thread = threading.Thread(target=run, name=f"gen-batch-{k}", daemon=True)
        self.thread.start()

    def take(self, k):
        """Batch k once its generation has ended, with its timing; its failure is raised here."""
        if self.k != k:
            raise RuntimeError(f"pipeline: batch {k} was not prefetched (pending: {self.k})")
        t = self.clock()
        while not self.idle.wait(self.poll_s):
            pass
        self.thread.join(self.poll_s)
        info = dict(gen_s=(self.t1 or self.clock()) - self.t0, wait_batch_s=self.clock() - t)
        err, result = self.error, self.result
        self.k = self.result = None
        if err is not None:
            raise err
        if self.stopping():
            raise RunStopping(f"pipeline: batch {k} not taken: the run is stopping")
        return result, info

    def hold(self, rev):
        """The register hook: no register while a batch generates. Raises HoldAborted when that
        generation failed or the run is stopping, Ctrl-C in the hold included, so the SDK deletes
        the upload."""
        self.hold_rev, self.hold_t0 = rev, self.clock()
        waiting = not self.idle.is_set()
        if waiting:
            print(f"register hold {rev}: uploaded; waiting for batch {self.k} (from {self.src}) to finish "
                  "generating", flush=True)
        try:
            while not self.idle.wait(self.poll_s):
                pass
        except KeyboardInterrupt:
            self.stop()
            raise HoldAborted(f"register of {rev} not sent: interrupted (Ctrl-C) while held") from None
        self.hold_s = self.clock() - self.hold_t0
        if self.stopping():
            raise HoldAborted(f"register of {rev} not sent: the run is stopping")
        if self.error is not None:
            raise HoldAborted(f"register of {rev} not sent: the generation of batch {self.k} did not complete")
        if waiting:
            print(f"register hold {rev}: ended after {self.hold_s:.0f}s (batch {self.k} generated); "
                  "registering", flush=True)

    def install(self, handle):
        """Wrap type(handle)._register, the class method _PublishTimes wraps too. Installed after it,
        so the profile's `register` excludes the hold (timed as hold_s). Every publish, a re-anchor the
        SDK promotes included, registers through it. Refuses an SDK without _register (drift guard)."""
        cls = type(handle)
        orig = getattr(cls, "_register", None)
        if not callable(orig):
            raise SystemExit(f"GPU_DAY_PIPELINE=1: {cls.__name__} has no _register to hold (SDK drift); "
                             "run without the pipeline or with an SDK that has it")
        if getattr(orig, "_pipeline_hold", None) is self:
            return
        pipe = self

        def _register(h, *a, **kw):
            pipe.hold(a[0] if a else kw.get("revision"))
            return orig(h, *a, **kw)

        _register._pipeline_hold = self
        cls._register = _register

    def overlap(self, k):
        """Seconds batch k's generation ran while the main thread trained, gathered, encoded and
        uploaded the step before it (up to the hold)."""
        if self.k != k or self.t0 is None:
            return 0.0
        end = self.t1 if self.t1 is not None else self.clock()
        if self.hold_t0 is not None and self.hold_t0 >= self.t0:
            end = min(end, self.hold_t0)
        return max(0.0, end - self.t0)

    def stop(self):
        self.stop_event.set()
        self.idle.set()

    def join(self, timeout=None):
        """Wait for the generation thread at most `timeout` (PIPELINE_JOIN_S); True when it ended."""
        timeout = PIPELINE_JOIN_S if timeout is None else timeout
        if self.thread is None:
            return True
        self.thread.join(timeout)
        if self.thread.is_alive():
            print(f"pipeline: the generation thread of batch {self.k} is still running {timeout:.0f}s after "
                  "the deletes (a request in flight); leaving it (daemon thread)", flush=True)
            return False
        return True


def shutdown(stop_event, pipe, cleanup, join_s=None):
    """Rank 0's part of main()'s finally. The stop event first (no new
    session request, no retry, the register hook aborts), then `cleanup` (metrics upload, session and
    policy deletes: a request in flight on a deleted session fails and is not retried), then the
    generation thread, joined for at most join_s."""
    stop_event.set()
    if pipe is not None:
        pipe.stop()
    try:
        cleanup()
    finally:
        if pipe is not None:
            pipe.join(join_s)


def run_steps(io, steps=None, pipeline=None):
    """The step loop, on every rank. Every branch depends only on the step number and the configuration, so
    all ranks take the same ones; whatever talks to Basilica runs in io.rank0. io supplies the work:
      rank0(fn)                  run fn on rank 0 and share its result, or its failure, with every rank
      pipe, clock()              rank 0's GenPipeline (None without the pipeline, and on other ranks)
      ensure_active(rev)         rank 0: return once rev is Active
      sample(k, src)             rank 0: generate and score batch k, every request pinned to src
      train(step, batch)         every rank: the update; a dict with train_s and the gradient norm
      record(step, batch, tr, lag, due)   every rank: the metrics row; the step line if not published
      gather()                   every rank: the bf16 weights (collective)
      publish(step, weights)     rank 0: publish step-N; True when the SDK promoted it to an anchor
      wait_active(rev, anchor)   rank 0: wait for rev Active (an anchor under the tripwire)
      report(step, batch, tr, lag, times)   rank 0: the published step's lines
      evaluate(rev), evaluate_aime(rev)     rank 0
      deadline_cut(step)         optional, rank 0: None, or why this step is the last (the run's
                                 deadline); then on_deadline(step, why), rank 0, logs it and marks the metrics
    A step the deadline cut makes the last is decided at the top of the step, inside its rank-0
    section, before anything that depends on the number of steps (the prefetch of the next batch, the publish,
    eval and AIME due checks), and handed to every rank with the batch: from then on the run is a run
    planned with that many steps (publish, eval, AIME, the end). Returns dict(stop_reason, last_step,
    planned_steps, deadline): stop_reason "completed" or "deadline"."""
    steps = STEPS if steps is None else steps
    planned = steps
    pipeline = PIPELINE if pipeline is None else pipeline
    pipe, clock = io.pipe, io.clock
    cut = getattr(io, "deadline_cut", None)
    stop = dict(stop_reason="completed", last_step=0, planned_steps=planned, deadline=None)
    published = rev_name(0)  # the newest registered revision: anchor() waited for step-0000
    for step in range(1, planned + 1):
        t_step = clock()
        pre = prefetched(step, pipeline, steps)
        # Every batch is pinned to one revision, with the pipeline and without. Prefetched: step-(N-2),
        # Active when its generation started. Otherwise the newest published revision, waited for first.
        src = rev_name(step - 2) if pre else published

        def take():
            t = clock()
            # Check the run deadline before prefetching the next batch (the planned last step starts none).
            last = cut(step) if cut is not None and step < steps else None
            if pre:
                batch, info = pipe.take(step)
            else:
                io.ensure_active(src)
                batch = io.sample(step, src)
                info = dict(gen_s=clock() - t)
            info["wait_batch_s"] = clock() - t
            # The SDK asserted src on every request (409 otherwise); check the batch as a whole.
            if batch.get("served") != src or batch.get("served2") not in (None, src):
                raise SystemExit(f"batch {step}: pinned to {src} but served by {batch.get('served')}"
                                 + (f" and {batch.get('served2')}" if batch.get("served2") else ""))
            # N sampler groups (EXTENDED): every group that sampled is at src (a skipped one is None).
            if any(x not in (None, src) for x in batch.get("served_groups") or []):
                raise SystemExit(f"batch {step}: pinned to {src} but the groups served {batch['served_groups']}")
            how = (f"prefetched during step {step - 1}, lag 1" if pre else
                   "lag 0, " + ("first step" if step == 1 else "K3 sync step, drained" if pipeline and k3_sync(step)
                                else "synchronous"))
            print(f"batch {step}: generated from {src} ({how}); gen {info['gen_s']:.0f}s, trainer waited "
                  f"{info['wait_batch_s']:.0f}s", flush=True)
            if last:  # the batch is in hand: say so and mark the metrics before anything else of the step
                io.on_deadline(step, last)
            if prefetched(step + 1, pipeline, step if last else steps):
                pipe.start(step + 1, published, io.sample)  # step-(N-1): Active since its publish
            batch.update(src=src, pipelined=pre, deadline=last, **info)
            return batch

        batch = io.rank0(take)
        if batch.get("deadline"):  # every rank: this step is the last
            steps = step
            stop.update(stop_reason="deadline", deadline=batch["deadline"])
        stop["last_step"] = step
        tr = io.train(step, batch)
        due = publish_due(step, steps)
        lag = (step - 1) - int(src[5:])  # every sample is from src (checked above)
        io.record(step, batch, tr, lag, due)
        if not due:
            continue
        t = clock()
        weights = io.gather()
        gather_s = clock() - t

        def publish():
            t = clock()
            try:
                was_anchor = io.publish(step, weights)
            except BaseException as e:  # noqa: BLE001 (re-raised)
                # The hold aborted because batch N+1's generation failed: that failure stops the run,
                # so report it rather than the SDK's PublishError around HoldAborted.
                aborted = isinstance(e, HoldAborted) or isinstance(e.__cause__, HoldAborted)
                if aborted and pipe is not None and pipe.error is not None:
                    raise pipe.error from e
                raise
            pub_s = clock() - t
            # Wait for step-N now when the next generation is pinned to it, with GEN_SPLIT,
            # and for an anchor under the direct-fetch tripwire. wait_active arms the tripwire
            # as it starts, after the register, so its deadline never runs during the hold.
            if pipeline or GEN_SPLIT or (was_anchor and REQUIRE_DIRECT):
                io.wait_active(rev_name(step), anchor=was_anchor)
            act_s = clock() - t - pub_s
            held = pipe is not None and pipe.hold_rev == rev_name(step)
            nxt = pipe is not None and pipe.k == step + 1
            io.report(step, batch, tr, lag, dict(
                gen_s=batch["gen_s"], wait_batch_s=batch["wait_batch_s"], train_s=tr["train_s"],
                gather_s=gather_s, publish_s=pub_s, active_s=act_s,
                hold_s=pipe.hold_s if held else 0.0, overlap_s=pipe.overlap(step + 1) if nxt else 0.0,
                next_gen_s=(pipe.t1 - pipe.t0) if nxt and pipe.t1 is not None else None,
                total_s=clock() - t_step))

        io.rank0(publish)
        published = rev_name(step)
        del weights
        # Nothing generates now: batch N+1 ended before step-N registered (the hold), batch N+2 starts
        # at step N+1. So evaluation needs no drain.
        if eval_due(step, steps):
            io.rank0(lambda: io.evaluate(rev_name(step)))
        if aime_due(step, steps):
            io.rank0(lambda: io.evaluate_aime(rev_name(step)))
        if step >= steps:
            break
    return stop


def read_only_key():
    """The key pair the policy is registered with when DIRECT_FETCH is on. directFetch's
    dedicatedReadOnlyKey is a promise the platform cannot check, so the run checks it: the key must
    not be the publishing key, must read the bucket, and must be refused a write."""
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    ro = dict(access_key_id=os.environ.get("BYOT_RO_ACCESS_KEY_ID", ""),
              secret_access_key=os.environ.get("BYOT_RO_SECRET_ACCESS_KEY", ""))
    if not all(ro.values()):
        raise SystemExit("BYOT_DIRECT_FETCH=1 needs BYOT_RO_ACCESS_KEY_ID and BYOT_RO_SECRET_ACCESS_KEY "
                         "(a read-only key for the bucket, used for nothing else)")
    if ro["access_key_id"] == os.environ["BYOT_ACCESS_KEY_ID"]:
        raise SystemExit("BYOT_RO_ACCESS_KEY_ID is the publishing key; direct fetch needs a separate read-only key")

    def s3(key, secret):
        return boto3.client("s3", endpoint_url=os.environ["BYOT_ENDPOINT"], region_name="auto",
                            aws_access_key_id=key, aws_secret_access_key=secret,
                            config=Config(retries={"max_attempts": 3}))
    bucket = os.environ["BYOT_BUCKET"]
    ro_s3 = s3(ro["access_key_id"], ro["secret_access_key"])
    try:
        ro_s3.list_objects_v2(Bucket=bucket, MaxKeys=1)
    except ClientError as e:
        raise SystemExit(f"the read-only key cannot read {bucket}: {e}") from None
    probe = f"byot-ro-probe/{secrets.token_hex(8)}"
    try:
        ro_s3.put_object(Bucket=bucket, Key=probe, Body=b"")
    except ClientError as e:
        if e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403:
            return ro
        raise
    s3(os.environ["BYOT_ACCESS_KEY_ID"], os.environ["BYOT_SECRET_ACCESS_KEY"]).delete_object(Bucket=bucket, Key=probe)
    raise SystemExit("BYOT_RO_ACCESS_KEY_ID can write to the bucket; direct fetch needs a read-only key")


def create_policy_direct_fetch(rl, policy, bucket, ro, repo, commit, tokenizer_digest):
    """Create a policy with storage.directFetch enabled through the SDK's create_policy API."""
    import inspect
    try:
        params = inspect.signature(rl.create_policy).parameters
    except (TypeError, ValueError):
        params = {}
    if "direct_fetch" not in params:
        raise SystemExit(
            "BYOT_DIRECT_FETCH=1 requires a basilica-sdk version whose rl.create_policy supports direct_fetch"
        )
    return rl.create_policy(
        policy,
        repo=repo,
        commit=commit,
        tokenizer_digest=tokenizer_digest,
        bucket=bucket["bucket"],
        endpoint=bucket["endpoint"],
        access_key_id=ro["access_key_id"],
        secret_access_key=ro["secret_access_key"],
        direct_fetch={"mode": "on", "signer": "static-dedicated", "dedicatedReadOnlyKey": True},
    )


def safe_prob(x):
    """Convert a log-probability to a probability in [0, 1], returning 0.0 for None,
    non-finite values, or extreme negative floors, and clamping positive values so
    math.exp never raises OverflowError."""
    if x is None or not math.isfinite(x) or x <= -1e3:
        return 0.0
    return math.exp(min(x, 0.0))


def cleanup_resources(ctx, rl, policy):
    """Stop external samplers/tunnels, remove temporary SSH key material, and delete sessions
    and (only when created by this run) the policy. Returns (session_uids, remaining_names)."""
    uids = [u for u in (ctx.get(k, {}).get("sessionUid")
                        for k in ("session_info", "session2_info", "session3_info")) if u]
    for e in ctx.get("ext", {}).values():
        e.stop()
    for tun in ctx.get("tunnels", {}).values():
        tun.stop()
    for path in (ctx.get("ext_ssh_key"), ctx.get("ext_known_hosts"),
                 os.path.expanduser("~/byot/ext_ssh_key")):
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
    # Retried like any control call so transient errors during teardown do not leave sessions running.
    left = []
    for uid in uids:
        if not delete_quietly(f"delete session {uid[:8]}", lambda u=uid: rl.delete_session(u)):
            left.append(uid)
    if ctx.get("policy_created"):
        if not delete_quietly(f"delete policy {policy}", lambda: rl.delete_policy(policy)):
            left.append(policy)
    return uids, left


def say(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


def metrics_key():
    """Where metrics.jsonl goes in the bucket: <BYOT_METRICS_PREFIX>/[<batch>/]<arm>/metrics.jsonl."""
    prefix = os.environ.get("BYOT_METRICS_PREFIX", "byot-fsdp").strip("/") or "byot-fsdp"
    batch = os.environ.get("GPU_DAY_P1_BATCH", "").strip("/")
    arm = (CORRECTION + ("" if QUANT == "bf16" else f"-{QUANT}")
           + (f"-mixed-{SECOND_GPU.lower()}" + ("" if SECOND_QUANT == QUANT else f"-{SECOND_QUANT}")
              if SECOND_GPU else "")
           # a gated arm must not overwrite its ungated twin's metrics (off: the key it always had)
           + (f"-gate-{GATE}-{GATE_STAT}-{GATE_TAU:g}" if GATE != "off" else "")
           + (f"-third-{THIRD_GPU.lower()}" if THIRD_GPU else "")
           + "".join(f"-ext-{e['name']}" for e in EXTERNAL)
           + (f"-s{SEED}" if SEED else "") + "-" + MODEL.split("/")[-1].lower())
    return f"{prefix}/{batch}/{arm}/metrics.jsonl" if batch else f"{prefix}/{arm}/metrics.jsonl"


def main():
    from huggingface_hub import snapshot_download

    # The checkpoint (~61 GB) plus the publisher's work dir (an anchor is the
    # full bf16 state again) must fit; fail now, not an hour in. Every rank
    # checks before the process group exists, so they all stop together.
    import shutil
    # The publisher's work dir holds a full bf16 anchor (~61 GB) before it is
    # uploaded. Put it in /dev/shm when the box has the RAM for it, so the
    # disk only has to hold the checkpoint download.
    publish_dir = os.environ.get("BYOT_PUBLISH_DIR", "")
    if not publish_dir:
        shm_free = shutil.disk_usage("/dev/shm").free / 1e9 if os.path.isdir("/dev/shm") else 0
        publish_dir = "/dev/shm/byot-publish" if shm_free > 150 else "./publish"
    on_disk = not publish_dir.startswith("/dev/shm")
    need = float(os.environ.get("BYOT_MIN_FREE_GB", "150" if on_disk else "70"))
    free = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
    if free < need:
        raise SystemExit(f"only {free:.0f} GB free on the trainer, need ~{need:.0f} GB "
                         "(set BYOT_MIN_FREE_GB to override)")

    # Rank 0 blocks the others during sampling and publishing (a 61 GB anchor
    # upload and load take a while); rank0() keeps each of those broadcasts
    # under RANK0_BEAT_S with a heartbeat, so the collective timeout only has
    # to cover a training collective.
    # With CPU offload the sharded grads and master weights are CPU DTensors,
    # so clip_grad_norm_ and the publish gather run collectives on CPU
    # tensors, which NCCL cannot do: route those through gloo.
    backend = "cpu:gloo,cuda:nccl" if CPU_OFFLOAD else "nccl"
    dist.init_process_group(backend, timeout=datetime.timedelta(seconds=GLOO_TIMEOUT_S))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if CPU_OFFLOAD:
        # torchrun pins every rank to OMP_NUM_THREADS=1, but with offload the
        # grad accumulation and AdamW run on the host: give each rank its
        # share of the cores (BYOT_OFFLOAD_THREADS overrides).
        per_rank = max(1, (os.cpu_count() or 8) // int(os.environ.get("LOCAL_WORLD_SIZE", "1")) - 1)
        torch.set_num_threads(int(os.environ.get("BYOT_OFFLOAD_THREADS", per_rank)))
    device = torch.device("cuda", local)
    if ROUTER_REPLAY or ROUTER_FP32:
        import router_replay
        # The same every-expert forward, plus replay and/or the fp32 router.
        router_replay.install(every_expert=True, router_fp32=ROUTER_FP32)
    else:
        patch_moe_every_expert()
    if LOGPROB_CHUNK:
        if ROUTER_REPLAY:
            raise SystemExit("GPU_DAY_LOGPROB_CHUNK does not support BYOT_ROUTER_REPLAY")
        patch_chunked_logprobs()

    patterns = ["*.safetensors", "*.json", "tokenizer*", "*.txt"]
    status = [None]  # rank 0 downloads; a failure must stop every rank, not hang them
    if rank == 0:
        try:
            snapshot_download(MODEL, allow_patterns=patterns)  # ~61 GB the first time
            status[0] = "ok"
        except Exception as e:  # noqa: BLE001 (reported on every rank below)
            status[0] = f"{type(e).__name__}: {e}"
    dist.broadcast_object_list(status, src=0)
    if status[0] != "ok":
        raise SystemExit(f"rank {rank}: downloading {MODEL} failed: {status[0]}")
    snap = snapshot_download(MODEL, allow_patterns=patterns)
    names = list(checkpoint_names(snap))

    t0 = time.time()
    model = build_model(snap, device, cpu_offload=CPU_OFFLOAD)
    if ROUTER_REPLAY:
        router_replay.attach_layer_indices(model)
    # foreach=False: the multi-tensor step allocates a temporary copy of every exp_avg_sq at once
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, foreach=False)
    say(f"loaded {MODEL} over {world} GPUs in {time.time() - t0:.0f}s; "
        f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GiB on GPU 0; "
        f"task {TASK_NAME}{' (thinking)' if THINKING else ''}, max {MAX_TOKENS} tokens, lr {LR:g}, "
        f"{PROMPTS} prompts x {N} samples per step; {os.cpu_count()} CPUs, patch encode "
        f"{os.environ.get('BASILICA_PUBLISH_ENCODE_THREADS', 'default')} threads x "
        f"{os.environ.get('BASILICA_PUBLISH_ENCODE_WORKERS', 'default')} workers"
        f"{'; router replay' if ROUTER_REPLAY else ''}{'; fp32 router' if ROUTER_FP32 else ''}")

    longest = max(PROBE_LENGTHS, default=0) + PROBE_GEN + 64
    if PROBE_LENGTHS and longest > model.config.max_position_embeddings:
        raise SystemExit(f"GPU_DAY_PROBE_LENGTHS: {max(PROBE_LENGTHS)} + {PROBE_GEN} answer tokens exceeds "
                         f"{MODEL}'s {model.config.max_position_embeddings} positions")

    if os.environ.get("BYOT_TRAINER_ONLY") == "1":
        trainer_only(model, opt, names, device)
        dist.destroy_process_group()
        return

    # Everything that talks to Basilica lives on rank 0.
    if rank == 0:
        from transformers import AutoTokenizer
        from basilica import BasilicaClient
        from basilica.publisher import NonFiniteWeights, PolicyStorage
        patch_old_sdk_upload()

        tok = AutoTokenizer.from_pretrained(snap)
        data, evalset = TASK["load"]()
        if not EVAL_EVERY:
            evalset = None

        def encode(rows, prompt=TASK["prompt"]):
            """The chat-formatted prompt token ids of `rows`, and the rows as dicts."""
            rows = [dict(r) for r in rows]
            prompts = [tok(tok.apply_chat_template([{"role": "user", "content": prompt(r)}],
                                                   add_generation_prompt=True, tokenize=False,
                                                   enable_thinking=THINKING),
                           add_special_tokens=False)["input_ids"] for r in rows]
            return prompts, rows
        bucket = dict(bucket=os.environ["BYOT_BUCKET"], endpoint=os.environ["BYOT_ENDPOINT"],
                      access_key_id=os.environ["BYOT_ACCESS_KEY_ID"],
                      secret_access_key=os.environ["BYOT_SECRET_ACCESS_KEY"])
        client = BasilicaClient(base_url=os.environ.get("BASILICA_API_URL", "https://api-staging.basilica.ai"),
                                api_key=os.environ["BASILICA_STAGING_API_KEY"])
        rl = client.rl
        def record_batch(step, lag, mm, gnorm, batch):
            """One gzipped JSON per step under byot-recordings/<policy>/: enough to
            replay the run offline against the policy's anchor + patch chain."""
            import gzip
            import boto3
            from botocore.config import Config
            s3 = ctx.get("rec_s3") or ctx.setdefault("rec_s3", boto3.client(
                "s3", endpoint_url=bucket["endpoint"], region_name="auto",
                aws_access_key_id=bucket["access_key_id"], aws_secret_access_key=bucket["secret_access_key"],
                config=Config(request_checksum_calculation="when_required",
                              response_checksum_validation="when_required")))
            base = f"byot-recordings/{policy}"
            if "rec_meta" not in ctx:
                pol = rl.get_policy(policy)
                ctx["rec_meta"] = meta = dict(
                    policy=policy, policy_uid=pol.get("policyUid"), prefix=pol.get("effectivePrefix"),
                    model=MODEL, task=TASK_NAME, lr=LR, prompts=PROMPTS, n=N, clip=CLIP,
                    max_tokens=MAX_TOKENS, k3_sync_every=K3_SYNC_EVERY, started=time.time())
                s3.put_object(Bucket=bucket["bucket"], Key=f"{base}/meta.json",
                              Body=json.dumps(meta).encode())
            rec = dict(step=step, lag=lag, served=batch["served"], synced=batch["synced"],
                       mismatch=mm, grad_norm=gnorm, reward=batch["reward"], rewards=batch["rewards"],
                       adv=batch["adv"], plens=batch["plens"], seqs=batch["seqs"],
                       sampler_lp=batch["sampler_lp"])
            s3.put_object(Bucket=bucket["bucket"], Key=f"{base}/batches/step-{step:04d}.json.gz",
                          Body=gzip.compress(json.dumps(rec).encode(), 3))

        policy = os.environ.get("BYOT_POLICY") or "byot-grpo-" + secrets.token_hex(3)
        # Start a fresh metrics file for each run and record its bucket destination key
        # alongside it so external uploaders can mirror metrics during long runs.
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        with open(METRICS, "w"):
            pass
        with open(os.path.join(os.path.dirname(METRICS), "metrics.key"), "w") as f:
            f.write(metrics_key() + "\n")
    ctx = {"active": set()}  # rank 0's Basilica state: session info, publisher handle, open session
    # Set first thing in the finally: session requests stop being sent and retried.
    stop_event = threading.Event()
    pipe = GenPipeline(stop_event) if PIPELINE and rank == 0 else None

    def stop_all():
        stop_event.set()
        if pipe is not None:
            pipe.stop()

    def rank0(fn, limit_s=WAIT_LIMIT_S):
        """Run fn on rank 0 and share its result (or its failure) with every
        rank, so a Basilica error stops all ranks instead of hanging them. The
        other ranks get a heartbeat while they wait, and a section past its
        limit stops every rank (rank0_call). The default limit is
        BYOT_RANK0_LIMIT_S plus the extension of BYOT_WAIT_ACTIVE_S over its
        default (every loop section may wait for a revision)."""
        status, value = rank0_call(fn, rank, lambda box: dist.broadcast_object_list(box, src=0), limit_s=limit_s,
                                   on_stop=stop_all, what=getattr(fn, "__name__", "rank 0"))
        if status == "err":
            raise SystemExit(f"rank {rank}: stopping, rank 0 failed: {value}")
        return value

    try:
        def start_external():
            """The external groups: the per-run key on disk, one tunnel each, every daemon ready. The run
            stops here (nothing created yet) when one is unreachable."""
            import shutil as _sh
            if not _sh.which("ssh"):
                raise SystemExit("external sampler groups need an ssh client on the trainer box")
            key, known = install_ext_credentials()
            ctx["ext_ssh_key"], ctx["ext_known_hosts"] = key, known
            token = os.environ.pop("GPU_DAY_P1_EXT_TOKEN", "")
            ctx["ext"], ctx["tunnels"] = {}, {}
            for g in FLEET:
                if g["kind"] != "external":
                    continue
                spec = g["spec"]
                tun = ctx["tunnels"][g["name"]] = SshTunnel(g["name"], ssh_tunnel_argv(spec, key, known)).start()
                if not tun.wait_up(120):
                    raise SystemExit(f"external {g['name']}: the SSH tunnel to {spec['target']}:{spec['ssh_port']} "
                                     "did not come up in 120 s")
                ext = ExternalSampler(g["name"], f"http://127.0.0.1:{tun.local_port}", token,
                                      generate_timeout=GEN_TIMEOUT or None)
                st = ext.wait_ready(EXT_READY_TIMEOUT_S, policy=policy)
                ctx["ext"][g["name"]] = ext.start()
                ctx[g["key"]] = harden_generate(ext.client, g["name"], stop=stop_event.is_set)
                print(f"external {g['name']} ready through {spec['target']}:{spec['ssh_port']} (daemon port "
                      f"{spec['daemon_port']}): engine {json.dumps(st.get('engine'))}, revision {st.get('revision')}",
                      flush=True)

        def write_fleet_header():
            """One kind "fleet" row first in metrics.jsonl: each group's kind, engine, vendor and device."""
            groups = []
            for g in FLEET:
                row = dict(name=g["name"], index=g["index"], kind=g["kind"],
                           prompts=split_bounds(PROMPTS, len(FLEET))[g["index"] + 1]
                           - split_bounds(PROMPTS, len(FLEET))[g["index"]])
                if g["kind"] == "session":
                    sv = ctx.get("session_serving", {}).get(g["info"], {})
                    row.update(vendor="nvidia", device=g["gpu"], precision=g["quant"], replicas=REPLICAS,
                               gpus_per_replica=SESSION_GPUS,
                               engine=session_engine_record(sv),
                               session_uid=ctx[g["info"]]["sessionUid"])
                else:
                    eng = ctx["ext"][g["name"]].engine or {}
                    row.update(vendor=eng.get("vendor"), device=eng.get("device"), engine=eng,
                               target=g["spec"]["target"])
                groups.append(row)
            with open(METRICS, "a") as f:
                f.write(json.dumps(dict(kind="fleet", step=0, groups=groups, prompts=PROMPTS, n=N,
                                        split=split_bounds(PROMPTS, len(FLEET)), correction=CORRECTION,
                                        seed=SEED, model=MODEL, t=time.time())) + "\n")

        def start():
            if AIME:  # before anything is created: a dataset that fails to load costs nothing
                ctx["aime"] = aime_load()
            if BASE_MATCH:  # also before anything is created: older SDKs have no descriptor path
                import importlib.util
                if importlib.util.find_spec("basilica._base_match") is None:
                    raise SystemExit("GPU_DAY_BASE_MATCH=1 requires a basilica-sdk version with "
                                     "basilica._base_match support")
                os.environ["BASILICA_RL_BASE_MATCH"] = "1"  # read by RlPolicyHandle
            if PIPELINE:  # the register hold hooks the SDK's private _register: check it now
                from basilica.publisher import RlPolicyHandle
                if not callable(getattr(RlPolicyHandle, "_register", None)):
                    raise SystemExit("GPU_DAY_PIPELINE=1: this SDK's RlPolicyHandle has no _register to hold; "
                                     "run without the pipeline or with an SDK that has it")
            # A policy is the model lineage, registered against your bucket.
            base_model = dict(repo=MODEL, commit=os.path.basename(snap.rstrip("/")),
                              tokenizer_digest="sha256:" + hashlib.sha256(
                                  open(f"{snap}/tokenizer.json", "rb").read()).hexdigest())
            if DIRECT_FETCH:
                create_policy_direct_fetch(rl, policy, bucket, read_only_key(), **base_model)
                print(f"policy {policy}: direct fetch on (static-dedicated read-only key)", flush=True)
            else:
                rl.create_policy(policy, **bucket, **base_model)
            ctx["policy_created"] = True  # cleanup deletes only a policy this run created
            # The rollout fleet: each replica serves the model tensor-parallel over SESSION_GPUS.
            def create(gpu, quant):
                return create_session_on_line(
                    rl, policy, gpu_model=gpu, gpu_count=SESSION_GPUS, replicas=REPLICAS,
                    memory_gib=SESSION_MEMORY_GIB, cpu_cores=SESSION_CPU_CORES,
                    min_gpu_memory_gb=SESSION_MIN_GPU_GB,
                    **({"serving": serving} if (serving := {
                        **({"routing": True} if ROUTER_REPLAY else {}),
                        **({"routerFp32": True} if ROUTER_FP32 else {}),
                        **({"maxLogprobs": TOPK} if SC and TOPK > 20 else {}),
                        **({"quantization": quant} if quant != "bf16" else {})}) else {}))

            fleet = [(SESSION_GPU, QUANT, "session_info")]
            if SECOND_GPU:
                fleet.append((SECOND_GPU, SECOND_QUANT, "session2_info"))
            if THIRD_GPU:
                fleet.append((THIRD_GPU, THIRD_QUANT, "session3_info"))
            if EXTERNAL:  # before any session exists: an unreachable sampler box costs nothing yet
                start_external()
            for gpu, quant, key in fleet:
                s = ctx[key] = create(gpu, quant)
                print(f"session {s['sessionUid']} starting: {REPLICAS} replica(s) x {SESSION_GPUS} {gpu}, "
                      f"{SESSION_MEMORY_GIB} GiB, {SESSION_CPU_CORES} cores", flush=True)
            deadline = time.time() + SESSION_READY_TIMEOUT
            for gpu, quant, key in fleet:
                s = ctx[key]
                while (state := (info := rl.get_session(s["sessionUid"]))["state"]) not in ("ready", "active"):
                    # A failed session never recovers; without this the trainer waits out its whole time cap.
                    # The conditions say why, and the cleanup deletes the session right after, so print them.
                    if state in ("failed", "terminated", "deleted"):
                        why = "; ".join(f"{c.get('type')}/{c.get('reason')}: {c.get('message', '')[:300]}"
                                        for c in info.get("conditions") or []) or "no conditions reported"
                        raise SystemExit(f"session {s['sessionUid']} is {state} before it became ready ({why})")
                    # A session whose pods never schedule stays "starting" (no GPU node of that
                    # shape): give up while the other ranks are still inside the NCCL timeout.
                    if time.time() > deadline:
                        raise SystemExit(f"session {s['sessionUid']} ({gpu}) still {state} after "
                                         f"{SESSION_READY_TIMEOUT // 60} min")
                    time.sleep(20)
                seen = (rl.get_session(s["sessionUid"]).get("serving") or {}).get("quantization")
                print(f"session {s['sessionUid']} ({gpu}) ready: sampler {quant}, session reports {seen}", flush=True)
                vllm = check_engine_line(s["sessionUid"], info)  # stops on another line than GPU_DAY_P1_ENGINE_VLLM
                print(f"session {s['sessionUid']} engine: vllm {vllm} ("
                      + (f"asked for the {ENGINE_VLLM} line" if ENGINE_VLLM else "the API's default line") + ")",
                      flush=True)
                if seen != quant:
                    raise SystemExit(f"session {s['sessionUid']} serves {seen!r}, asked for {quant!r}")
                if MULTI:  # the run header's view of this group
                    got = rl.get_session(s["sessionUid"])
                    ctx.setdefault("session_serving", {})[key] = dict(
                        serving=got.get("serving"), image=got.get("image"), gpu=gpu, quant=quant,
                        vllm=session_engine_line(got) or vllm)
            ctx["eval_keys"] = eval_session_keys(
                {"session": QUANT, **({"session2": SECOND_QUANT} if SECOND_GPU else {}),
                 **({"session3": THIRD_QUANT} if THIRD_GPU else {})})
            if MULTI:
                write_fleet_header()
            print(f"correction {CORRECTION}, publish every {PUBLISH_EVERY}, seed {SEED}"
                  + (", lag-1 pipeline on (batch 1 and K3 sync batches drained)" if PIPELINE
                     else ", synchronous loop (batches pinned, lag 0)")
                  + (f", mixed fleet {SESSION_GPU} + {SECOND_GPU} (half the prompts each)" if SECOND_GPU and not EXTENDED
                     else f", {len(FLEET)} sampler groups " + " + ".join(
                         g["name"] + (f" ({g['gpu']} {g['quant']})" if g["kind"] == "session" else " (external)")
                         for g in FLEET) + f", prompts split {split_bounds(PROMPTS, len(FLEET))}" if EXTENDED else "")
                  + (f", tolerance gate {GATE} {GATE_STAT} > {GATE_TAU:.2e}"
                     + (f" (patience {GATE_PATIENCE})" if GATE_PATIENCE else "") if GATE != "off" else ""),
                  flush=True)
            print(f"sampling {'neutral' if NEUTRAL_SAMPLING else 'temperature only'}, overlong {OVERLONG}"
                  + (f" (last {OVERLONG_CACHE} tokens)" if OVERLONG == "soft" else "")
                  + f", anchor every {ANCHOR_EVERY} publishes, eval "
                  + (f"{EVAL_SPLIT} in flight on {'+'.join(ctx['eval_keys'])}" if EVAL_SPLIT else "as training")
                  + (f", AIME {sum(map(len, ctx['aime'].values()))} problems x {AIME_N} at T {AIME_TEMP:g}"
                     if AIME else ""), flush=True)

        rank0(start, limit_s=EXT_READY_TIMEOUT_S + SESSION_READY_TIMEOUT + 3600)

        # The starting weights go out once in full (the anchor); every step after is a patch.
        weights = gather_bf16(model, names)

        def wait_active(rev, timeout, anchor=False):
            """Wait until `rev` is Active; on a mixed fleet, on each session. An anchor with
            REQUIRE_DIRECT loads under the direct-fetch tripwire (watch_anchor)."""
            uids = [ctx[k]["sessionUid"] for k in (("session_info", "session2_info") if SECOND_GPU
                                                   else ("session_info",))]
            if THIRD_GPU:
                uids.append(ctx["session3_info"]["sessionUid"])

            def describe():
                # The public revision record carries no ack count: show its state, and per
                # session the state, the replicas it has recorded and its conditions (Stalled names a load
                # that waits on a replica).
                parts = [f"revision {(rl.get_revision(policy, rev) or {}).get('state')}"]
                for uid in uids:
                    try:
                        si = rl.get_session(uid) or {}
                        conds = "; ".join(f"{c.get('type')}/{c.get('reason')}" for c in si.get("conditions") or [])
                        parts.append(f"session {uid[:8]} {si.get('state')}, {len(si.get('replicas') or [])}/"
                                     f"{REPLICAS} replicas recorded, chain head {si.get('chainHead')}"
                                     + (f", {conds[:300]}" if conds else ""))
                    except Exception as e:  # noqa: BLE001 (progress only)
                        parts.append(f"session {uid[:8]} unread ({type(e).__name__})")
                return "; ".join(parts)

            def wait(stop=None):
                with WaitProgress(rev, timeout, describe):
                    wait_revision(ctx["handle"], rev, uids, timeout, stop=stop)

            if not (anchor and REQUIRE_DIRECT):
                wait()
                ctx["active"].add(rev)  # ensure_active: a batch pinned to rev needs no second wait
                return

            def abort(reason):
                # Deleting the sessions stops their fetches; deleting the policy removes the relay.
                for uid in uids:
                    delete_quietly(f"delete session {uid[:8]}", lambda u=uid: rl.delete_session(u))
                if ctx.get("policy_created"):
                    delete_quietly(f"delete policy {policy}", lambda: rl.delete_policy(policy))

            tripwire = DirectFetchTripwire(lambda u: client.get_deployment_logs(u, False, TRIPWIRE_TAIL), uids, rev)
            watch_anchor(tripwire, wait, abort)
            ctx["active"].add(rev)

        def ensure_active(rev):
            """A batch pinned to `rev` starts once `rev` is Active (unless already waited for)."""
            if rev not in ctx["active"]:
                wait_active(rev, timeout=WAIT_ACTIVE_S)

        def generate_split(prompts, sessions=None, split=None, **kw):
            """GEN_SPLIT: one request per prompt (its n samples), GEN_SPLIT in flight per session;
            mixed fleet: the first half of the prompts on the first session. Outputs in prompt order.
            `sessions` (ctx keys, default the whole fleet) and `split` (in flight per session,
            default GEN_SPLIT) serve evaluation: consecutive equal shares of the prompts, in order."""
            from types import SimpleNamespace
            sessions = sessions or (["session", "session2"] if SECOND_GPU else ["session"])
            # With the default fleet this is the split it always was: [0, half, len] on a mixed fleet.
            bounds = [len(prompts) * i // len(sessions) for i in range(len(sessions) + 1)]

            def one(session, x):
                # Transient gateway and control-plane failures are retried inside generate
                # (harden_generate); a multi-day run must not die on one of them.
                return session.generate(token_ids=[x], **kw)

            # split or GEN_SPLIT in flight per session; the first failure is raised at once, without
            # waiting for the other requests.
            futs = [f for s, key in enumerate(sessions)
                    for f in daemon_futures([lambda key=key, j=j: one(ctx[key], prompts[j])
                                             for j in range(bounds[s], bounds[s + 1])], split or GEN_SPLIT)]
            outs = group_results(futs)
            cat = lambda name: [v for o in outs for v in (getattr(o, name, None) or [])]
            by_session = [{o.served_revision for o in outs[bounds[s]:bounds[s + 1]]} for s in range(len(sessions))]
            if any(len(x) > 1 for x in by_session):
                print(f"note: one step's requests were served by {sorted(set().union(*by_session))}", flush=True)
            return SimpleNamespace(
                token_ids=cat("token_ids"), logprobs=cat("logprobs"), finish_reasons=cat("finish_reasons"),
                top_logprob_ids=cat("top_logprob_ids"), top_logprobs=cat("top_logprobs"),
                routed_experts=cat("routed_experts"),
                served_revision=min(by_session[0]) if by_session[0] else None,
                served2=min(by_session[1]) if len(by_session) > 1 and by_session[1] else None)

        def generate(prompts, **kw):
            """Sample on the fleet. Mixed: the first half of the prompts on the first session, the
            second half on the second, at the same time; outputs come back in prompt order."""
            if EXTENDED:  # evaluation only (training samples through generate_groups): the BYOT sessions
                return generate_split(prompts, sessions=[g["key"] for g in FLEET if g["kind"] == "session"],
                                      split=GEN_SPLIT or 8, **kw)
            if GEN_SPLIT:
                return generate_split(prompts, **kw)
            if not SECOND_GPU:
                return ctx["session"].generate(token_ids=prompts, **kw)
            from types import SimpleNamespace
            half = len(prompts) // 2
            o1, o2 = group_results(daemon_futures([lambda: ctx["session"].generate(token_ids=prompts[:half], **kw),
                                                   lambda: ctx["session2"].generate(token_ids=prompts[half:], **kw)], 2))
            cat = lambda name: list(getattr(o1, name, None) or []) + list(getattr(o2, name, None) or [])
            return SimpleNamespace(
                token_ids=cat("token_ids"), logprobs=cat("logprobs"), finish_reasons=cat("finish_reasons"),
                top_logprob_ids=cat("top_logprob_ids"), top_logprobs=cat("top_logprobs"),
                routed_experts=cat("routed_experts"), served_revision=o1.served_revision,
                served2=o2.served_revision)

        def load_external(rev, deadline_s):
            """POST /load of `rev` to every external group (queued, returns at once): the operator-format
            manifest of the publisher's registers (RegisterTap), naming the policy (no credentials: the
            daemon reads the bucket with its own read-only key)."""
            manifest = ctx["tap"].manifest(rev, policy=policy)
            for ext in ctx["ext"].values():
                ext.submit_load(rev, manifest, deadline_s)

        def anchor():
            s = ctx["session_info"]
            # anchor_every (GPU_DAY_ANCHOR_EVERY): rl.policy takes it since SDK 0.36.0. A replica
            # that joins late replays the patches since the last anchor; both sessions start
            # at step-0000 and stay up for the run, so the bound only costs a long chain on a restart.
            handle = rl.policy(policy, storage=PolicyStorage(**bucket), work_dir=publish_dir,
                               anchor_every=ANCHOR_EVERY)
            if EXTERNAL:  # before the root, so step-0000's manifest is recorded too
                ctx["tap"] = RegisterTap()
                ctx["tap"].install(handle)
            t = time.time()
            handle.publish_anchor(weights, revision="step-0000")
            if EXTERNAL:  # the daemons load the anchor while the sessions do
                load_external("step-0000", EXT_ANCHOR_DEADLINE_S)
            PUBLISH_TIMES.attach(handle)  # after the root: the handle's snapshot exists only now
            PUBLISH_TIMES.take()
            print(f"anchor uploaded in {time.time() - t:.0f}s; waiting for the fleet to load it", flush=True)
            if BASE_MATCH:
                print(f"step 0 root: {step0_root(handle)}", flush=True)
            ctx["handle"] = handle
            try:
                wait_active("step-0000", timeout=ANCHOR_WAIT_S, anchor=True)
            except Exception as e:  # noqa: BLE001 (re-raised: a refused root stops the run)
                if BASE_MATCH and type(e).__name__ == "RevisionRejected":
                    raise SystemExit(
                        f"step-0000 refused with base match on ({str(e)[:300]}): the session image "
                        "may lack base-descriptor support or could not verify the base model. "
                        "Relaunch with GPU_DAY_BASE_MATCH=0") from e
                raise
            print(f"anchor Active {time.time() - t:.0f}s after publish", flush=True)
            wait = {"timeout": GEN_TIMEOUT} if GEN_TIMEOUT else {}
            ctx["session"] = harden_generate(rl.open_session(s["url"], s["token"], publisher=handle,
                                                             session_uid=s["sessionUid"], **wait), "session",
                                             stop=stop_event.is_set)
            if SECOND_GPU:
                s2 = ctx["session2_info"]
                ctx["session2"] = harden_generate(rl.open_session(s2["url"], s2["token"], publisher=handle,
                                                                  session_uid=s2["sessionUid"], **wait),
                                                  "session2", stop=stop_event.is_set)
            if THIRD_GPU:
                s3 = ctx["session3_info"]
                ctx["session3"] = harden_generate(rl.open_session(s3["url"], s3["token"], publisher=handle,
                                                                  session_uid=s3["sessionUid"], **wait),
                                                  "session3", stop=stop_event.is_set)

        rank0(anchor, limit_s=ANCHOR_WAIT_S + 3600)
        del weights
        if PIPELINE:  # after anchor(): outside PUBLISH_TIMES' wrapper, so `register` excludes the hold
            rank0(lambda: pipe.install(ctx["handle"]))

        if PROBE_LENGTHS:
            def probe_batch(length, k):
                """PROBE_PROMPTS prompts of about `length` tokens, PROBE_SAMPLES answers each at the
                anchor, one request per prompt (4 in flight) so no request nears the SDK timeout."""
                import concurrent.futures as cf
                files = ctx.get("probe_files") or ctx.setdefault("probe_files", code_files())
                prompts = [code_prompt(tok, files, length, j) for j in range(PROBE_PROMPTS)]
                t = time.time()
                with cf.ThreadPoolExecutor(4) as ex:
                    outs = list(ex.map(lambda j: ctx["session"].generate(
                        token_ids=[prompts[j]], n=PROBE_SAMPLES, max_tokens=PROBE_GEN, **sampling(1.0),
                        seed=SEED * 100_000 + k * 1_000 + j, revision="step-0000"), range(len(prompts))))
                seqs, plens, lps, cut = [], [], [], 0
                for j, out in enumerate(outs):
                    for ids, lp in zip(out.token_ids, out.logprobs):
                        seqs.append(prompts[j] + list(ids))
                        plens.append(len(prompts[j]))
                        lps.append(list(lp))
                    cut += sum(1 for r in out.finish_reasons if r == "length")
                return dict(seqs=seqs, plens=plens, sampler_lp=lps, gen_s=time.time() - t,
                            cut=cut / max(1, len(seqs)), prompt=statistics.fmean(len(x) for x in prompts),
                            answer=statistics.fmean(len(x) - p for x, p in zip(seqs, plens)))

            for k, length in enumerate(PROBE_LENGTHS, 1):
                batch = rank0(lambda: probe_batch(length, k))
                t = time.time()
                mm = probe_mismatch(model, batch, device)
                fwd_s = time.time() - t
                if rank == 0:
                    with open(METRICS, "a") as f:
                        f.write(json.dumps(dict(
                            step=k, kind="probe", ctx=length, prompt_tokens=batch["prompt"],
                            answer_tokens=batch["answer"], cut=batch["cut"], gen_s=batch["gen_s"],
                            train_s=fwd_s, t=time.time(), correction=CORRECTION, quant=QUANT, model=MODEL,
                            **mm)) + "\n")
                say(f"probe {k}/{len(PROBE_LENGTHS)}  context {batch['prompt']:.0f} tokens  "
                    f"{len(batch['seqs'])} answers, mean {batch['answer']:.0f} tokens, {batch['cut']:.0%} cut  "
                    f"k3 {mm['k3']:.2e}  k1 {mm['k1']:+.2e}  gap {mm['gap']:.4f}  clip {mm['clip']:.2%}  "
                    f"max|d| {mm['dmax']:.3f}  tokens {mm['tokens']}  gen {batch['gen_s']:.0f}s  "
                    f"fwd {fwd_s:.0f}s  peak {mm['peak_gib']:.1f} GiB  t {time.time():.0f}")
            return

        def evaluate(rev):
            """Greedy accuracy of revision `rev` on the fixed test problems.
            Waits for `rev` to be Active, then asserts the session serves it."""
            if not EVAL_EVERY:
                return
            t = time.time()
            wait_active(rev, timeout=WAIT_ACTIVE_S)
            prompts, rows = encode(evalset)
            greedy = sampling(0.0)
            out = (generate_split(prompts, sessions=ctx["eval_keys"], split=EVAL_SPLIT, n=1,
                                  max_tokens=MAX_TOKENS, seed=0, revision=rev, **greedy)
                   if EVAL_SPLIT else  # the eval sessions, one request per problem
                   generate(prompts, n=1, max_tokens=MAX_TOKENS, seed=0, revision=rev, **greedy)
                   if GEN_SPLIT else  # both sessions, one request per problem
                   ctx["session"].generate(token_ids=prompts, n=1, max_tokens=MAX_TOKENS,
                                           seed=0, revision=rev, **greedy))  # first session only
            texts = [tok.decode(ids, skip_special_tokens=True) for ids in out.token_ids]
            acc = statistics.fmean(TASK["reward"](txt, rows[i]) for i, txt in enumerate(texts))
            eval_s = time.time() - t
            print(f"eval {rev}: accuracy {acc:.3f} on {len(rows)} fixed {TASK_NAME} problems "
                  f"(greedy, served {out.served_revision}, {eval_s:.0f}s); "
                  f"{length_stats(out, texts)}", flush=True)
            for txt in texts[:2]:  # two fixed problems, to see how answers change over training
                print(f"   eval {rev} sample: {txt[-300:]!r}", flush=True)
            cut, mean_len = cut_and_length(out.token_ids, out.finish_reasons)
            with open(METRICS, "a") as f:  # kind "eval": readers of the step rows skip rows with a kind
                f.write(json.dumps(dict(
                    kind="eval", step=int(rev[5:]), revision=rev, accuracy=acc, problems=len(rows),
                    cut=cut, mean_len=mean_len,
                    no_answer=(sum(1 for x in texts if dapo_answer(x) is None) / max(1, len(texts))
                               if TASK_NAME == "dapo" else None),
                    sessions=ctx["eval_keys"] if EVAL_SPLIT else None, eval_s=eval_s, t=time.time(),
                    correction=CORRECTION, quant=QUANT, seed=SEED, model=MODEL)) + "\n")

        def evaluate_aime(rev):
            """GPU_DAY_AIME: AIME 2024 and 2025, AIME_N samples per problem at AIME_TEMP, on the
            eval sessions; mean accuracy over the samples and pass@AIME_N, per year."""
            t = time.time()
            wait_active(rev, timeout=WAIT_ACTIVE_S)
            for name, aime_rows in ctx["aime"].items():
                prompts, rows = encode(aime_rows, TASKS["dapo"]["prompt"])
                out = generate_split(prompts, sessions=ctx["eval_keys"], split=EVAL_SPLIT or 8, n=AIME_N,
                                     max_tokens=MAX_TOKENS, seed=0, revision=rev, **sampling(AIME_TEMP))
                scores = [dapo_reward(tok.decode(ids, skip_special_tokens=True),
                                      rows[i // AIME_N]["reward_model"]["ground_truth"])
                          for i, ids in enumerate(out.token_ids)]
                mean_acc = statistics.fmean(scores)
                pass_n = statistics.fmean(max(scores[g * AIME_N:(g + 1) * AIME_N]) for g in range(len(rows)))
                cut, mean_len = cut_and_length(out.token_ids, out.finish_reasons)
                print(f"aime {rev} {name}: mean@{AIME_N} {mean_acc:.3f}, pass@{AIME_N} {pass_n:.3f} on "
                      f"{len(rows)} problems (T {AIME_TEMP:g}, served {out.served_revision}); mean {mean_len:.0f} "
                      f"tokens, {cut:.0%} cut at {MAX_TOKENS}; {time.time() - t:.0f}s", flush=True)
                with open(METRICS, "a") as f:
                    f.write(json.dumps(dict(
                        kind="aime", set=name, step=int(rev[5:]), revision=rev, mean_acc=mean_acc,
                        pass_n=pass_n, n=AIME_N, temperature=AIME_TEMP, problems=len(rows), cut=cut,
                        mean_len=mean_len, sessions=ctx["eval_keys"], t=time.time(),
                        correction=CORRECTION, quant=QUANT, seed=SEED, model=MODEL)) + "\n")

        rank0(lambda: evaluate("step-0000"))
        if AIME:
            rank0(lambda: evaluate_aime("step-0000"))

        gate_streak = []  # GPU_DAY_GATE_PATIENCE: consecutive updates each sampler group was dropped
        group_skips = {}  # group/<name>/skipped_total

        def sample(k, src):
            """Batch k (prompts (k-1)*PROMPTS to k*PROMPTS, seed SEED*100_000 + k), every request pinned to
            `src`. It takes k, not the loop variable: with the pipeline it runs in the generation thread
            while the loop is a step behind. Every K3_SYNC_EVERY steps src is the trainer's
            current weights (lag 0, also with the pipeline), so that batch's k3 is pure mismatch."""
            prompts, rows = encode(data.select(range((k - 1) * PROMPTS, k * PROMPTS)))
            sync = k3_sync(k)
            opts = dict(n=N, max_tokens=MAX_TOKENS, **sampling(1.0), seed=SEED * 100_000 + k,
                        **({"return_routed_experts": True} if ROUTER_REPLAY else {}),
                        **({"top_logprobs": TOPK} if SC else {}))
            if EXTENDED:  # N groups; a skipped group's prompts are not sampled this batch
                out = generate_groups(FLEET, ctx, ctx.get("ext", {}), prompts, src, GEN_SPLIT, stop=stop_event.is_set,
                                      **opts)
                pidx = prompt_index(FLEET, out.served_groups, len(prompts), N)
                if len(pidx) != len(out.token_ids):
                    raise SystemExit(f"batch {k}: {len(out.token_ids)} answers for {len(pidx) // N} prompts x {N}")
            else:
                out = generate(prompts, revision=src, **opts)
                pidx = [i // N for i in range(len(out.token_ids))]
            heads = {}
            if SC:  # the sampler's top-k per token, padded to K with a mask
                hid, hq, hm = [], [], []
                for ids, r_ids, r_lp in zip(out.token_ids, out.top_logprob_ids, out.top_logprobs):
                    if len(r_ids) != len(ids):
                        raise SystemExit(f"{len(ids)} tokens but {len(r_ids)} top-k rows")
                    width = max(1, max((len(r) for r in r_ids), default=1))
                    hid.append([list(r) + [0] * (width - len(r)) for r in r_ids])
                    hq.append([[safe_prob(x) for x in lps]
                               + [0.0] * (width - len(lps)) for lps in r_lp])
                    hm.append([[1.0] * len(r) + [0.0] * (width - len(r)) for r in r_ids])
                heads = dict(head_ids=hid, head_q=hq, head_m=hm)
            rewards = [TASK["reward"](tok.decode(ids, skip_special_tokens=True), rows[pidx[i]])
                       for i, ids in enumerate(out.token_ids)]
            lens = [len(ids) for ids in out.token_ids]
            truncated = [r == "length" for r in out.finish_reasons]
            # GPU_DAY_OVERLONG: none gives the advantages and normaliser this trainer always had.
            adv, kept, shaped = group_advantages(rewards, lens, truncated)
            seqs = [prompts[pidx[i]] + list(ids) for i, ids in enumerate(out.token_ids)]
            half = len(seqs) // 2  # mixed fleet: the first session sampled the first half
            cut, mean_len = cut_and_length(out.token_ids, out.finish_reasons)
            halves = [(out.token_ids[:half], out.finish_reasons[:half]),
                      (out.token_ids[half:], out.finish_reasons[half:])]
            ext = {}
            if EXTENDED:  # per group, in FLEET order (None for a skipped group)
                gof = out.group_of
                sel = lambda xs, g: [x for x, y in zip(xs, gof) if y == g]  # noqa: E731
                per = [(sel(out.token_ids, g["index"]), sel(out.finish_reasons, g["index"])) for g in FLEET]
                ext = dict(group=gof, served_groups=out.served_groups, skipped=out.skipped,
                           group_timing=out.group_timing,
                           reward_halves=[statistics.fmean(r) if (r := sel(rewards, g["index"])) else None
                                          for g in FLEET],
                           cut_halves=[cut_and_length(*h)[0] if h[0] else None for h in per],
                           len_halves=[cut_and_length(*h)[1] if h[0] else None for h in per])
            res = dict(seqs=seqs, plens=[len(prompts[pidx[i]]) for i in range(len(seqs))],
                        sampler_lp=[list(lp) for lp in out.logprobs], adv=adv,
                        ntok=max(1, sum(n_tok for n_tok, k in zip(lens, kept) if k)),
                        kept=kept,  # which samples count in ntok (the gate takes its drops out)
                        reward=statistics.fmean(rewards), served=out.served_revision,
                        served2=getattr(out, "served2", None),
                        # reward on each session's half (mixed fleet), to compare the two GPU types
                        reward_halves=[statistics.fmean(rewards[:len(rewards) // 2]),
                                       statistics.fmean(rewards[len(rewards) // 2:])] if SECOND_GPU else None,
                        group=[0] * half + [1] * (len(seqs) - half) if SECOND_GPU else None,
                        cut=cut, mean_len=mean_len,
                        cut_halves=[cut_and_length(*h)[0] for h in halves] if SECOND_GPU else None,
                        len_halves=[cut_and_length(*h)[1] for h in halves] if SECOND_GPU else None,
                        overlong_masked=sum(1 for k in kept if not k),
                        reward_shaped=statistics.fmean(shaped) if OVERLONG == "soft" else None,
                        lengths=length_stats(out), rewards=rewards, synced=bool(sync),
                        # int16 keeps the broadcast to the other ranks small.
                        routing=[r.to_numpy().astype("int16") for r in out.routed_experts]
                        if ROUTER_REPLAY else None,
                        routing_layers=out.routed_experts[0].layers if ROUTER_REPLAY else None,
                        routing_missing=sum(r.missing for r in out.routed_experts)
                        if ROUTER_REPLAY else None, **heads)
            res.update(ext)  # EXTENDED: the per-group lists replace the two-session ones
            return res

        def train(step, batch):
            """The update, on every rank (every rank takes the same branch: the norm is global)."""
            t_train = time.time()
            opt.zero_grad(set_to_none=True)
            mm = grpo_backward(model, batch, device)
            fwdbwd_s = time.time() - t_train  # profile: forward + backward (+ the offload copies)
            opt_s, finite = 0.0, True
            if mm["gate_skipped_update"]:
                # Every sampler group (or sequence) out of tolerance: no gradient, no optimizer step.
                # The step still publishes on schedule (the same weights), so a sync step, an eval
                # and the last step find the revision they wait for.
                gnorm = torch.zeros((), device=device)
                say(f"step {step:3d}  GATE: update skipped, nothing within {GATE_STAT} {GATE_TAU:.2e} ("
                    + ", ".join(f"group {g['group']} {g['value']:.2e}" for g in mm["gate_drop"]) + ")")
            else:
                gnorm = grad_norm(model)  # global norm: every rank takes the same branch
                if not torch.isfinite(gnorm):
                    # Never take a non-finite step, but publish (when due) the unchanged weights as step-N,
                    # like a gate-skipped update. Skipping the publish would leave a K3 sync step waiting
                    # for a missing revision and make a pipelined next batch lag 2. opt.step() did not run,
                    # so nothing non-finite is published (the SDK refuses NaN/Inf anyway: NonFiniteWeights).
                    finite = False
                    say(f"step {step:3d}  non-finite gradient: no optimizer step; the unchanged weights "
                        f"publish as step-{step:04d}")
                else:
                    t_opt = time.time()
                    opt.step()
                    opt_s = time.time() - t_opt  # profile: the optimizer step (on the host with CPU offload)
            train_s = time.time() - t_train
            if GATE != "off":  # GPU_DAY_GATE_PATIENCE: a session that stays out is worth a look
                fleet = [(f"{SESSION_GPU} {QUANT}", "session_info")]
                fleet += [(f"{SECOND_GPU} {SECOND_QUANT}", "session2_info")] if SECOND_GPU else []
                fleet += [(f"{THIRD_GPU} {THIRD_QUANT}", "session3_info")] if THIRD_GPU else []
                fleet += [(f"external {e['name']}", "-") for e in EXTERNAL]
                for g in gate_streaks(gate_streak, mm["gate_drop"]):
                    gpu, key = fleet[g]
                    uid = ctx.get(key, {}).get("sessionUid")  # rank 0's (the only rank that prints)
                    say(f"GATE: session {g} ({gpu}{', ' + uid if uid else ''}) out of tolerance "
                        f"{gate_streak[g]} updates ({GATE_STAT} {mm['gate_drop'][g]['value']:.2e} > {GATE_TAU:.2e})")
            return dict(mm=mm, gnorm=gnorm, finite=finite, fwdbwd_s=fwdbwd_s, opt_s=opt_s, train_s=train_s)

        def extra_of(batch, mm):
            return (f"  out-band {mm['outside']:.2%}"
                    + (f"  entropy {mm['entropy']:.3f}" if mm["entropy"] is not None else "")
                    + (f"  {batch['overlong_masked']} cut masked" if OVERLONG == "mask" else "")
                    + (f"  shaped reward {batch['reward_shaped']:.3f}" if OVERLONG == "soft" else "")
                    + (f"  k3 halves {mm['k3_halves'][0]:.2e}/{mm['k3_halves'][1]:.2e}" if SECOND_GPU and not EXTENDED
                       else "  k3 groups " + "/".join(
                           f"{g['name']} " + (f"{mm['k3_halves'][g['index']]:.2e}" if mm["tokens_halves"][g["index"]]
                                              else "skipped") for g in FLEET) if EXTENDED else "")
                    + (f"  gate {GATE} dropped {mm['gate_seq_dropped']} seqs"
                       + (" (groups " + "/".join("x" if g["dropped"] else "-" for g in mm["gate_drop"]) + ")"
                          if GATE == "group" else "")
                       + (", update skipped" if mm["gate_skipped_update"] else "") if GATE != "off" else ""))

        def record(step, batch, tr, lag, due):
            """The step's metrics row (rank 0), and its line when it is not published."""
            mm, gnorm = tr["mm"], tr["gnorm"]
            lag2 = lag if batch.get("served2") else None  # both halves are pinned to the same src
            if rank == 0:
                with open(METRICS, "a") as f:
                    f.write(json.dumps(dict(
                        step=step, reward=batch["reward"], served=batch["served"], lag=lag, sync=batch["synced"],
                        published=bool(due),
                        gnorm=None if mm["gate_skipped_update"] or not tr["finite"] else gnorm.item(),
                        k3=mm["k3"], k1=mm["k1"],
                        gap=mm["gap"], sampler_clip=mm["clip"], masked=mm["masked"], center=mm["center"],
                        dmax=mm["dmax"], correction=CORRECTION, quant=QUANT, seed=SEED, model=MODEL,
                        second_gpu=SECOND_GPU or None, second_quant=SECOND_QUANT if SECOND_GPU else None,
                        served2=batch.get("served2"), lag2=lag2, reward_halves=batch.get("reward_halves"),
                        gen_s=batch["gen_s"], train_s=tr["train_s"],
                        # GPU_DAY_PIPELINE: the loop's mode, whether this batch was generated during the
                        # step before (lag 1), the revision every request was pinned to, how long the
                        # trainer waited for the batch, and a non-finite step (published unchanged).
                        pipeline=PIPELINE, pipelined=batch["pipelined"], src=batch["src"],
                        wait_batch_s=batch["wait_batch_s"], nonfinite=not tr["finite"],
                        # Per sampler group (halves: first session, second session)
                        # mismatch, the share of tokens with ratio outside [BAND_LO, BAND_HI], lengths,
                        # the overlong handling and the trainer's token entropy.
                        k3_halves=mm["k3_halves"], k1_halves=mm["k1_halves"], outside=mm["outside"],
                        outside_halves=mm["outside_halves"], tokens=mm["tokens"],
                        tokens_halves=mm["tokens_halves"], cut=batch["cut"], mean_len=batch["mean_len"],
                        cut_halves=batch["cut_halves"], len_halves=batch["len_halves"],
                        overlong=OVERLONG, overlong_masked=batch["overlong_masked"],
                        reward_shaped=batch["reward_shaped"], entropy=mm["entropy"],
                        neutral_sampling=NEUTRAL_SAMPLING, ntok=batch["ntok"],
                        # the tolerance gate (GPU_DAY_GATE): per group dropped or not and its mismatch,
                        # sequences and tokens left out, the normaliser used, a skipped update
                        gate=GATE, gate_tau=mm["gate_tau"], gate_stat=mm["gate_stat"],
                        gate_drop=mm["gate_drop"], gate_seq_dropped=mm["gate_seq_dropped"],
                        gate_tokens_dropped=mm["gate_tokens_dropped"], gate_ntok=mm["gate_ntok"],
                        gate_skipped_update=mm["gate_skipped_update"],
                        gate_streak=list(gate_streak) if GATE != "off" else None,
                        # More than one sampler group: per group (FLEET order), group/<name>/<metric>.
                        **(group_metrics(FLEET, batch.get("group") or [], batch["rewards"], mm, lag,
                                         skipped=batch.get("skipped"),
                                         extra=batch.get("group_timing"), prev_skips=group_skips)
                           if MULTI else {}),
                        **({"served_groups": batch.get("served_groups")} if EXTENDED else {}))) + "\n")
            if not due:
                say(f"step {step:3d}  reward {batch['reward']:.3f}  grad-norm {gnorm.item():.3f}  not published "
                    f"(every {PUBLISH_EVERY}; samples from {batch['served']}, lag {lag})  k3 {mm['k3']:.2e}  "
                    f"gen {batch['gen_s']:.0f}s  train {tr['train_s']:.0f}s  mean {batch['mean_len']:.0f} tokens, "
                    f"{batch['cut']:.0%} cut{extra_of(batch, mm)}")

        def publish(step, weights):
            """step-N through publish_retrying; True when the SDK promoted it to an anchor (every
            anchor_every patches, or after a Rejected parent, then it resets its patch count): that full
            load is waited for under the direct-fetch tripwire, even without GEN_SPLIT."""
            try:
                publish_retrying(ctx["session"], rl, policy, weights, f"step-{step:04d}")
            except NonFiniteWeights as e:
                raise SystemExit(f"step {step}: {e}")
            if EXTERNAL:  # every external group loads step-N while the sessions activate it
                load_external(f"step-{step:04d}", EXT_LOAD_DEADLINE_S)
            return getattr(ctx["handle"], "_patches_since_anchor", None) == 0

        def report(step, batch, tr, lag, times):
            """The published step's lines (rank 0). `gen` is the time the trainer waited for its batch;
            with the pipeline the batch's own generation ran during the step before (`pipeline:` part)."""
            mm, gnorm = tr["mm"], tr["gnorm"]
            print(f"step {step:3d}  reward {batch['reward']:.3f}  grad-norm {gnorm.item():.3f}  "
                  f"publish {times['publish_s']:.0f}s  (samples from {batch['served']}; "
                  f"{batch['lengths']})", flush=True)
            piped = ""
            if PIPELINE:
                piped = (f"  | pipeline: batch {step} from {batch['src']} "
                         + (f"(prefetched, gen {times['gen_s']:.0f}s during step {step - 1})" if batch["pipelined"]
                            else "(drained, lag 0)")
                         + (f"; batch {step + 1} gen {times['next_gen_s']:.0f}s, {times['overlap_s']:.0f}s of it "
                            f"overlapped with train+gather+publish, hold {times['hold_s']:.0f}s"
                            if times["next_gen_s"] is not None else
                            f"; batch {step + 1} not prefetched (K3 sync step or end)"))
            print(f"time step {step:3d}  gen {times['wait_batch_s']:.0f}s  train {times['train_s']:.0f}s  "
                  f"gather {times['gather_s']:.0f}s  publish {times['publish_s']:.0f}s  total {times['total_s']:.0f}s"
                  + (f"  active {times['active_s']:.0f}s" if GEN_SPLIT or PIPELINE else "") + piped, flush=True)
            pt = PUBLISH_TIMES.take()
            print(f"profile step {step:3d}  fwd+bwd {tr['fwdbwd_s']:.0f}s  opt {tr['opt_s']:.0f}s  "
                  f"encode {pt['encode']:.0f}s  upload {pt['upload']:.0f}s  register {pt['register']:.0f}s  "
                  + (f"hold {times['hold_s']:.0f}s  " if PIPELINE else "")
                  + f"other publish {max(0.0, times['publish_s'] - sum(pt.values()) - times['hold_s']):.0f}s",
                  flush=True)
            print(f"mismatch step {step:3d}  lag {lag}{' (synced)' if batch['synced'] else ''}  "
                  f"k3 {mm['k3']:.2e}  k1 {mm['k1']:+.2e}  clip {mm['clip']:.2%}  "
                  f"max|d| {mm['dmax']:.3f}  tokens {mm['tokens']}"
                  + (f"  r3 flips {mm['r3_flips']:.3%}  r3 missing rows {batch['routing_missing']}"
                     if ROUTER_REPLAY else "") + extra_of(batch, mm), flush=True)
            if PIPELINE:  # kind "pipeline": readers of the step rows skip rows with a kind
                with open(METRICS, "a") as f:
                    f.write(json.dumps(dict(kind="pipeline", step=step, src=batch["src"],
                                            pipelined=batch["pipelined"], lag=lag, **times, t=time.time(),
                                            correction=CORRECTION, quant=QUANT, seed=SEED, model=MODEL)) + "\n")
            if RECORD:
                record_batch(step, lag, mm, gnorm.item(), batch)

        from types import SimpleNamespace
        ended = run_steps(SimpleNamespace(
            pipe=pipe, clock=time.time, rank0=rank0, ensure_active=ensure_active, sample=sample,
            train=train, record=record, gather=lambda: gather_bf16(model, names), publish=publish,
            wait_active=lambda rev, anchor=False: wait_active(rev, timeout=WAIT_ACTIVE_S, anchor=anchor),
            report=report, evaluate=evaluate, evaluate_aime=evaluate_aime,
            deadline_cut=(lambda step: deadline_cut(step, time.time())) if RUN_DEADLINE_S else None,
            on_deadline=lambda step, why: deadline_stop(step, why, METRICS)))
        if rank == 0 and ended["stop_reason"] == "completed":  # the planned end (a deadline stop has its marker)
            write_stop_marker(METRICS, ended["last_step"], "steps")
        say(f"run ended after step {ended['last_step']} of {ended['planned_steps']} ({ended['stop_reason']}); "
            f"{(time.time() - RUN_T0) / 3600:.2f} h since the trainer started")

        rank0(lambda: print("usage:", ctx["session"].usage(), flush=True))
        if SECOND_GPU:
            rank0(lambda: print("usage (second session):", ctx["session2"].usage(), flush=True))
        if THIRD_GPU:
            rank0(lambda: print("usage (third session):", ctx["session3"].usage(), flush=True))
        if EXTERNAL:
            rank0(lambda: print("external groups: " + "; ".join(
                f"{n}: {e.loads_failed} failed loads, tunnel reopened {ctx['tunnels'][n].reconnects} times, "
                f"{group_skips.get(n, 0)} skipped batches" for n, e in ctx["ext"].items()), flush=True))
    finally:
        def cleanup():
            if os.path.exists(METRICS) and os.path.getsize(METRICS) > 0:
                key = metrics_key()
                try:
                    import boto3
                    from botocore.config import Config
                    boto3.client("s3", endpoint_url=bucket["endpoint"], region_name="auto",
                                 aws_access_key_id=bucket["access_key_id"],
                                 aws_secret_access_key=bucket["secret_access_key"],
                                 config=Config(request_checksum_calculation="when_required",
                                               response_checksum_validation="when_required")).upload_file(
                        METRICS, bucket["bucket"], key)
                    print(f"metrics uploaded to s3://{bucket['bucket']}/{key}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"metrics upload failed: {e}", flush=True)
            uids, left = cleanup_resources(ctx, rl, policy)
            if left:
                print(f"cleanup incomplete: {', '.join(left)} may still be up", flush=True)
            else:
                pol_msg = f" and policy {policy} deleted" if ctx.get("policy_created") else ""
                print(f"cleaned up: session(s) {', '.join(uids) or '-'}{pol_msg}", flush=True)

        if rank == 0:
            # The stop event first, so the generation thread sends and retries nothing more and the
            # register hook aborts; the thread is joined after the deletes.
            shutdown(stop_event, pipe, cleanup)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
