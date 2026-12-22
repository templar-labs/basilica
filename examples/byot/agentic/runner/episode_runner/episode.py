"""One agentic episode: a sandbox from the task image, a multi-turn bash loop on one session, the
patch, the grade, and the token-level record the trainer needs."""
from __future__ import annotations

import asyncio
import re
import time
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any

from . import tools
from .chat import ChatFormat, Tokens
from .grade import Grade, Task, capture_base, config_files_touched, extract_patch, grade
from .sandbox import SandboxProvider

_TRANSIENT = re.compile(r"HTTP 50[234]|HTTP 429|unreachable|timed out|EngineFault|Unavailable", re.I)


@dataclass
class EpisodeConfig:
    max_context: int = 262_144  # prompt + every turn, in tokens
    max_turn_tokens: int = 32_768  # one reply
    min_turn_tokens: int = 1_024  # end the episode when less than this is left
    max_turns: int = 500
    max_format_errors: int = 3  # in a row
    max_episode_s: float = 7_200
    cmd_timeout_s: float = 60
    max_output_bytes: int = 16_384
    temperature: float = 1.0
    top_p: float | None = None
    top_k: int | None = None
    top_logprobs: int | None = None  # SC needs the sampler's top-k (7.3 raises the session cap)
    # Sent with every request. A vLLM started without --generation-config vllm fills omitted fields from
    # the checkpoint's generation_config.json (Qwen3-Coder: top-p 0.8, top-k 20, repetition penalty 1.05),
    # so pin the neutral values explicitly; NEUTRAL_SAMPLING below.
    extra_sampling: dict = field(default_factory=dict)
    stop_at_tool_call: bool = True  # stop at </tool_call>; the runner closes the turn itself
    grade_unsubmitted: bool = False  # mini-swe-agent: an episode that hits a limit scores 0
    rollout_network: str = "none"
    grading_network: str = "none"  # "internet" matches MiMo and SWE-bench Pro, whose verifiers may fetch packages
    session_retries: int = 3
    system_prompt: str = tools.SYSTEM_PROMPT
    instance_template: str = tools.INSTANCE_TEMPLATE  # str.format: {problem_statement}, {workdir}
    format_error_template: str = tools.PROMPT_SETS["terse"]["format_error_template"]  # {error}
    length_error_template: str | None = None  # shown instead when a reply was cut at max tokens


# vLLM's own neutral values, for samplers that may apply a checkpoint's generation_config defaults.
NEUTRAL_SAMPLING = {"top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                    "presence_penalty": 0.0, "frequency_penalty": 0.0}


@dataclass
class Turn:
    start: int  # the sampled tokens are ids[start:end]
    end: int
    logprobs: list[float]
    topk_ids: list | None
    topk_logprobs: list | None
    revision: str | None
    replica: str | None
    finish_reason: str | None
    gen_s: float
    command: str | None = None
    exit_code: int | None = None
    timed_out: bool = False
    exec_s: float = 0.0
    error: str | None = None  # the format error shown to the model


@dataclass
class Episode:
    task_id: str
    member: int  # index in the task's group
    session: str
    sampler_group: str
    ids: list[int] = field(default_factory=list)
    prompt_len: int = 0
    turns: list[Turn] = field(default_factory=list)
    end_reason: str = ""  # submitted | format_errors | turn_limit | context_limit | time_limit | sandbox_error | session_error | runner_error | testbed_error
    reward: float | None = None  # None: excluded from training (infrastructure failure)
    grade: Grade | None = None
    patch: bytes = b""
    base: str = ""  # the commit the rollout started from (the patch is taken against it)
    seconds: float = 0.0
    error: str | None = None

    @property
    def usable(self) -> bool:
        return self.reward is not None

    def loss_mask(self) -> list[int]:
        """1 on sampled tokens, 0 on the prompt, template tokens and tool output."""
        mask = [0] * len(self.ids)
        for t in self.turns:
            mask[t.start:t.end] = [1] * (t.end - t.start)
        return mask

    def sampler_logprobs(self) -> list[float]:
        """Aligned with ``ids``; 0.0 where the mask is 0."""
        lp = [0.0] * len(self.ids)
        for t in self.turns:
            lp[t.start:t.end] = t.logprobs
        return lp

    def revisions(self) -> list[tuple[int, int, str | None]]:
        """``(start, end, revision)`` per turn: which policy version sampled which tokens."""
        return [(t.start, t.end, t.revision) for t in self.turns]

    def summary(self) -> dict:
        gen = sum(t.end - t.start for t in self.turns)
        return dict(task=self.task_id, member=self.member, session=self.session, group=self.sampler_group,
                    end=self.end_reason, reward=self.reward, grade=self.grade.status if self.grade else None,
                    turns=len(self.turns), tokens=len(self.ids), generated=gen, seconds=round(self.seconds, 1),
                    gen_s=round(sum(t.gen_s for t in self.turns), 1),
                    exec_s=round(sum(t.exec_s for t in self.turns), 1),
                    revisions=sorted({t.revision for t in self.turns if t.revision}),
                    # Rewarded patches that edit test configuration, for review (reward hacking).
                    config_files=config_files_touched(self.patch) if self.reward else [])


@dataclass
class SessionSlot:
    """A sampling session and the sampler group its tokens are attributed to (precision and
    accelerator, for per-group mismatch statistics)."""
    name: str
    client: Any  # basilica.session.RlSessionClient
    sampler_group: str
    weight: float = 1.0  # relative capacity, for placing groups
    inflight: int = 0


class EpisodeRunner:
    def __init__(self, cfg: EpisodeConfig, tok, provider: SandboxProvider, executor: Executor, job: str):
        self.cfg, self.provider, self.executor, self.job = cfg, provider, executor, job
        self.retry_base_s = 30.0
        self.tok = Tokens(tok)
        self.fmt = ChatFormat.from_tokenizer(tok, [tools.BASH_TOOL])
        self.hf_tok = tok
        self.im_end = self.tok.id("<|im_end|>")
        self.tool_call_end = self.tok.id("</tool_call>")
        self.stop_ids = [i for i in (self.im_end, self.tool_call_end if cfg.stop_at_tool_call else None)
                         if i is not None]
        self._close = self.tok.template(self.fmt.turn_close)
        self._close_after_end = self.tok.template(self.fmt.turn_close[len("<|im_end|>"):])

    def prompt_ids(self, task: Task) -> list[int]:
        msgs = [{"role": "system", "content": self.cfg.system_prompt},
                {"role": "user", "content": self.cfg.instance_template.format(
                    problem_statement=task.problem_statement, workdir=task.workdir)}]
        # Render to text and encode it ourselves: apply_chat_template(tokenize=True) returns a list
        # in transformers 4.x and a BatchEncoding in 5.x.
        text = self.hf_tok.apply_chat_template(msgs, tools=[tools.BASH_TOOL], tokenize=False,
                                               add_generation_prompt=True)
        ids = self.tok.template(text)
        if not all(isinstance(i, int) for i in ids):
            raise TypeError("prompt token ids are not integers")
        return ids

    async def run(self, task: Task, member: int, slot: SessionSlot, seed: int) -> Episode:
        cfg = self.cfg
        ep = Episode(task.instance_id, member, slot.name, slot.sampler_group)
        t0 = time.monotonic()
        ep.ids = self.prompt_ids(task)
        ep.prompt_len = len(ep.ids)
        try:
            sb = await self.provider.create(image=task.image, job=self.job, task=task.instance_id,
                                            workdir=task.workdir, network=cfg.rollout_network, cpu=task.cpu,
                                            memory_gib=task.memory_gib, lifetime_s=int(cfg.max_episode_s) + 1800)
        except Exception as e:  # noqa: BLE001 (any create failure is infrastructure)
            ep.end_reason, ep.error = "sandbox_error", f"create: {e}"
            ep.seconds = time.monotonic() - t0
            return ep
        traj = slot.client.trajectory("allow_switch")
        try:
            try:
                ep.base = await capture_base(sb)
            except Exception as e:  # noqa: BLE001 (an image without a git work tree is a broken task)
                ep.end_reason, ep.error = "sandbox_error", f"base: {type(e).__name__}: {e}"
                return ep
            try:
                await self._loop(ep, sb, traj, seed, t0)
            except Exception as e:  # noqa: BLE001 (a bug here must not pass as a model failure)
                ep.end_reason, ep.error = "runner_error", f"{type(e).__name__}: {e}"
                return ep
            if ep.end_reason in ("sandbox_error", "session_error"):
                return ep
            if ep.end_reason == "submitted" or cfg.grade_unsubmitted:
                try:
                    ep.patch = await extract_patch(sb, ep.base)
                except Exception as e:  # noqa: BLE001
                    ep.end_reason, ep.error = "sandbox_error", f"patch: {type(e).__name__}: {e}"
                    return ep
        finally:
            try:
                await sb.delete()
            except Exception:  # noqa: BLE001 (delete_job at the next start catches leftovers)
                pass
            ep.seconds = time.monotonic() - t0
        if ep.end_reason != "submitted" and not cfg.grade_unsubmitted:
            ep.reward = 0.0
            return ep
        try:
            ep.grade = await grade(self.provider, task, ep.patch, job=self.job, network=cfg.grading_network)
            if ep.grade.infrastructure:
                # A broken testbed, not the agent's failure: excluded (the pool re-runs the group,
                # then skips the task), never trained on as a 0.
                ep.end_reason, ep.error = "testbed_error", f"grade: {ep.grade.status}: {ep.grade.output_tail[-300:]}"
            else:
                ep.reward = ep.grade.reward
        except Exception as e:  # noqa: BLE001
            ep.end_reason, ep.error = "sandbox_error", f"grade: {type(e).__name__}: {e}"
        ep.seconds = time.monotonic() - t0
        return ep

    async def _loop(self, ep: Episode, sb, traj, seed: int, t0: float) -> None:
        cfg = self.cfg
        format_errors = 0
        for k in range(cfg.max_turns):
            if time.monotonic() - t0 > cfg.max_episode_s:
                ep.end_reason = "time_limit"
                return
            budget = min(cfg.max_turn_tokens, cfg.max_context - len(ep.ids))
            if budget < cfg.min_turn_tokens:
                ep.end_reason = "context_limit"
                return
            try:
                turn = await self._generate(ep, traj, budget, (seed * 1_000 + k) % (2**31 - 1))
            except Exception as e:  # noqa: BLE001
                ep.end_reason, ep.error = "session_error", f"{type(e).__name__}: {str(e)[:300]}"
                return
            ep.turns.append(turn)
            text = self.tok.decode(ep.ids[turn.start:turn.end])
            try:
                cmd = tools.bash_command(text)
            except tools.ParseError as e:
                format_errors += 1
                turn.error = str(e)
                if format_errors >= cfg.max_format_errors:
                    ep.end_reason = "format_errors"
                    return
                self._append_close(ep)
                ep.ids += self.tok.template(self.fmt.user_open)
                msg = cfg.format_error_template.format(error=e)
                if turn.finish_reason == "length" and cfg.length_error_template:
                    msg = cfg.length_error_template
                ep.ids += self.tok.plain(msg)
                ep.ids += self.tok.template(self.fmt.user_close)
                continue
            format_errors = 0
            turn.command = cmd
            t = time.monotonic()
            try:
                r = await sb.exec(cmd, timeout_s=cfg.cmd_timeout_s, max_output_bytes=cfg.max_output_bytes)
            except Exception as e:  # noqa: BLE001
                ep.end_reason, ep.error = "sandbox_error", f"exec: {type(e).__name__}: {e}"
                return
            turn.exec_s, turn.exit_code, turn.timed_out = time.monotonic() - t, r.exit_code, r.timed_out
            if not r.timed_out and tools.is_submit(r.output):
                ep.end_reason = "submitted"
                return
            self._append_close(ep)
            ep.ids += self.tok.template(self.fmt.tool_open)
            ep.ids += self.tok.plain(tools.observation(r.exit_code, r.output, r.timed_out, r.dropped_bytes,
                                                       cfg.cmd_timeout_s))
            ep.ids += self.tok.template(self.fmt.tool_close)
        ep.end_reason = "turn_limit"

    def _append_close(self, ep: Episode) -> None:
        """Close the assistant turn as the template does; a turn that already ended with
        ``<|im_end|>`` (sampled) only gets the newline after it."""
        last = ep.turns[-1]
        ended = last.end > last.start and ep.ids[last.end - 1] == self.im_end
        ep.ids += self._close_after_end if ended else self._close

    async def _generate(self, ep: Episode, traj, budget: int, seed: int) -> Turn:
        cfg = self.cfg
        kw: dict = dict(token_ids=list(ep.ids), max_tokens=budget, temperature=cfg.temperature, seed=seed,
                        return_serving_info=True)
        if self.stop_ids:
            kw["stop_token_ids"] = self.stop_ids
        if cfg.top_p is not None:
            kw["top_p"] = cfg.top_p
        if cfg.top_k is not None:
            kw["top_k"] = cfg.top_k
        if cfg.top_logprobs:
            kw["top_logprobs"] = cfg.top_logprobs
        for key, value in cfg.extra_sampling.items():
            kw.setdefault(key, value)
        loop = asyncio.get_running_loop()
        attempt = 0
        while True:
            t = time.monotonic()
            try:
                out = await loop.run_in_executor(self.executor, lambda: traj.generate(**kw))
            except Exception as e:  # noqa: BLE001 (re-raised unless transient)
                attempt += 1
                if attempt > cfg.session_retries or not _TRANSIENT.search(f"{type(e).__name__} {e}"):
                    raise
                # The failed call recorded no turn, so the trajectory stays consistent.
                await asyncio.sleep(self.retry_base_s * attempt)
                continue
            break
        gen_s = time.monotonic() - t
        ids, lps = list(out.token_ids[0] or []), list(out.logprobs[0] or [])
        if len(ids) != len(lps):
            raise RuntimeError(f"session returned {len(ids)} tokens but {len(lps)} logprobs")
        start = len(ep.ids)
        ep.ids += ids
        return Turn(start, len(ep.ids), lps,
                    out.top_logprob_ids[0] if out.top_logprob_ids else None,
                    out.top_logprobs[0] if out.top_logprobs else None,
                    out.served_revision, getattr(out, "replica", None),
                    out.finish_reasons[0] if out.finish_reasons else None, gen_s)
