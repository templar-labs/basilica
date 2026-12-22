"""The async pool: keeps about ``max_episodes`` episodes in flight, runs a task's group of
trajectories on one session, and hands a group to the trainer once every member is graded.

There is no staleness limit: a group sampled under older revisions is still handed over (the
per-turn revisions are recorded for the trainer to report or weight). Groups complete out of
order; the resumable state records which groups were started but not yet handed over, and a
restart runs those again from scratch.
"""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .episode import Episode, EpisodeConfig, EpisodeRunner, SessionSlot
from .grade import Task
from .sandbox import SandboxProvider


@dataclass
class PoolConfig:
    group_size: int = 8
    max_episodes: int = 1_024  # in flight across all sessions
    member_retries: int = 2  # re-runs of a member that failed on infrastructure
    group_retries: int = 2  # re-runs of a dropped group before its task is skipped
    seed: int = 0
    gen_threads: int = 1_024  # blocking session calls in flight (the SDK client is synchronous)
    # Start at most this many new groups (re-runs of dropped groups do not count); None: no limit.
    # A synchronous trainer sets it to one update's groups, so nothing samples past the update.
    max_new_groups: int | None = None


@dataclass
class Group:
    index: int  # position in the task stream (epoch * len(tasks) + i)
    task: Task
    episodes: list[Episode]
    session: str
    dropped_members: int = 0
    started: float = 0.0
    finished: float = 0.0

    @property
    def rewards(self) -> list[float]:
        return [e.reward for e in self.episodes if e.reward is not None]

    @property
    def informative(self) -> bool:
        """At least two different rewards: a group-mean advantage is not all zero."""
        return len(set(self.rewards)) > 1


@dataclass
class PoolState:
    seed: int
    next_index: int = 0  # the next group to start
    pending: list[int] = field(default_factory=list)  # started, not handed over

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, s: str) -> "PoolState":
        return cls(**json.loads(s))


class EpisodePool:
    def __init__(self, cfg: PoolConfig, ecfg: EpisodeConfig, tok, provider: SandboxProvider,
                 sessions: list[SessionSlot], tasks: list[Task], job: str, state: PoolState | None = None,
                 log=print):
        if not sessions or not tasks:
            raise ValueError("need at least one session and one task")
        self.cfg, self.provider, self.sessions, self.tasks, self.job, self.log = cfg, provider, sessions, tasks, job, log
        self.executor = ThreadPoolExecutor(cfg.gen_threads, thread_name_prefix="gen")
        self.runner = EpisodeRunner(ecfg, tok, provider, self.executor, job)
        self.state = state or PoolState(seed=cfg.seed)
        self._order: dict[int, list[int]] = {}
        self.done: asyncio.Queue[Group] = asyncio.Queue()
        self.inflight = 0
        self.stats = dict(groups=0, dropped_groups=0, skipped_tasks=0, episodes=0, excluded=0)
        self._stop = asyncio.Event()
        self._todo: list[int] = list(self.state.pending)  # groups to run (again) before new ones
        self._drops: dict[int, int] = {}

    def task_at(self, index: int) -> Task:
        epoch, i = divmod(index, len(self.tasks))
        if epoch not in self._order:
            order = list(range(len(self.tasks)))
            random.Random(self.state.seed * 1_000_003 + epoch).shuffle(order)
            self._order = {epoch: order}  # keep one epoch's order
        return self.tasks[self._order[epoch][i]]

    def pick_session(self) -> SessionSlot:
        return min(self.sessions, key=lambda s: (s.inflight / s.weight, s.name))

    async def run(self) -> None:
        """Fill the pool until :meth:`stop`; completed groups go to ``self.done``."""
        n = await self.provider.delete_job(self.job)
        if n:
            self.log(f"pool: deleted {n} sandboxes left by an earlier run of job {self.job}")
        g = self.cfg.group_size
        tasks: set[asyncio.Task] = set()
        first = self.state.next_index
        while not self._stop.is_set():
            while self.inflight + g <= self.cfg.max_episodes and not self._stop.is_set():
                if self._todo:
                    index = self._todo.pop(0)
                elif self.cfg.max_new_groups is not None and self.state.next_index - first >= self.cfg.max_new_groups:
                    break
                else:
                    index = self.state.next_index
                    self.state.next_index += 1
                    self.state.pending.append(index)
                # Reserve the capacity now: the task only starts at the next await.
                slot = self.pick_session()
                slot.inflight += g
                self.inflight += g
                t = asyncio.create_task(self._group(index, slot))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
            await asyncio.sleep(0.2)
        for t in list(tasks):
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.provider.delete_job(self.job)

    def stop(self) -> None:
        self._stop.set()

    def handed_over(self, group: Group) -> None:
        """The trainer took ``group``; it leaves the resumable state's pending list."""
        if group.index in self.state.pending:
            self.state.pending.remove(group.index)

    async def _group(self, index: int, slot: SessionSlot) -> None:
        task, g = self.task_at(index), self.cfg.group_size
        started = time.time()
        try:
            seeds = [(self.state.seed * 7_919 + index * 131 + m) % (2**31 - 1) for m in range(g)]
            eps = await asyncio.gather(*(self._member(task, m, slot, seeds[m]) for m in range(g)))
        finally:
            slot.inflight -= g
            self.inflight -= g
        usable = [e for e in eps if e.usable]
        self.stats["episodes"] += len(eps)
        self.stats["excluded"] += len(eps) - len(usable)
        if len(usable) < g:
            # A group short of members would change the advantage baseline: drop it, run it later.
            self.stats["dropped_groups"] += 1
            self._drops[index] = self._drops.get(index, 0) + 1
            errors = [e.error for e in eps if not e.usable][:2]
            if self._drops[index] > self.cfg.group_retries:
                self.stats["skipped_tasks"] += 1
                self.state.pending.remove(index)
                self.log(f"pool: group {index} ({task.instance_id}) skipped after "
                         f"{self._drops[index]} drops: {errors}")
            else:
                self._todo.append(index)
                self.log(f"pool: group {index} ({task.instance_id}) dropped, will run again: {errors}")
            return
        self.stats["groups"] += 1
        await self.done.put(Group(index, task, usable, slot.name, 0, started, time.time()))

    async def _member(self, task: Task, member: int, slot: SessionSlot, seed: int) -> Episode:
        attempt = 0
        while True:
            ep = await self.runner.run(task, member, slot, seed + attempt * 7_777)
            attempt += 1
            if ep.usable or attempt > self.cfg.member_retries:
                return ep
            self.log(f"pool: {task.instance_id}#{member} {ep.end_reason}: {ep.error} "
                     f"(attempt {attempt}/{self.cfg.member_retries + 1})")


class PoolThread:
    """Runs an :class:`EpisodePool` on its own event loop in a background thread, for a synchronous
    trainer: ``groups(n)`` blocks until ``n`` graded groups are ready."""

    def __init__(self, pool: EpisodePool):
        self.pool = pool
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._main, name="episode-pool", daemon=True)
        self.error: BaseException | None = None

    def _main(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.pool.run())
        except BaseException as e:  # noqa: BLE001 (surfaced to the trainer in groups())
            self.error = e

    def start(self) -> "PoolThread":
        self.thread.start()
        return self

    def groups(self, n: int, timeout: float | None = None) -> list[Group]:
        async def take():
            out = []
            while len(out) < n:
                out.append(await self.pool.done.get())
            return out
        if self.error:
            raise RuntimeError("episode pool stopped") from self.error
        got = asyncio.run_coroutine_threadsafe(take(), self.loop).result(timeout)
        for grp in got:
            self.loop.call_soon_threadsafe(self.pool.handed_over, grp)
        return got

    def state_json(self) -> str:
        """For the trainer's checkpoint, taken after the groups of an update were handed over."""
        return asyncio.run_coroutine_threadsafe(_value(self.pool.state.to_json), self.loop).result(30)

    def stop(self, timeout: float = 600) -> None:
        self.loop.call_soon_threadsafe(self.pool.stop)
        self.thread.join(timeout)
        self.pool.executor.shutdown(wait=False, cancel_futures=True)


async def _value(fn):
    return fn()
