"""Patch extraction from the rollout sandbox, and grading in a fresh sandbox with MiMo's recipe.

Grading: apply the agent's patch to a fresh copy of the task image, reset every path the hidden
test patch touches to the image's HEAD (so the agent cannot pre-empt or edit those tests), apply
the test patch, run ``test_command``; reward 1 only on exit 0. A fresh sandbox (as Modal does,
instead of the agent's own pod as upstream MiMo does) means nothing the agent left running or
changed outside the patch survives into grading.
"""
from __future__ import annotations

import re
import shlex
import time
from dataclasses import dataclass

from .sandbox import Sandbox, SandboxProvider

MAX_PATCH_BYTES = 8 << 20
# Git without the image's hooks, and without "dubious ownership" refusals for non-root sandboxes.
GIT = "git -c core.hooksPath=/dev/null -c safe.directory='*'"
# Grade outcomes that say the task or the infrastructure is broken, not the agent: excluded from
# training (reward None) instead of scored 0. The agent's own diff not applying to the image it came
# from, or the hidden test patch not applying after the reset, means a broken testbed (MiMo masks
# these as reward/testbed_corrupted).
INFRA_STATUSES = frozenset({"patch_failed", "test_patch_failed"})
# Files whose edits can make a test command pass without a fix (skip-all conftest, addopts, scripts):
# rewarded patches that touch them are flagged for review (the reward itself follows MiMo).
TEST_CONFIG_FILES = re.compile(r"(^|/)(conftest\.py|pytest\.ini|setup\.cfg|pyproject\.toml|tox\.ini|"
                               r"jest\.config\.[cm]?[jt]s|vitest\.config\.[cm]?[jt]s|package\.json|Makefile|"
                               r"go\.mod|\.mocharc(\.\w+)?)$")


@dataclass
class Task:
    instance_id: str
    image: str
    workdir: str
    problem_statement: str
    test_patch: str
    test_command: str
    verifier_timeout_s: float = 1800.0
    cpu: float = 2.0
    memory_gib: float = 4.0

    @classmethod
    def from_mimo(cls, row: dict, image_prefix: str) -> "Task":
        """A MiMo-V2.6-RL-oss row; ``image_prefix`` is where 7.7 mirrored the images
        (``docker_image`` is the tag, e.g. ``format-code-task-000123``)."""
        return cls(instance_id=row["instance_id"], image=f"{image_prefix}:{row['docker_image']}",
                   workdir=row.get("cwd") or "/testbed", problem_statement=row["problem_statement"],
                   test_patch=row["test_patch"], test_command=row["test_command"],
                   verifier_timeout_s=float(row.get("verifier_timeout_sec") or 1800))


@dataclass
class Grade:
    reward: float
    status: str  # passed | failed | timeout | empty_patch | patch_too_large | patch_failed | test_patch_failed
    output_tail: str
    seconds: float

    @property
    def infrastructure(self) -> bool:
        return self.status in INFRA_STATUSES


# Untracked files the image already has (build leftovers such as a "=0.29.21" from an unquoted pip
# install, or a stray testbed/ folder) go to .git/info/exclude at the start: the patch then holds only
# what the agent added, and does not re-add files the grading copy of the image already has
# (`git apply` refuses those: "already exists in working directory"). Paths are anchored to the repo
# root with glob characters escaped, so each line matches that one path.

# Build leftovers an agent creates while it works: bytecode from running the code under test,
# caches from a test or lint run. They are not the agent's change, they bloat the patch, and a
# patch that adds a path the grading copy of the image already has makes `git apply` refuse the
# whole patch ("already exists in working directory"), which would score a correct fix zero.
# Git pathspecs, applied by extract_patch to both `add` and `diff`.
BUILD_LEFTOVERS = (
    ":(exclude,glob)**/__pycache__/**",
    ":(exclude,glob)**/*.py[co]",
    ":(exclude,glob)**/.pytest_cache/**",
    ":(exclude,glob)**/.mypy_cache/**",
    ":(exclude,glob)**/.ruff_cache/**",
    ":(exclude,glob)**/*.egg-info/**",
    ":(exclude,glob)**/.coverage",
    ":(exclude,glob)**/.coverage.*",
)

EXCLUDE_PREEXISTING = (f"{GIT} -c core.quotePath=false ls-files --others --exclude-standard "
                       r"| sed 's/[][*?\\]/\\&/g; s/^[#!]/\\&/; s|^|/|' "
                       f'>> "$({GIT} rev-parse --git-path info/exclude)"')


async def capture_base(sb: Sandbox) -> str:
    """The commit the rollout starts from; the patch is taken against it, so an agent that commits
    its fix (moving HEAD) still has it graded. Also excludes the image's own untracked files from the
    patch (EXCLUDE_PREEXISTING)."""
    r = await sb.exec(f"{GIT} rev-parse HEAD", timeout_s=60, max_output_bytes=4096)
    sha = r.output.strip().splitlines()[-1] if r.output.strip() else ""
    if r.exit_code != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        raise RuntimeError(f"no git HEAD in the task image (exit {r.exit_code}): {r.output[-300:]}")
    r = await sb.exec(f'mkdir -p "$({GIT} rev-parse --git-path info)" && {EXCLUDE_PREEXISTING}',
                      timeout_s=120, max_output_bytes=4096)
    if r.exit_code != 0:
        raise RuntimeError(f"excluding the image's untracked files failed (exit {r.exit_code}): {r.output[-300:]}")
    return sha


def config_files_touched(patch: bytes) -> list[str]:
    """Test-configuration files a patch changes (see TEST_CONFIG_FILES)."""
    paths = re.findall(rb"^diff --git a/(\S+) b/(\S+)$", patch, re.M)
    return sorted({p.decode(errors="replace") for pair in paths for p in pair
                   if TEST_CONFIG_FILES.search(p.decode(errors="replace"))})


async def extract_patch(sb: Sandbox, base: str = "HEAD") -> bytes:
    """The agent's changes against ``base`` (the commit captured at the start, see capture_base),
    committed or not, new files included (intent-to-add), binary-safe.

    Build leftovers are dropped (BUILD_LEFTOVERS): capture_base can only exclude untracked files
    the image already had, but an agent that runs the code under test creates more as it works."""
    out = f"{sb.scratch}/agent.patch"
    skip = " ".join(shlex.quote(p) for p in BUILD_LEFTOVERS)
    r = await sb.exec(f"{GIT} add -A -N . -- . {skip} && {GIT} -c core.fileMode=false diff --binary "
                      f"{shlex.quote(base)} -- . {skip} > {shlex.quote(out)}",
                      timeout_s=300, max_output_bytes=16384)
    if r.timed_out or r.exit_code != 0:
        raise RuntimeError(f"patch extraction failed (exit {r.exit_code}): {r.output[-500:]}")
    return await sb.read_file(out)


def test_paths(test_patch: str) -> list[str]:
    """Paths a unified diff touches (both sides of renames)."""
    paths = set()
    for a, b in re.findall(r"^diff --git a/(\S+) b/(\S+)$", test_patch, re.M):
        paths.update((a, b))
    return sorted(paths)


async def grade(provider: SandboxProvider, task: Task, patch: bytes, *, job: str,
                network: str = "none", run_empty: bool = False) -> Grade:
    """``run_empty``: run the verifier on an empty patch too (dry passes that find tasks whose
    tests pass on the unmodified repository, or that need network)."""
    t0 = time.monotonic()
    if not patch.strip() and not run_empty:
        return Grade(0.0, "empty_patch", "", 0.0)
    if len(patch) > MAX_PATCH_BYTES:
        return Grade(0.0, "patch_too_large", f"{len(patch)} bytes", 0.0)
    sb = await provider.create(image=task.image, job=job, task=task.instance_id, workdir=task.workdir,
                               network=network, cpu=task.cpu, memory_gib=task.memory_gib,
                               lifetime_s=int(task.verifier_timeout_s) + 900)
    try:
        agent_p, test_p = f"{sb.scratch}/agent.patch", f"{sb.scratch}/test.patch"
        await sb.write_file(agent_p, patch)
        await sb.write_file(test_p, task.test_patch.encode())
        if patch.strip():
            r = await sb.exec(f"{GIT} apply --binary {shlex.quote(agent_p)}", timeout_s=300, max_output_bytes=16384)
            if r.exit_code != 0:
                return Grade(0.0, "patch_failed", r.output[-2000:], time.monotonic() - t0)
        resets = []
        for p in test_paths(task.test_patch):
            q = shlex.quote(p)
            # Restore the image's version, or remove a file the image does not have.
            resets.append(f"if {GIT} cat-file -e HEAD:{q} 2>/dev/null; then {GIT} checkout -q HEAD -- {q}; "
                          f"else rm -rf -- {q}; fi")
        script = " && ".join(resets + [f"{GIT} apply --binary {shlex.quote(test_p)}"])
        r = await sb.exec(script, timeout_s=300, max_output_bytes=16384)
        if r.exit_code != 0:
            return Grade(0.0, "test_patch_failed", r.output[-2000:], time.monotonic() - t0)
        r = await sb.exec(task.test_command, timeout_s=task.verifier_timeout_s, max_output_bytes=65536)
        if r.timed_out:
            return Grade(0.0, "timeout", r.output[-2000:], time.monotonic() - t0)
        ok = r.exit_code == 0
        return Grade(1.0 if ok else 0.0, "passed" if ok else "failed", r.output[-2000:], time.monotonic() - t0)
    finally:
        await sb.delete()
