"""Build leftovers the agent creates during an episode must stay out of the patch.

`capture_base` writes the image's *pre-existing* untracked files to
`.git/info/exclude`, which says nothing about files the agent creates later. An
agent that merely imports the module under test leaves `__pycache__/*.pyc`
behind, and `extract_patch`'s `git add -A -N .` then picks them up.

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from episode_runner.grade import capture_base, extract_patch  # noqa: E402
from episode_runner.sandbox import LocalSandbox  # noqa: E402

GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e"}


def make_repo(root: str, gitignore: str | None = None) -> str:
    """A committed one-module repo, optionally with a .gitignore."""
    repo = os.path.join(root, "repo")
    os.makedirs(repo)
    with open(os.path.join(repo, "mod.py"), "w") as f:
        f.write("VALUE = 1\n")
    if gitignore is not None:
        with open(os.path.join(repo, ".gitignore"), "w") as f:
            f.write(gitignore)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=GIT_ENV)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=GIT_ENV)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True, env=GIT_ENV)
    return repo


class TestPatchExcludesBuildLeftovers(unittest.TestCase):
    def _patch_after_agent_ran_python(self, gitignore: str | None) -> str:
        root = tempfile.mkdtemp(prefix="leftovers-")
        repo = make_repo(root, gitignore)
        sb = LocalSandbox(root, repo)

        async def go() -> bytes:
            base = await capture_base(sb)
            # The agent edits the module and then runs it, exactly as an agent
            # verifying its own fix would. Importing writes bytecode.
            await sb.exec("printf 'VALUE = 2\\n' > mod.py", timeout_s=60,
                          max_output_bytes=4096)
            r = await sb.exec(f"{sys.executable} -c 'import mod; print(mod.VALUE)'",
                              timeout_s=60, max_output_bytes=4096)
            self.assertEqual(r.exit_code, 0, r.output)
            self.assertTrue(os.path.isdir(os.path.join(repo, "__pycache__")),
                            "the agent's own run should have left bytecode")
            return await extract_patch(sb, base)

        return asyncio.run(go()).decode(errors="replace")

    def test_bytecode_created_during_the_episode_is_not_in_the_patch(self):
        patch = self._patch_after_agent_ran_python(gitignore=None)
        self.assertIn("mod.py", patch, "the agent's real change must be in the patch")
        self.assertNotIn("__pycache__", patch,
                         "bytecode the agent created must not reach the patch")
        self.assertNotIn(".pyc", patch)

    def test_a_gitignore_already_handles_it(self):
        # Repositories that ignore bytecode were never affected; the fix must not
        # change their patches.
        patch = self._patch_after_agent_ran_python(gitignore="__pycache__/\n")
        self.assertIn("mod.py", patch)
        self.assertNotIn("__pycache__", patch)

    def test_a_source_file_named_like_a_leftover_is_still_captured(self):
        # The exclusion must be narrow: a tracked source change always survives.
        root = tempfile.mkdtemp(prefix="leftovers-keep-")
        repo = make_repo(root)
        sb = LocalSandbox(root, repo)

        async def go() -> bytes:
            base = await capture_base(sb)
            await sb.exec("mkdir -p pkg && printf 'X = 1\\n' > pkg/cache_tools.py",
                          timeout_s=60, max_output_bytes=4096)
            return await extract_patch(sb, base)

        patch = asyncio.run(go()).decode(errors="replace")
        self.assertIn("pkg/cache_tools.py", patch)


if __name__ == "__main__":
    unittest.main()
