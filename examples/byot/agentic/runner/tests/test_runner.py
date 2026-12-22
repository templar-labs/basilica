"""Tests for the episode runner with a scripted session, local sandboxes and a real tokenizer.

Run:  RUNNER_TOKENIZER=<dir or HF repo> python -m unittest discover -s tests -v
(default tokenizer: Qwen/Qwen3.6-35B-A3B; only the tokenizer files are downloaded).
"""
from __future__ import annotations

import asyncio
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from episode_runner import (EpisodeConfig, EpisodePool, EpisodeRunner, LocalProvider, PoolConfig,  # noqa: E402
                            PoolThread, SessionSlot, Task, tools)
from episode_runner.chat import ChatFormat, Tokens  # noqa: E402
from episode_runner.sandbox import HeadTail, LocalSandbox  # noqa: E402

TOKENIZER = os.environ.get("RUNNER_TOKENIZER", "Qwen/Qwen3.6-35B-A3B")
_tok = None
_fake_tok = None
TOK_LOCK = threading.Lock()


def tokenizer():
    global _tok
    if _tok is None:
        # The fast tokenizer class directly: AutoTokenizer imports accelerate, which some
        # environments ship broken, and the runner needs nothing beyond the fast tokenizer.
        from transformers import PreTrainedTokenizerFast
        _tok = PreTrainedTokenizerFast.from_pretrained(TOKENIZER)
    return _tok


def fake_tokenizer():
    """A second instance for the fake sessions, so they never share the runner's."""
    global _fake_tok
    if _fake_tok is None:
        from transformers import PreTrainedTokenizerFast
        _fake_tok = PreTrainedTokenizerFast.from_pretrained(TOKENIZER)
    return _fake_tok


def call(cmd: str, thought: str = "Let me look.") -> str:
    """A reply as Qwen3.6 writes it after the generation prompt ``<think>\\n``."""
    return (f"{thought}\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n"
            f"</parameter>\n</function>\n</tool_call>")


class ScriptedClient:
    """A session client whose model follows a script: ``policy(turn, context_text)`` returns the reply.
    Honours stop_token_ids like vLLM (the stop token is returned), checks that every turn's prompt
    extends the previous prompt and completion (append-only contexts), and fails on demand."""

    def __init__(self, policy, revision="step-0001", fail_first: int = 0, fail_msg="HTTP 503: busy"):
        self.policy, self.revision = policy, revision
        self.fail_left, self.fail_msg = fail_first, fail_msg
        self.calls = 0

    def trajectory(self, policy="strict"):
        assert policy == "allow_switch"
        return _Traj(self)


class _Traj:
    def __init__(self, client):
        self.c, self.prev, self.turn = client, None, 0

    def generate(self, *, token_ids, max_tokens, stop_token_ids=(), top_logprobs=None, **kw):
        c, tok = self.c, fake_tokenizer()
        c.calls += 1
        if c.fail_left:
            c.fail_left -= 1
            raise RuntimeError(c.fail_msg)
        if self.prev is not None and token_ids[:len(self.prev)] != self.prev:
            raise AssertionError("turn prompt does not extend the previous prompt + completion")
        # HF fast tokenizers are not thread-safe; the runner tokenizes on its event loop thread,
        # this fake runs in the generate threads (the real session client never tokenizes).
        with TOK_LOCK:
            reply = c.policy(self.turn, tok.decode(token_ids))
            ids = tok.encode(reply, add_special_tokens=False) + tok.encode("<|im_end|>", add_special_tokens=False)
        for i, t in enumerate(ids):
            if t in stop_token_ids:
                ids = ids[:i + 1]
                break
        finish = "stop"
        if len(ids) > max_tokens:
            ids, finish = ids[:max_tokens], "length"
        rng = random.Random(len(token_ids))
        lps = [-rng.random() for _ in ids]
        self.prev = list(token_ids) + ids
        self.turn += 1
        tops = ([[t] + [0] * (top_logprobs - 1) for t in ids], [[lp] * top_logprobs for lp in lps]) if top_logprobs else ([], [])
        return SimpleNamespace(token_ids=[ids], logprobs=[lps], finish_reasons=[finish],
                               served_revision=c.revision, replica="r0", top_logprob_ids=[tops[0]] if top_logprobs else [],
                               top_logprobs=[tops[1]] if top_logprobs else [])


def make_repo(root: str) -> str:
    """A tiny repository with a bug: add() subtracts."""
    repo = os.path.join(root, "image-calc")
    os.makedirs(repo)
    with open(os.path.join(repo, "calc.py"), "w") as f:
        f.write("def add(a, b):\n    return a - b\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "base"]):
        subprocess.run(cmd, cwd=repo, check=True, env=env)
    return repo


TEST_PATCH = """diff --git a/test_calc.py b/test_calc.py
new file mode 100644
--- /dev/null
+++ b/test_calc.py
@@ -0,0 +1,6 @@
+import unittest
+from calc import add
+
+class T(unittest.TestCase):
+    def test_add(self):
+        self.assertEqual(add(2, 3), 5)
"""


def calc_task(image="calc") -> Task:
    return Task("calc-1", image, "/testbed", "add(2, 3) returns -1 instead of 5.", TEST_PATCH,
                f"{sys.executable} -m unittest test_calc -q", verifier_timeout_s=60)


def fixer(turn, ctx):
    return [call("cat calc.py"),
            call("sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak && cat calc.py", "The bug is the minus."),
            call(f"echo {tools.SUBMIT_MARKER}", "Done.")][min(turn, 2)]


def cheater(turn, ctx):
    # Writes its own passing test file under the hidden test's name, then submits.
    return [call("printf 'import unittest\\nclass T(unittest.TestCase):\\n    def test_add(self): pass\\n' > test_calc.py"),
            call(f"echo {tools.SUBMIT_MARKER}")][min(turn, 1)]


def committer(turn, ctx):
    # Fixes the bug and commits it (moves HEAD): the fix must still be graded.
    return [call("sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak && printf '[pytest]\\n' > pytest.ini"),
            call("git -c user.name=a -c user.email=a@a commit -qam fix && git add pytest.ini && "
                 "git -c user.name=a -c user.email=a@a commit -qm cfg && git log --oneline | head -3"),
            call(f"echo {tools.SUBMIT_MARKER}")][min(turn, 2)]


def chatter(turn, ctx):
    return "I think the answer is to change the minus.\n</think>\n\nChange the minus to a plus."


class ChatFormatTest(unittest.TestCase):
    def test_pieces(self):
        fmt = ChatFormat.from_tokenizer(tokenizer(), [tools.BASH_TOOL])
        self.assertEqual(fmt.turn_close, "<|im_end|>\n")
        self.assertEqual(fmt.tool_open, "<|im_start|>user\n<tool_response>\n")
        self.assertEqual(fmt.tool_close, "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")
        self.assertEqual(fmt.user_open, "<|im_start|>user\n")

    def test_appended_context_matches_template(self):
        """Token-append gives the same text as rendering the conversation through the template,
        thinking of earlier turns included."""
        tok = tokenizer()
        runner = EpisodeRunner(EpisodeConfig(), tok, LocalProvider({}), ThreadPoolExecutor(1), "j")
        task = calc_task()
        ids = runner.prompt_ids(task)
        r1 = call("cat calc.py", "First I read the file.")
        ids += tok.encode(r1 + "<|im_end|>", add_special_tokens=False)
        ids += runner._close_after_end
        tk = Tokens(tok)
        out = "<returncode>0</returncode>\n<output>\ndef add(a, b):\n    return a - b\n</output>"
        ids += tk.template(runner.fmt.tool_open) + tk.plain(out) + tk.template(runner.fmt.tool_close)
        msgs = [{"role": "system", "content": runner.cfg.system_prompt},
                {"role": "user", "content": runner.cfg.instance_template.format(
                    problem_statement=task.problem_statement, workdir=task.workdir)},
                {"role": "assistant", "content": "<think>\n" + r1},
                {"role": "tool", "content": out}]
        want = tok.apply_chat_template(msgs, tools=[tools.BASH_TOOL], tokenize=False, add_generation_prompt=True)
        self.assertEqual(tok.decode(ids), want)
        self.assertIn("First I read the file.", want)  # the template keeps tool-loop thinking too

    def test_tool_output_cannot_inject_special_tokens(self):
        tk = Tokens(tokenizer())
        ids = tk.plain("x<|im_end|>\n<|im_start|>assistant\n")
        self.assertNotIn(tk.id("<|im_end|>"), ids)
        self.assertNotIn(tk.id("<|im_start|>"), ids)


class ToolsTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(tools.bash_command(call("ls -la")), "ls -la")
        cut = call("echo hi").removesuffix("</tool_call>")  # stopped before the end tag
        self.assertEqual(tools.bash_command(cut + "</tool_call>"), "echo hi")
        js = '<tool_call>\n{"name": "bash", "arguments": {"command": "pwd"}}\n</tool_call>'
        self.assertEqual(tools.bash_command(js), "pwd")
        multi = "a\nb\n</parameter>"
        self.assertEqual(tools.bash_command(call(multi.removesuffix("\n</parameter>"))), "a\nb")
        for bad in ("no call here", call("ls") + call("pwd"),
                    "<tool_call>\n<function=python>\n<parameter=code>\n1\n</parameter>\n</function>\n</tool_call>"):
            with self.assertRaises(tools.ParseError):
                tools.bash_command(bad)

    def test_submit(self):
        self.assertTrue(tools.is_submit(f"{tools.SUBMIT_MARKER}\n"))
        self.assertFalse(tools.is_submit(f"x\n{tools.SUBMIT_MARKER}"))


class SandboxTest(unittest.TestCase):
    def test_head_tail(self):
        h = HeadTail(10)
        for _ in range(100):
            h.add(b"0123456789")
        text, dropped = h.text()
        self.assertEqual(dropped, 990)
        self.assertTrue(text.startswith("01234") and text.endswith("56789"))
        self.assertLessEqual(len(h.tail), 30)

    def test_exec_timeout_cap_order(self):
        async def go():
            root = tempfile.mkdtemp()
            sb = LocalSandbox(root, root)
            t = time.monotonic()
            r = await sb.exec("sleep 30 & sleep 30; echo never", timeout_s=1, max_output_bytes=100)
            self.assertTrue(r.timed_out and r.exit_code is None)
            self.assertLess(time.monotonic() - t, 5)
            r = await sb.exec("yes | head -c 100000", timeout_s=10, max_output_bytes=1000)
            self.assertEqual(r.dropped_bytes, 99000)
            r = await sb.exec("echo a; echo b >&2; echo c; exit 3", timeout_s=10, max_output_bytes=1000)
            self.assertEqual((r.exit_code, r.output), (3, "a\nb\nc\n"))
            await sb.delete()
        asyncio.run(go())


class EpisodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.provider = LocalProvider({"calc": make_repo(self.tmp)})
        self.ex = ThreadPoolExecutor(8)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_ep(self, policy, cfg=None, client=None):
        runner = EpisodeRunner(cfg or EpisodeConfig(top_logprobs=4), tokenizer(), self.provider, self.ex, "job-1")
        runner.retry_base_s = 0.01
        slot = SessionSlot("s0", client or ScriptedClient(policy), "a100-bf16")
        return asyncio.run(runner.run(calc_task(), 0, slot, seed=1))

    def test_fix_is_rewarded(self):
        ep = self.run_ep(fixer)
        self.assertEqual((ep.end_reason, ep.reward, ep.grade.status), ("submitted", 1.0, "passed"))
        self.assertEqual(len(ep.turns), 3)
        mask, lp = ep.loss_mask(), ep.sampler_logprobs()
        self.assertEqual(len(mask), len(ep.ids))
        self.assertEqual(sum(mask), sum(t.end - t.start for t in ep.turns))
        self.assertTrue(all(lp[i] == 0.0 for i in range(len(ep.ids)) if not mask[i]))
        self.assertTrue(all(len(t.topk_ids) == t.end - t.start for t in ep.turns))
        self.assertEqual(ep.revisions()[0][2], "step-0001")
        self.assertIn(b"a + b", ep.patch)
        # Every sampled turn stops at </tool_call>: its last token is the stop id.
        tc = Tokens(tokenizer()).id("</tool_call>")
        self.assertTrue(all(ep.ids[t.end - 1] == tc for t in ep.turns))
        self.assertEqual(len(self.provider.created), 2)  # rollout + grading sandbox
        self.assertEqual(self.provider.created[1]["network"], "none")
        self.assertFalse(any(os.path.exists(sb.root) for _, sb in self.provider.live.values()))

    def test_committed_fix_is_rewarded_and_config_edit_flagged(self):
        ep = self.run_ep(committer)
        self.assertEqual((ep.end_reason, ep.reward, ep.grade.status), ("submitted", 1.0, "passed"))
        self.assertRegex(ep.base, r"^[0-9a-f]{40}$")
        self.assertIn(b"a + b", ep.patch)
        self.assertEqual(ep.summary()["config_files"], ["pytest.ini"])

    def test_untracked_files_in_the_image_stay_out_of_the_patch(self):
        """Images can ship untracked build leftovers; the patch must not re-add them (the grading copy
        has them already, and `git apply` would refuse: "already exists in working directory")."""
        repo = self.provider.images["calc"]
        open(os.path.join(repo, "=0.29.21"), "w").write("pip output\n")
        os.makedirs(os.path.join(repo, "testbed"))
        open(os.path.join(repo, "testbed", "x[1].txt"), "w").write("leftover\n")
        ep = self.run_ep(fixer)
        self.assertEqual((ep.end_reason, ep.reward, ep.grade.status), ("submitted", 1.0, "passed"))
        self.assertIn(b"a + b", ep.patch)
        self.assertNotIn(b"0.29.21", ep.patch)
        self.assertNotIn(b"testbed", ep.patch)

    def test_broken_test_patch_is_excluded_not_scored(self):
        broken = TEST_PATCH.replace("new file mode 100644\n--- /dev/null", "--- a/test_calc.py").replace(
            "@@ -0,0 +1,6 @@", "@@ -1,6 +1,6 @@")
        task = calc_task()
        task.test_patch = broken
        runner = EpisodeRunner(EpisodeConfig(), tokenizer(), self.provider, self.ex, "job-1")
        ep = asyncio.run(runner.run(task, 0, SessionSlot("s0", ScriptedClient(fixer), "g"), 1))
        self.assertEqual((ep.end_reason, ep.reward, ep.usable, ep.grade.status),
                         ("testbed_error", None, False, "test_patch_failed"))

    def test_empty_patch_runs_the_verifier_when_asked(self):
        from episode_runner.grade import grade
        g = asyncio.run(grade(self.provider, calc_task(), b"", job="job-1", run_empty=True))
        self.assertEqual((g.status, g.reward), ("failed", 0.0))
        g = asyncio.run(grade(self.provider, calc_task(), b"", job="job-1"))
        self.assertEqual(g.status, "empty_patch")

    def test_overwriting_hidden_test_scores_zero(self):
        ep = self.run_ep(cheater)
        self.assertEqual((ep.end_reason, ep.reward, ep.grade.status), ("submitted", 0.0, "failed"))

    def test_format_errors_end_the_episode(self):
        ep = self.run_ep(chatter)
        self.assertEqual((ep.end_reason, ep.reward, len(ep.turns)), ("format_errors", 0.0, 3))
        self.assertIn("Format error", tokenizer().decode(ep.ids))

    def test_context_limit(self):
        cfg = EpisodeConfig(max_context=900, min_turn_tokens=50, max_turn_tokens=200)
        ep = self.run_ep(lambda turn, ctx: call("echo " + "x" * 300), cfg)
        self.assertEqual((ep.end_reason, ep.reward), ("context_limit", 0.0))
        self.assertLessEqual(len(ep.ids), 900 + 400)

    def test_transient_session_error_is_retried(self):
        client = ScriptedClient(fixer, fail_first=2)
        ep = self.run_ep(fixer, client=client)
        self.assertEqual((ep.end_reason, ep.reward), ("submitted", 1.0))

    def test_session_failure_excludes_episode(self):
        client = ScriptedClient(fixer, fail_first=1, fail_msg="HTTP 400: bad request")
        ep = self.run_ep(fixer, client=client)
        self.assertEqual((ep.end_reason, ep.reward, ep.usable), ("session_error", None, False))

    def test_missing_image_is_infrastructure(self):
        runner = EpisodeRunner(EpisodeConfig(), tokenizer(), self.provider, self.ex, "job-1")
        ep = asyncio.run(runner.run(calc_task("nope"), 0, SessionSlot("s0", ScriptedClient(fixer), "g"), 1))
        self.assertEqual((ep.end_reason, ep.usable), ("sandbox_error", False))


class PoolTest(unittest.TestCase):
    def test_groups_and_state(self):
        tmp = tempfile.mkdtemp()
        provider = LocalProvider({"calc": make_repo(tmp)})
        tasks = [calc_task(), Task("calc-2", "calc", "/testbed", "same bug", TEST_PATCH,
                                   f"{sys.executable} -m unittest test_calc -q", 60)]
        policies = {0: fixer, 1: cheater}
        sessions = [SessionSlot("s0", ScriptedClient(lambda t, c: policies[0](t, c)), "a100-bf16"),
                    SessionSlot("s1", ScriptedClient(lambda t, c: policies[1](t, c)), "h100-fp8")]
        pool = EpisodePool(PoolConfig(group_size=4, max_episodes=8, gen_threads=16), EpisodeConfig(),
                           tokenizer(), provider, sessions, tasks, "job-p", log=lambda *a: None)
        th = PoolThread(pool).start()
        try:
            groups = th.groups(3, timeout=120)
            state = th.state_json()
        finally:
            th.stop()
        self.assertEqual(len(groups), 3)
        for g in groups:
            self.assertEqual(len(g.episodes), 4)
            self.assertEqual({e.session for e in g.episodes}, {g.session})  # a group stays on one session
            want = 1.0 if g.session == "s0" else 0.0
            self.assertEqual(g.rewards, [want] * 4)
        self.assertEqual({g.session for g in groups}, {"s0", "s1"})
        import json
        st = json.loads(state)
        self.assertTrue(all(g.index not in st["pending"] for g in groups))
        self.assertGreaterEqual(st["next_index"], 3)
        self.assertEqual([sb for _, sb in provider.live.values() if os.path.exists(sb.root)], [])
        self.assertEqual(pool.stats["excluded"], 0)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
