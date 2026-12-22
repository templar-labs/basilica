# Episode runner (7.6)

Agentic RL episodes for the reproduction of Modal's mixed-precision agentic RL experiment (epic 7, templar-labs/tplr#2704; issue 7.6, templar-labs/tplr#2710): multi-turn bash episodes on a sampler (a BYOT session, or a plain vLLM server for development) in sandboxes, graded in a fresh sandbox, handed to the trainer as token-level groups.

## Pieces

| Module | What it does |
|---|---|
| `chat.py` | Builds the context by appending token ids: the prompt rendered once, then each turn's sampled ids as returned, the template's turn close, the tool result block. The pieces are derived from the tokenizer's own chat template (checked on Qwen3.6 and Qwen3-Coder). |
| `tools.py` | The bash tool, a parser for the XML calls of Qwen3-Coder / Qwen3.5 / Qwen3.6 and the JSON calls of Qwen2.5 / Qwen3, mini-swe-agent's submit marker and output layout, and two prompt sets (`PROMPT_SETS`): `terse`, and `mswea`, mini-swe-agent's SWE-bench tool-call prompts adapted to one call per reply. |
| `episode.py` | One episode: sandbox, turn loop (generate, parse, exec, append), ends on submit, 3 format errors in a row, a turn cap, a token cap or a time limit; patch, grade, record. `NEUTRAL_SAMPLING` for `EpisodeConfig.extra_sampling`. |
| `grade.py` | `git diff --binary` against the commit the rollout started from (committed and uncommitted changes, new files included) from the rollout sandbox; grading in a fresh sandbox: apply the patch, reset the test patch's paths to HEAD, apply `test_patch`, run `test_command`; reward 1 only on exit 0. Git runs without the image's hooks. `Task.from_mimo` for MiMo-V2.6 rows. |
| `pool.py` | Many episodes in flight; a task's group on one session; a group is handed over only when all members are graded; infrastructure failures re-run (member, then group, then the task is skipped); no staleness limit; resumable state; `PoolThread` for a synchronous trainer; `max_new_groups` for one update's worth of groups. |
| `basilica_sandbox.py` | 8.5 client for the Basilica sandbox API (create with the RL-profile fields, wait for Running and an agent ping, delete, delete a job's sandboxes) and the exec agent's WebSocket protocol (requests demultiplexed by id, concurrent on one connection, 8.3's timeout and output cap). |
| `kube_sandbox.py` | The same sandboxes created straight on a cluster that runs the sandbox operator (`kubectl`, no API), for single-node development rigs. |
| `sandbox.py` | The sandbox interface, and a local implementation for tests with the exec semantics the agent must match (merged ordered output, process-group kill at the timeout, head/tail cap with the dropped byte count). |

## Decisions

- **Earlier turns' thinking is kept as sampled.** Within a tool loop the Qwen3.5/3.6 template also keeps reasoning for every assistant turn after the last real user message, so the appended context equals the template's render.
- **A turn stops at `</tool_call>`** (`stop_token_ids`); the runner appends the template's turn close as context (loss mask 0). Tokens the runner adds are never trained on.
- **Tool output is tokenized with special tokens split**, so a file containing `<|im_start|>` cannot forge a message boundary.
- **Episodes that hit a limit score 0 without grading** (mini-swe-agent); `grade_unsubmitted=True` grades them instead.
- **Infrastructure failures are excluded, not scored 0**: sandbox, session (after retries on 429 and 50x) and runner errors, and broken testbeds (the agent's patch or the hidden test patch does not apply to the image: `testbed_error`, as MiMo's `reward/testbed_corrupted`). A group short of members is dropped and run again, so the group baseline always has every member.
- **A committed fix is still graded**: the patch is taken against the commit captured when the rollout started, not against HEAD.
- **Rollouts run offline, grading with public network** when the task set needs it (`grading_network="internet"`): MiMo and SWE-bench Pro verifiers may install packages at test time.
- **Rewarded patches that edit test configuration are flagged** (`summary()["config_files"]`: conftest.py, pytest.ini, pyproject.toml, package.json and similar) for review; the reward itself follows MiMo's.
- **Sampling fields are sent explicitly** (`extra_sampling=NEUTRAL_SAMPLING`): a vLLM server started without `--generation-config vllm` fills omitted fields from the checkpoint's `generation_config.json` (for Qwen3-Coder: top-p 0.8, top-k 20, repetition penalty 1.05).
- **Per token**: sampler logprob, top-k ids and logprobs when requested, the revision of the turn that sampled it, the replica, and the sampler group (precision and accelerator).

## Real episodes

On a single A100 80GB box with plain vLLM 0.11.0, k3s and the sandbox operator and exec agent from templar-labs/tplr#2731, #2734 and the 8.4 change, on MiMo-V2.6 task `format-code-task-002470`:

| Model, prompts | Group | Rewards | Turns | Notes |
|---|---|---|---|---|
| Qwen3-30B-A3B, `terse` | 2 | 0, 0 | 40 (limit), 3 | No exploration: repeated `sed` edits, one empty patch. |
| Qwen3-Coder-30B-A3B-Instruct, `mswea` | 4 | 1, 0, 0, 1 | 35, 24, 32, 39 | Every episode read the code, reproduced the bug, edited, ran the tests and submitted; 0 format errors. The passing patches pass all 49 hidden tests. |

Sandboxes were Running 2.8 to 3.8 s after creation; vLLM's prefix cache hit rate was 97 to 98% (appending token ids lets every turn reuse the previous turns' cache); the Coder group became one batch of 62,504 tokens, 25,605 of them sampled.

## Needs from other issues

- 7.3: sessions pass `stop_token_ids` through to the engine and return `top_logprobs` for SC.
- 8.5: the sandbox stack deployed (templar-labs/tplr#272 rebased) with an autoscaled CPU pool.
- 7.7: the mirrored task set and image prefix for `Task.from_mimo`.

## Tests

```
cd examples/byot/agentic/runner/tests
TOKENIZERS_PARALLELISM=false RUNNER_TOKENIZER=<dir with the Qwen3.6 tokenizer files> python -m unittest test_runner test_basilica_client -v
```

Needs `transformers` (tokenizer only, no weights), `websockets` and `git`. 20 tests: a scripted fake session (which checks that every turn's prompt extends the previous prompt and completion) and local git-repo sandboxes: a fix is rewarded, a committed fix is rewarded and its test-config edit flagged, a test patch that does not apply is excluded, an empty patch runs the verifier when asked, overwriting the hidden test file scores 0, format errors, the context limit, transient and fatal session errors, a missing image, the pool's groups and resumable state, and exec timeout, cap and ordering. `test_basilica_client.py` runs the client against a fake API and fake exec agents speaking the same frames, including a whole episode with grading.
