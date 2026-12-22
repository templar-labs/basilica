"""The agent's one tool (bash), its call parser and how its results are shown to the model.

Modelled on mini-swe-agent as MiMo's mimoagent uses it: one bash command per turn, 60 s per
command by default, the episode ends when a command prints the submit marker as its first line,
and replies without a valid call get a format-error message (three in a row end the episode).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run one bash command in the repository's sandbox and return its exit code and output. "
            "Each call runs in a fresh shell (cd and exports do not persist; chain with &&). "
            "Commands are killed after the timeout; long outputs are truncated in the middle. "
            f"When the task is done, run `echo {SUBMIT_MARKER}` as a separate command to submit."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to run."}},
            "required": ["command"],
        },
    },
}

SYSTEM_PROMPT = (
    "You are a software engineer working in a repository inside a sandbox. Resolve the issue by "
    "editing source files with bash commands. Do not modify or add tests unless the issue asks for "
    "it. Think before each command, then make exactly one tool call per reply."
)

INSTANCE_TEMPLATE = (
    "<issue>\n{problem_statement}\n</issue>\n\n"
    "The repository is at {workdir}. Make the minimal source changes that resolve the issue, verify "
    "them, then submit with `echo " + SUBMIT_MARKER + "`."
)

FORMAT_ERROR = (
    "Your reply must contain exactly one bash tool call (and nothing after it). If the task is "
    "done, call bash with `echo " + SUBMIT_MARKER + "`."
)

# mini-swe-agent's SWE-bench prompts (src/minisweagent/config/benchmarks/swebench.yaml, the
# tool-call config), adapted to this runner: one bash call per reply (generation stops at
# </tool_call>), submission by the marker alone (the patch is captured from the sandbox with
# `git diff`, as mimoagent does), and the workdir from the task.
MSWEA_SYSTEM_PROMPT = "You are a helpful assistant that can interact with a computer shell to solve programming tasks."

MSWEA_INSTANCE_TEMPLATE = """<pr_description>
Consider the following PR description:
{problem_statement}
</pr_description>

<instructions>
# Task Instructions

## Overview

You're a software engineer interacting continuously with a computer by submitting commands.
You'll be helping implement necessary changes to meet requirements in the PR description.
Your task is specifically to make changes to non-test files in the current directory in order to fix the issue described in the PR description in a way that is general and consistent with the codebase.
<IMPORTANT>This is an interactive process where you will think and issue ONE command, see its result, then think and issue your next command.</IMPORTANT>

For each response:

1. Include a THOUGHT section explaining your reasoning and what you're trying to accomplish
2. Provide exactly one bash tool call to execute

## Important Boundaries

- MODIFY: Regular source code files in {workdir} (this is the working directory for all your subsequent commands)
- DO NOT MODIFY: Tests, configuration files (pyproject.toml, setup.cfg, etc.)

## Recommended Workflow

1. Analyze the codebase by finding and reading relevant files
2. Create a script to reproduce the issue
3. Edit the source code to resolve the issue
4. Verify your fix works by running your script again
5. Test edge cases to ensure your fix is robust

## Command Execution Rules

You are operating in an environment where

1. You issue one command
2. The system executes the command in a subshell
3. You see the result
4. You write your next command

Each response should include:

1. **Reasoning text** where you explain your analysis and plan
2. Exactly one bash tool call with your command

**CRITICAL REQUIREMENTS:**

- Your response SHOULD include reasoning text explaining what you're doing
- Your response MUST include EXACTLY ONE bash tool call, and nothing after it.
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

Example of a CORRECT response:
<example_response>
I need to understand the Builder-related code. Let me find relevant files and check the project structure.

[Makes one bash tool call: {{"command": "ls -la && find src -name '*.java' | grep -i builder"}}]
</example_response>

## Environment Details

- You have a full Linux shell environment
- Always use non-interactive flags (-y, -f) for commands
- Avoid interactive tools like vi, nano, or any that require user input
- You can use bash commands or invoke any tool that is available in the environment
- You can also create new tools or scripts to help you with the task
- There is no network access: you cannot install packages

## Useful command examples

Create a new file:

cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF

Edit files with sed (replace the first occurrence on line 1; or use a short python script for multi-line edits):

sed -i '1s/old_string/new_string/' filename.py

View specific lines with numbers:

nl -ba filename.py | sed -n '10,20p'

## Submission

When you've completed your work, remove any reproduction scripts or helper files you created (everything left in the repository is part of your changes), check `git status` and `git diff`, then submit with this EXACT command, on its own:

echo {submit}

<CRITICAL>
- Do not combine the submit command with any other command.
- You CANNOT continue working (reading, editing, testing) in any way on this task after submitting.
</CRITICAL>
</instructions>"""

MSWEA_FORMAT_ERROR = """Tool call error:

<error>
{error}
</error>

Here is general guidance on how to submit correct toolcalls:

Every response needs to use the 'bash' tool exactly once to execute a command.

Call the bash tool with your command as the argument:
- Tool: bash
- Arguments: {{"command": "your_command_here"}}

If you have completed your assignment, please consult the first message about how to
submit your solution (you will not be able to continue working on this task after that)."""

MSWEA_LENGTH_ERROR = (
    "Your previous response reached the output token limit (finish_reason=length) before you produced a "
    "tool call, so it was cut off. Respond more concisely and finish with exactly one bash tool call. If "
    "you need to think more, do so briefly."
)

# EpisodeConfig fields per prompt set (EpisodeConfig(**PROMPT_SETS[name], ...)).
PROMPT_SETS = {
    "terse": dict(system_prompt=SYSTEM_PROMPT, instance_template=INSTANCE_TEMPLATE,
                  format_error_template="Format error: {error}. " + FORMAT_ERROR.replace("{", "{{").replace("}", "}}"),
                  length_error_template=None),
    "mswea": dict(system_prompt=MSWEA_SYSTEM_PROMPT,
                  instance_template=MSWEA_INSTANCE_TEMPLATE.replace("{submit}", SUBMIT_MARKER),
                  format_error_template=MSWEA_FORMAT_ERROR, length_error_template=MSWEA_LENGTH_ERROR),
}


@dataclass
class ToolCall:
    name: str
    args: dict


class ParseError(ValueError):
    pass


_XML_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Tool calls in a reply: the XML format of Qwen3-Coder / Qwen3.5 / Qwen3.6
    (``<function=bash><parameter=command>...``) or the JSON format of Qwen2.5 / Qwen3
    (``{"name": ..., "arguments": {...}}``). A reply cut at the ``</tool_call>`` stop token
    parses the same as one that includes it."""
    calls = [ToolCall(m.group(1), {k: v for k, v in _XML_PARAM.findall(m.group(2))})
             for m in _XML_CALL.finditer(text)]
    if calls:
        return calls
    for m in _JSON_CALL.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError as e:
            raise ParseError(f"tool call is not valid JSON: {e}") from None
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                raise ParseError("tool call arguments are not valid JSON") from None
        calls.append(ToolCall(obj.get("name", ""), args if isinstance(args, dict) else {}))
    return calls


def bash_command(text: str) -> str:
    """The single bash command in a reply, or ParseError with the message the model is shown."""
    calls = parse_tool_calls(text)
    if not calls:
        raise ParseError("no tool call found")
    if len(calls) > 1:
        raise ParseError(f"{len(calls)} tool calls found; make exactly one per reply")
    call = calls[0]
    if call.name != "bash":
        raise ParseError(f"unknown tool {call.name!r}; the only tool is bash")
    cmd = call.args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        raise ParseError("the bash call has no command")
    return cmd


def is_submit(output: str) -> bool:
    lines = output.lstrip().splitlines()
    return bool(lines) and lines[0].strip() == SUBMIT_MARKER


def observation(exit_code: int | None, output: str, timed_out: bool, dropped_bytes: int,
                timeout_s: float) -> str:
    """The tool result text, in mini-swe-agent's layout."""
    if timed_out:
        head = (f"The command timed out after {timeout_s:g} seconds and was killed. Try a faster "
                f"command, run it in the background, or limit its output.\n")
        return f"{head}<output>\n{output}</output>"
    note = ""
    if dropped_bytes:
        note = (f"<warning>The output was too long: {dropped_bytes} bytes were removed from the "
                f"middle. Use head, tail, grep or narrower commands.</warning>\n")
    return f"<returncode>{exit_code}</returncode>\n{note}<output>\n{output}</output>"
