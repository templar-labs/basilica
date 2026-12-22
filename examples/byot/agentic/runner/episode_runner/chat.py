"""Token-level conversation building for one episode.

The episode's context is built by appending token ids: the prompt rendered once through the chat
template, then per turn the sampled ids exactly as the session returned them, the few template ids
that close the turn, and the tool output block. The transcript is never re-rendered, so the trainer
scores exactly the ids the sampler saw.

Earlier turns' thinking stays in the context as sampled. For a tool loop this is also what the
Qwen3.5/3.6 template renders (it keeps reasoning for every assistant turn after the last real user
query), so the context matches the template's own rendering of the conversation.
"""
from __future__ import annotations

from dataclasses import dataclass

_A = "\x00assistant-sentinel\x00"
_T = "\x00tool-sentinel\x00"


@dataclass(frozen=True)
class ChatFormat:
    """The template pieces between turns, derived once from the tokenizer's chat template.

    - ``turn_close``: the text the template writes after an assistant message's content
      (``<|im_end|>\\n``).
    - ``tool_open`` / ``tool_close``: the text around a tool result, up to and including the next
      generation prompt (``<|im_start|>user\\n<tool_response>\\n`` and
      ``\\n</tool_response><|im_end|>\\n<|im_start|>assistant\\n<think>\\n``).
    - ``user_open`` / ``user_close``: the same around a plain user message (format-error replies).
    """
    turn_close: str
    tool_open: str
    tool_close: str
    user_open: str
    user_close: str

    @classmethod
    def from_tokenizer(cls, tok, tools: list) -> "ChatFormat":
        def render(msgs):
            return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)

        base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        with_tool = render(base + [{"role": "assistant", "content": _A}, {"role": "tool", "content": _T}])
        with_user = render(base + [{"role": "assistant", "content": _A}, {"role": "user", "content": _T}])
        close_t, tool_open, tool_close = _split(with_tool)
        close_u, user_open, user_close = _split(with_user)
        if close_t != close_u:
            raise ValueError(f"template closes assistant turns differently: {close_t!r} vs {close_u!r}")
        # Later turns must be sampled under the same generation prompt as the first turn.
        gen = render(base)[len(tok.apply_chat_template(base, tools=tools, tokenize=False)):]
        if not (gen and tool_close.endswith(gen) and user_close.endswith(gen)):
            raise ValueError(f"generation prompt {gen!r} does not end the tool and user blocks")
        return cls(close_t, tool_open, tool_close, user_open, user_close)


def _split(rendered: str):
    after_a = rendered.split(_A, 1)[1]
    close_and_open, tail = after_a.split(_T, 1)
    # close_and_open = turn close + next message opening; the turn close is the template's
    # end-of-message text, which is the same for every role.
    marker = "<|im_end|>\n"
    if not close_and_open.startswith(marker):
        raise ValueError(f"unexpected assistant turn close: {close_and_open[:40]!r}")
    return marker, close_and_open[len(marker):], tail


class Tokens:
    """Tokenizer helpers. Tool output is encoded with special tokens split, so a file that contains
    ``<|im_start|>`` cannot inject a message boundary into the context."""

    def __init__(self, tok):
        self.tok = tok

    def template(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def plain(self, text: str) -> list[int]:
        try:
            return list(self.tok.encode(text, add_special_tokens=False, split_special_tokens=True))
        except TypeError:  # slow tokenizers without split_special_tokens
            return list(self.tok.encode(text.replace("<|", "< |"), add_special_tokens=False))

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def id(self, token: str) -> int | None:
        ids = self.tok.encode(token, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None
