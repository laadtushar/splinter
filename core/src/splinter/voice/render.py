"""ChatML rendering of a training example and the loss mask, without a tokenizer or torch (so the masks are unit-tested).

`render_chatml(messages, loss_turns)` returns the text and the character spans the loss is computed on. A loss turn's span is its
content and the closing `<|im_end|>`, so the model learns to stop; the role header (`<|im_start|>assistant\\n`) and the newline after
the end marker are context. Only an assistant turn (the Owner's) may carry loss. `token_labels` turns the spans into per-token
labels from a fast tokenizer's offset mapping: a token is a loss token when it lies inside a span.

The template is ChatML, written here and not read from the tokenizer, because a base model's tokenizer may carry no chat template
(Qwen3-Base's special tokens exist; whether their embeddings are trained is not verified [U]). Nothing here reads Record text for
any purpose but placing it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
# Copied from `generate.py` (slice 3, branch claude/feature/voice-local-generator, commit 42dc74b), which prompts the adapter in this
# format: the export and the trainer must render exactly as it does. A test pins the sha256; a change here changes it on purpose.
TEMPLATE_VERSION = "plain-chatml-v1"
TEMPLATE_SPEC = {
    "version": TEMPLATE_VERSION,
    "turn_open": "<|im_start|>{role}\n",
    "turn_close": "<|im_end|>\n",
    "system_join": "\n\n",  # the text of every system block, in order, one system turn
    "assistant_open": "<|im_start|>assistant\n",  # the prompt ends here; the model writes the reply
}
TEMPLATE_SHA256 = hashlib.sha256(json.dumps(TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
IGNORE = -100  # the label a loss function skips
Span = tuple[int, int]


class RenderError(ValueError):
    """An example that cannot be rendered; names an index, never text."""


def render_chatml(messages: Sequence[Mapping[str, str]], loss_turns: Sequence[int]) -> tuple[str, list[Span]]:
    loss = set(loss_turns)
    if not messages or any(i < 0 or i >= len(messages) for i in loss):
        raise RenderError("loss_turns names a message that does not exist")
    parts: list[str] = []
    spans: list[Span] = []
    size = 0
    for i, m in enumerate(messages):
        if i in loss and m["role"] != "assistant":
            raise RenderError(f"message {i}: loss on a turn that is not the Owner's (assistant)")
        head = TEMPLATE_SPEC["turn_open"].format(role=m["role"])
        body = m["content"] + IM_END  # the target is the reply followed by <|im_end|>
        if i in loss:
            spans.append((size + len(head), size + len(head) + len(body)))
        piece = f"{head}{body}" + TEMPLATE_SPEC["turn_close"][len(IM_END):]
        parts.append(piece)
        size += len(piece)
    return "".join(parts), spans


def token_labels(input_ids: Sequence[int], offsets: Sequence[tuple[int, int]], spans: Sequence[Span]) -> list[int]:
    """`input_ids` where the token lies inside a loss span, else IGNORE. A token belongs to a span when its characters do (start inside,
    end inside); a token that straddles a span edge counts as loss only if it starts inside, so a role header is never learned."""
    if len(input_ids) != len(offsets):
        raise RenderError("input_ids and offsets differ in length")
    return [tok if any(a <= s < b and e <= b for a, b in spans) else IGNORE for tok, (s, e) in zip(input_ids, offsets)]


def drop_oldest_context(messages: Sequence[Mapping[str, str]], loss_turns: Sequence[int]) -> tuple[list[Mapping[str, str]], list[int]] | None:
    """The example without its oldest message, or None when only the target is left (the target is never dropped)."""
    if len(messages) <= 1 or min(loss_turns) == 0:
        return None
    return list(messages[1:]), [i - 1 for i in loss_turns]
