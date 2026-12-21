"""ChatML rendering of a training example and the loss mask, without a tokenizer or torch (so the masks are unit-tested).

`render_chatml(messages, loss_turns)` returns the text and the character spans the loss is computed on. A loss turn's span is its
content and the closing `<|endoftext|>`, so the model learns to stop; the role header (`<|im_start|>assistant\\n`) and the newline after
the end marker are context. Only an assistant turn (the Owner's) may carry loss. `token_labels` turns the spans into per-token
labels from a fast tokenizer's offset mapping: a token is a loss token when it lies inside a span.

The template is ChatML, written here and not read from the tokenizer, because a base model guarantees no chat template.
Nothing here reads Record text for any purpose but placing it.

**Why a reply ends on `<|endoftext|>` and not on `<|im_end|>`** (template v2, 2026-12-21). In Qwen3-4B-Base the `<|im_end|>` row of the
embedding, which is also the output layer (tied weights), was never trained: it is identical to the row of every other unused special
token, and LoRA on the linear layers cannot change it. So a model trained to end on it cannot: measured, probability 0.0004 at the true
end of a reply and 0 of 32 replies stopped (docs/RESEARCH_LOG.md; the same defect is QwenLM/Qwen3 issue 1064 and huggingface/trl issue
8827). `<|endoftext|>` is the end token the base model was trained with. Only the turn that carries loss ends on it. Turns in the prompt
close with `<|im_end|>` as before, because the base model learned `<|endoftext|>` as the border between unrelated documents.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

IM_START, IM_END, REPLY_END = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
# The one definition: `generate.py` imports it, so the adapter is prompted in the format it was trained on. A test pins the sha256; a
# change here changes it on purpose.
TEMPLATE_VERSION = "plain-chatml-v2"
TEMPLATE_SPEC = {
    "version": TEMPLATE_VERSION,
    "turn_open": "<|im_start|>{role}\n",
    "turn_close": "<|im_end|>\n",
    "system_join": "\n\n",  # the text of every system block, in order, one system turn
    "assistant_open": "<|im_start|>assistant\n",  # the prompt ends here; the model writes the reply
    "reply_end": REPLY_END,  # what the model must write to end its reply: the last token of the loss span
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
        end = TEMPLATE_SPEC["reply_end"] if i in loss else IM_END
        body = m["content"] + end  # a target is the reply followed by the token that ends it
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
