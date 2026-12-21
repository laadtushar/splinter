"""The local model's prompt format, one training example's text and its loss mask, without a tokenizer or torch (so all three are
unit-tested). `generate.py` prompts with `render_prompt`, `train.py` trains on `render_example`, and both write turns with the one
function `_turn`, so the adapter is prompted in the format it was trained on. Nothing here reads Record text for any purpose but placing it.

**The format** (template v3, 2026-12-21) is plain text, because Qwen3-4B-Base is a base model: the system text and a blank line, then one
line-start label per turn (`User: ...`, `Assistant: ...`), then an open `Assistant:` the model completes. A reply ends on `<|endoftext|>`,
the end token the base model was trained with. FastChat's Vicuna v1.1 trained a base model on the same shape (`USER: ... ASSISTANT: ...</s>`:
plain-text labels, the reply ending on the base model's own end token).

**Why not ChatML** (v1 and v2 used it). In Qwen3-4B-Base the rows of `<|im_start|>` and `<|im_end|>` in the embedding, which is also the
output layer (tied weights), were never trained, and LoRA on the linear layers cannot change them. Measured on 2026-12-21
(docs/RESEARCH_LOG.md): an adapter trained to end on `<|im_end|>` gave it probability 0.0004 at the true end of a reply (v1; the same
defect is QwenLM/Qwen3 issue 1064 and huggingface/trl issue 8827), and the base model, prompted with these markers for a plain reply, copied
its prompt or an evidence line back instead of answering in 6 of 8 cases. Arms A0 and A2 are that base model, so the format would have handicapped the comparators.
With plain labels it answered 8 of 8.

`render_example(messages, loss_turns)` returns the text and the character spans the loss is computed on: a loss turn's reply with the
space before it and the end token after it. The label and the newline after the end token are context. Only an assistant turn (the
Owner's) may carry loss. `token_labels` turns the spans into per-token labels from a fast tokenizer's offset mapping.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

REPLY_END = "<|endoftext|>"
# The one definition. A test pins the sha256; a change here changes it on purpose, and the trainer refuses an export of another template.
TEMPLATE_VERSION = "plain-turns-v3"
TEMPLATE_SPEC = {
    "version": TEMPLATE_VERSION,
    "labels": {"user": "User:", "assistant": "Assistant:"},
    "system": "{text}\n\n",  # the text of every system block, in order; left out when there is none
    "system_join": "\n\n",
    "turn": "{label} {text}\n",
    "assistant_open": "Assistant:",  # the prompt ends here, without a space: the reply's first token carries it
    "reply_end": REPLY_END,  # what the model must write to end its reply: the last token of the loss span
}
TEMPLATE_SHA256 = hashlib.sha256(json.dumps(TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
REPLY_OPEN = " "  # what stands between the open label and the reply: a first token is scored with it (`" A"`)
TURN_STARTS = tuple(f"\n{label}" for label in TEMPLATE_SPEC["labels"].values())  # a model that writes one has gone on to the next turn
IGNORE = -100  # the label a loss function skips
Span = tuple[int, int]


class RenderError(ValueError):
    """An example that cannot be rendered; names an index, never text."""


def _turn(role: str, text: str, end: str = "") -> str:
    if role not in TEMPLATE_SPEC["labels"]:
        raise RenderError("a turn's role is neither user nor assistant")
    return TEMPLATE_SPEC["turn"].format(label=TEMPLATE_SPEC["labels"][role], text=text + end)


def render_prompt(system: Sequence[str], turns: Sequence[tuple[str, str]]) -> str:
    """The prompt: the system blocks' text, one `(role, text)` turn after another, then the open assistant label."""
    text = TEMPLATE_SPEC["system_join"].join(system)
    return (TEMPLATE_SPEC["system"].format(text=text) if text else "") + "".join(_turn(r, t) for r, t in turns) + TEMPLATE_SPEC["assistant_open"]


def render_example(messages: Sequence[Mapping[str, str]], loss_turns: Sequence[int]) -> tuple[str, list[Span]]:
    loss = set(loss_turns)
    if not messages or any(i < 0 or i >= len(messages) for i in loss):
        raise RenderError("loss_turns names a message that does not exist")
    parts: list[str] = []
    spans: list[Span] = []
    size = 0
    for i, m in enumerate(messages):
        if i in loss and m["role"] != "assistant":
            raise RenderError(f"message {i}: loss on a turn that is not the Owner's (assistant)")
        piece = _turn(m["role"], m["content"], REPLY_END if i in loss else "")
        if i in loss:  # everything after the label, up to and including the end token; the turn's closing newline is not learned
            spans.append((size + len(TEMPLATE_SPEC["assistant_open"]), size + len(piece) - 1))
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
