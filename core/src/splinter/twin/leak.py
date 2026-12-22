"""Leak checks on a draft reply to a Grantee, and the name swap (spec §6 steps 9 and 10, §7, S4).

Two flags are built here; the other two of §7's table (`sensitive_third_party`, `verbatim_other_friend`)
are not (S4 scope names the Vault and the name flag only).

  * `vault`: the draft repeats wording from a Vault item. The Vault never reaches Postgres or the core
    host (ADR 0002), so the only thing the host can hold is a keyed hash index of word n-grams of the
    Vault items (`VaultIndex`: the design's "Vault canary/hash index"). The index is built in the
    private store, carries no text, and is optional: the first defence is that no Vault Record is in a
    Grantee's reach at all (RLS), this one catches wording that got there some other way. A match
    dodges at once, with no retry.
  * `name`: a Pseudonym in the draft. There is no reverse map and no key at reply time (#40), so a
    Pseudonym is never turned back into a real name. The Grantee's own Pseudonym becomes the display
    name on their Grant row; any other becomes the relationship class the Owner's config gives it
    ("a college friend"); a Pseudonym with no class cannot be swapped and *survives*, which asks for the one
    regeneration (ask.py). `survivors` is what the caller must act on; the text returned never has a
    Pseudonym the swap could place, and `contains_pseudonym` is the last check before any text goes out.

Nothing here logs or stores text. A flag carries a kind, Record ids and an outcome.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..privacy.pseudonyms import PREFIX
from .config import OwnerConfig
from .seams import GranteeLabel

# --- Pseudonyms -------------------------------------------------------------------------------------
# `Pseudonymiser` writes `Person-` and 8 base32 characters (`privacy.pseudonyms.PSEUDONYM`). A model may
# change the case or the hyphen, so detection is looser than the format: any case, any dash or an
# underscore, no word boundary after the 8 characters (more is safer). A real word of that shape
# ("person-centered") is a false positive; it costs one regeneration, never a leak.
_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2212_"
_GAP = "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]*"  # invisible characters a writer could slip in
_LOOSE = re.compile(
    r"(?<![a-z0-9])" + _GAP.join(re.escape(c) for c in PREFIX.rstrip("-").lower()) + _GAP + "[" + re.escape(_DASHES) + "]"
    + _GAP + _GAP.join("[a-z2-7]" for _ in range(8)), re.IGNORECASE)
_INVISIBLE = re.compile(_GAP.replace("*", "+"))


def _letters(match: str) -> str:
    """The 8 base32 characters of a matched Pseudonym, lower case, invisible characters dropped."""
    return _INVISIBLE.sub("", match)[-8:].lower()


def _fold(text: str) -> str:
    """NFKC, invisible format characters removed: what a reader sees, for the last-resort check."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


def canonical(pseudonym: str) -> str:
    """`Person-abcdefgh` in the form `Pseudonymiser` writes it."""
    m = _LOOSE.search(_fold(pseudonym))
    return PREFIX + _letters(m.group(0)) if m else pseudonym


def pseudonyms_in(text: str) -> list[str]:
    """Every Pseudonym in `text`, canonical form, in order, duplicates kept; spellings with a different
    case, dash or invisible characters count."""
    return [PREFIX + _letters(m.group(0)) for m in _LOOSE.finditer(_fold(text))]


def contains_pseudonym(text: str) -> bool:
    return bool(_LOOSE.search(_fold(text)))


def role_phrase(relationship_class: str) -> str:
    """'classmate' -> 'a classmate'; 'old friend' -> 'an old friend'; underscores read as spaces."""
    label = " ".join(relationship_class.replace("_", " ").split())
    return ("an " if label[:1].lower() in "aeiou" else "a ") + label


@dataclass(frozen=True)
class SwapResult:
    text: str
    own: int  # the Grantee's own Pseudonym, turned into their display name
    roles: int  # another person's Pseudonym, turned into a role
    survivors: int  # Pseudonyms that could not be swapped and are still in `text` (as they were written)


def swap_names(text: str, grantee: GranteeLabel | None, config: OwnerConfig) -> SwapResult:
    """The name swap of §6 step 10, over one draft. `grantee` is None for an Owner chat, where every
    Pseudonym is a role (no real names, since no reverse map is on the host)."""
    own = roles = survivors = 0
    own_pseudonym = canonical(grantee.pseudonym) if grantee else None
    classes = {canonical(p): c for p, c in config.relationship_classes.items()}

    def replace(m: re.Match) -> str:
        nonlocal own, roles, survivors
        pseudonym = PREFIX + _letters(m.group(0))
        if own_pseudonym and pseudonym == own_pseudonym:
            own += 1
            return grantee.display_name
        if pseudonym in classes:
            roles += 1
            return role_phrase(classes[pseudonym])
        survivors += 1
        return m.group(0)

    out = _LOOSE.sub(replace, text)
    # a Pseudonym the pattern above did not catch but a reader would still see (invisible characters
    # inside it) cannot be placed either: it is a survivor
    hidden = max(0, len(pseudonyms_in(out)) - survivors)
    return SwapResult(out, own, roles, survivors + hidden)


def label_roles(text: str, config: OwnerConfig) -> str:
    """`text` with the role after each mapped Pseudonym: 'Person-abcdefgh (classmate)', as
    `prompts.speaker_label` writes a speaker. For whoever checks a reply
    whose names `swap_names` has already turned into roles: the evidence then names the same role, and two people of
    one class stay apart."""
    classes = {canonical(p): c for p, c in config.relationship_classes.items()}

    def add(m: re.Match) -> str:
        role = classes.get(PREFIX + _letters(m.group(0)))
        return f"{m.group(0)} ({' '.join(role.replace('_', ' ').split())})" if role else m.group(0)

    return _LOOSE.sub(add, text)


# --- the Vault --------------------------------------------------------------------------------------
SHINGLE_WORDS = 5  # a 5-word run is specific enough to be a Vault Record's wording and rare in ordinary chat
MIN_SHINGLE_WORDS = 3  # a shorter Vault message contributes nothing: too short to tell from chat
DIGEST_BYTES = 8
_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


class VaultIndex:
    """Keyed hashes of the word n-grams of Vault items, each pointing at its item's `content_hash`.

    No text is held and the hashes are keyed (HMAC-SHA256, 8 bytes), so the file cannot be matched
    against a dictionary without the key. Built where the Vault lives (`from_items`), saved with
    `save`, loaded with `load` on the service. An empty index flags nothing."""

    def __init__(self, key: bytes, entries: Mapping[bytes, Iterable[bytes]] | None = None):
        if len(key) < 16:
            raise ValueError("vault index key must be at least 16 bytes")
        self._key = key
        self._entries: dict[bytes, tuple[bytes, ...]] = {d: tuple(sorted(set(ids))) for d, ids in (entries or {}).items()}

    def _digests(self, words: list[str], sizes: Iterable[int]) -> set[bytes]:
        return {hmac.new(self._key, " ".join(words[i:i + n]).encode("utf-8"), hashlib.sha256).digest()[:DIGEST_BYTES]
                for n in sizes if 0 < n <= len(words) for i in range(len(words) - n + 1)}

    @classmethod
    def from_items(cls, key: bytes, items: Iterable[tuple[bytes, str]]) -> VaultIndex:
        """`items`: (content_hash, text) of each Vault item, as `VaultItem` gives them."""
        index = cls(key)
        entries: dict[bytes, set[bytes]] = {}
        for content_hash, text in items:
            words = _words(text)
            n = min(SHINGLE_WORDS, len(words))  # a long message by its 5-word runs, a short one whole
            for d in index._digests(words, [n] if n >= MIN_SHINGLE_WORDS else []):
                entries.setdefault(d, set()).add(bytes(content_hash))
        index._entries = {d: tuple(sorted(ids)) for d, ids in entries.items()}
        return index

    def find(self, text: str) -> tuple[bytes, ...]:
        """The Vault items whose wording `text` repeats (sorted ids); empty when none. A short Vault message
        (3 or 4 words) is found wherever those exact words run on in `text`."""
        hits: set[bytes] = set()
        for d in self._digests(_words(text), range(MIN_SHINGLE_WORDS, SHINGLE_WORDS + 1)):
            hits.update(self._entries.get(d, ()))
        return tuple(sorted(hits))

    def __len__(self) -> int:
        return len(self._entries)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"v": 1, "entries": {d.hex(): [i.hex() for i in ids] for d, ids in self._entries.items()}}),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, key: bytes) -> VaultIndex:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(key, {bytes.fromhex(d): [bytes.fromhex(i) for i in ids] for d, ids in raw["entries"].items()})


@dataclass(frozen=True)
class LeakFlag:
    """One flag as stored in `twin_turn.leak_flags` and `failure_log`: never any text."""

    kind: str  # 'vault' | 'name'
    record_ids: tuple[bytes, ...]
    outcome: str  # vault: 'dodged'; name: 'role_swapped' | 'regenerated' | 'refused'

    def as_json(self) -> dict:
        return {"kind": self.kind, "record_ids": [i.hex() for i in self.record_ids], "outcome": self.outcome}


def vault_from_env(env: Mapping[str, str], *, friend_chat: bool) -> VaultIndex | None:
    """The Vault flag's index, failing closed: with friend chat on, an unset SPLINTER_VAULT_INDEX stops the
    service. `none` is the deliberate opt-out; it takes no key."""
    path, key = env.get("SPLINTER_VAULT_INDEX"), env.get("SPLINTER_VAULT_INDEX_KEY")
    if path == "none":
        if key:
            raise RuntimeError("SPLINTER_VAULT_INDEX is 'none': unset SPLINTER_VAULT_INDEX_KEY")
        return None
    if bool(path) != bool(key):
        raise RuntimeError("set both SPLINTER_VAULT_INDEX and SPLINTER_VAULT_INDEX_KEY")
    if not path:
        if friend_chat:
            raise RuntimeError("friend chat is on (SPLINTER_FROZEN_MANIFEST is set): set SPLINTER_VAULT_INDEX to the "
                               "index path, or to 'none' to run without the Vault flag on purpose")
        return None
    return VaultIndex.load(path, bytes.fromhex(key))
