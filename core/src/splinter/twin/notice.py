"""The notice a Grantee sees before the first reply of every conversation (spec S4, §8).

The text is the Owner's own versioned template (`OwnerConfig.notice_template`, in `OwnerConfig.notice_language`) with
`{contact}` filled from the private config; changing `OwnerConfig.notice_version` is what forces every
conversation to be agreed to again. The template must say: that this is an AI, the purpose including
study use and training examples, what is stored (Transcripts and feedback), that the Owner can read it, which
companies store or process it (the accounts in `deploy/README.md`; what a Grantee types reaches the model
unchanged, because the server holds no Pseudonym key), the contact, the complaint route, how to withdraw and
that backups lag behind. Agreement is recorded by `PostgresAccessStore.agree`; nothing here touches a database.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import OwnerConfig

PURPOSE = "twin_chat: chatting with the Twin, and study use of Transcripts and feedback"


@dataclass(frozen=True)
class Notice:
    version: str
    language: str
    text: str


def current_notice(config: OwnerConfig) -> Notice:
    text = config.notice_template.replace("{contact}", config.contact_email).replace("{owner_name}", config.display_name)
    return Notice(config.notice_version, config.notice_language, text)


def is_agreed(config: OwnerConfig, *, notice_version: str, agreed_at) -> bool:
    """A conversation may be answered only after an agreement to the current notice version."""
    return agreed_at is not None and notice_version == config.notice_version
