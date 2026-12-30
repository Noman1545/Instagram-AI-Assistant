"""Resolve numeric Instagram sender IDs to fixed, safe tone profiles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard

ProfileRole = Literal["friend", "bestie", "gf", "default"]

PROFILE_TONES: dict[ProfileRole, str] = {
    "friend": "Use friendly playful banter; keep teasing kind and light.",
    "bestie": (
        "Use a casual close-friend vibe with light inside-joke energy; "
        "do not invent personal history."
    ),
    "gf": "Be warm, sweet, and affectionate while staying respectful.",
    "default": "Use a witty, friendly tone; keep it natural and concise.",
}


def _is_profile_role(value: str) -> TypeGuard[ProfileRole]:
    return value in PROFILE_TONES


@dataclass(frozen=True)
class SenderProfile:
    role: ProfileRole
    tone_instruction: str


class SenderProfileResolver:
    """Map numeric sender IDs to roles without accepting arbitrary prompt text."""

    def __init__(self, sender_roles: Mapping[str, ProfileRole] | None = None) -> None:
        roles: dict[str, ProfileRole] = {}
        for sender_id, role in (sender_roles or {}).items():
            if not sender_id.isdecimal():
                raise ValueError("Profile sender IDs must contain digits only")
            if not _is_profile_role(role):
                raise ValueError(f"Unsupported sender profile role: {role}")
            roles[sender_id] = role
        self._sender_roles = roles

    @classmethod
    def from_file(cls, path: Path) -> SenderProfileResolver:
        """Load a ``senders`` mapping; a missing file means no configured profiles."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid sender profile JSON in {path}") from error

        if not isinstance(data, dict):
            raise TypeError("Sender profile configuration must be a JSON object")
        senders = data.get("senders", {})
        if not isinstance(senders, dict):
            raise TypeError("'senders' must be a JSON object")
        if any(
            not isinstance(sender_id, str) or not isinstance(role, str)
            for sender_id, role in senders.items()
        ):
            raise TypeError("Sender profile keys and roles must be strings")
        roles: dict[str, ProfileRole] = {}
        for sender_id, role in senders.items():
            if not _is_profile_role(role):
                raise ValueError(f"Unsupported sender profile role: {role}")
            roles[sender_id] = role
        return cls(roles)

    def resolve(self, sender_id: str) -> SenderProfile:
        """Return the configured role and its fixed tone instruction."""
        role = self._sender_roles.get(sender_id, "default")
        return SenderProfile(role=role, tone_instruction=PROFILE_TONES[role])
