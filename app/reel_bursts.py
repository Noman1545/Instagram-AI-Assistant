"""Reel/share burst detection and role-specific rotating replies."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from app.profiles import ProfileRole

BURST_THRESHOLD = 4
BURST_WINDOW = timedelta(seconds=10)
BURST_COOLDOWN = timedelta(seconds=60)

REEL_BURST_REPLIES: dict[ProfileRole, tuple[str, ...]] = {
    "default": (
        "4 reels ek saath?! Algorithm ka data plan kharid liya kya? Main assistant hoon — thora break le lo.",
        "4 reels ek saath?! Server ko ICU bhejna parega; thora reham karo.",
        "Itni reels to cinema hall mein bhi nahi chalti. Agla round baad mein!",
    ),
    "friend": (
        "Bhai 4 reels? Feed ko kidnap kar rakha hai kya? Thora saans lene do.",
        "Oye yaar, 4 reels ka attack? Itna content digest karne ka budget nahi.",
        "Bhai reel-mela laga diya kya? Ek-do bhejo to sahi.",
    ),
    "bestie": (
        "Oye 4 reels?! Bestie quota full ho gaya — baqi kal dekh lenge.",
        "4 reels ek saath?! Emergency mute nahi, bas thora break chahiye.",
        "Acha ji, 4 reels? Agla reply sirf 😂 hoga, thora pause lo.",
    ),
    "gf": (
        "4 reels ke attack se system hang ho gaya — ek-do bhejo to dil se dekhoon.",
        "4 reels ek saath?! Thora ruk ke bhejo, phir full attention milegi.",
        "Acha itni reels? Pehle ek chhota sa pause, phir baat.",
    ),
}


@dataclass(frozen=True)
class BurstDecision:
    candidate_count: int
    should_reply: bool
    cooldown_suppressed: bool = False
    variant_index: int | None = None
    reply: str | None = None


class ReelBurstCounter(Protocol):
    async def record_candidate(
        self,
        session_id: str,
        sender_id: str,
        message_id: str,
        profile_role: ProfileRole,
        reply_pool: Sequence[str],
    ) -> BurstDecision: ...

    async def release_reply(
        self,
        session_id: str,
        message_id: str,
        variant_index: int,
    ) -> None: ...


@dataclass
class _SenderState:
    window_started_at: datetime
    candidate_count: int = 0
    cooldown_until: datetime | None = None
    next_variant_index: int = 0
    pending_message_id: str | None = None


class InMemoryReelBurstCounter:
    """Lock-protected burst state for local development and tests."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = asyncio.Lock()
        self._states: dict[str, _SenderState] = {}

    async def record_candidate(
        self,
        session_id: str,
        sender_id: str,
        message_id: str,
        profile_role: ProfileRole,
        reply_pool: Sequence[str],
    ) -> BurstDecision:
        del sender_id, profile_role
        if not reply_pool:
            raise ValueError("reply_pool must not be empty")

        now = self._clock()
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                state = _SenderState(window_started_at=now)
                self._states[session_id] = state

            if state.cooldown_until is not None and now < state.cooldown_until:
                return BurstDecision(
                    candidate_count=state.candidate_count,
                    should_reply=False,
                    cooldown_suppressed=True,
                )

            if now - state.window_started_at > BURST_WINDOW:
                state.window_started_at = now
                state.candidate_count = 0
            state.candidate_count += 1
            if state.candidate_count < BURST_THRESHOLD:
                return BurstDecision(
                    candidate_count=state.candidate_count,
                    should_reply=False,
                )

            variant_index = state.next_variant_index % len(reply_pool)
            reply = reply_pool[variant_index]
            state.next_variant_index += 1
            state.cooldown_until = now + BURST_COOLDOWN
            state.window_started_at = now
            state.candidate_count = 0
            state.pending_message_id = message_id
            return BurstDecision(
                candidate_count=BURST_THRESHOLD,
                should_reply=True,
                variant_index=variant_index,
                reply=reply,
            )

    async def release_reply(
        self,
        session_id: str,
        message_id: str,
        variant_index: int,
    ) -> None:
        del variant_index
        async with self._lock:
            state = self._states.get(session_id)
            if (
                state is None
                or state.pending_message_id != message_id
                or state.cooldown_until is None
            ):
                return
            state.next_variant_index -= 1
            state.cooldown_until = None
            state.window_started_at = self._clock()
            state.candidate_count = BURST_THRESHOLD - 1
            state.pending_message_id = None
