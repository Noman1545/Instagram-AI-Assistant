"""Dispatch normalized Instagram events to injectable conversation handlers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from app.profiles import ProfileRole
from app.reel_bursts import (
    InMemoryReelBurstCounter,
    REEL_BURST_REPLIES,
    ReelBurstCounter,
)

if TYPE_CHECKING:
    from app.ig_webhook import IncomingMessageEvent

logger = logging.getLogger(__name__)

MessageRole = Literal["user", "assistant"]
HandleStatus = Literal["processed", "duplicate", "unsupported"]


@dataclass(frozen=True)
class ConversationMessage:
    role: MessageRole
    content: str
    profile_role: ProfileRole = "default"


@dataclass(frozen=True)
class HandleResult:
    status: HandleStatus
    reply: str | HandlerReply | None = None


@dataclass(frozen=True)
class HandlerReply:
    text: str
    audio: bytes | None = None


class IdempotencyStore(Protocol):
    """Atomic per-message claim interface for pluggable persistence backends."""

    async def claim(self, session_id: str, message_id: str) -> bool: ...

    async def mark_processed(self, session_id: str, message_id: str) -> None: ...

    async def release(self, session_id: str, message_id: str) -> None: ...


class ConversationMemoryStore(Protocol):
    """History interface; implementations should persist each turn atomically."""

    async def load_history(
        self,
        session_id: str,
        limit: int = 20,
    ) -> Sequence[ConversationMessage]: ...

    async def save_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        profile_role: ProfileRole = "default",
    ) -> None: ...

    async def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        profile_role: ProfileRole = "default",
    ) -> None: ...


class ReplyHandler(Protocol):
    async def __call__(
        self,
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str | HandlerReply: ...


class BurstReplySender(Protocol):
    async def __call__(self, sender_id: str, text: str) -> bool: ...


MessageIdempotencyStore = IdempotencyStore
ConversationMemory = ConversationMemoryStore


class InMemoryMessageIdempotencyStore:
    """In-process idempotency store; replace with a shared database in production."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._in_flight: set[tuple[str, str]] = set()
        self._processed: set[tuple[str, str]] = set()

    async def claim(self, session_id: str, message_id: str) -> bool:
        key = (session_id, message_id)
        async with self._lock:
            if key in self._in_flight or key in self._processed:
                return False
            self._in_flight.add(key)
            return True

    async def mark_processed(self, session_id: str, message_id: str) -> None:
        key = (session_id, message_id)
        async with self._lock:
            if key not in self._in_flight:
                raise RuntimeError("Cannot complete an unclaimed message")
            self._in_flight.remove(key)
            self._processed.add(key)

    async def release(self, session_id: str, message_id: str) -> None:
        async with self._lock:
            self._in_flight.discard((session_id, message_id))


class InMemoryConversationMemory:
    """Thread-safe in-process conversation history for development and tests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._histories: dict[str, list[ConversationMessage]] = {}

    async def load_history(
        self,
        session_id: str,
        limit: int = 20,
    ) -> tuple[ConversationMessage, ...]:
        if limit < 1:
            raise ValueError("limit must be positive")
        async with self._lock:
            return tuple(self._histories.get(session_id, ())[-limit:])

    async def save_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        profile_role: ProfileRole = "default",
    ) -> None:
        async with self._lock:
            history = self._histories.setdefault(session_id, [])
            history.append(
                ConversationMessage(
                    role=role,
                    content=content,
                    profile_role=profile_role,
                )
            )

    async def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        profile_role: ProfileRole = "default",
    ) -> None:
        async with self._lock:
            history = self._histories.setdefault(session_id, [])
            history.extend(
                (
                    ConversationMessage(
                        role="user",
                        content=user_message,
                        profile_role=profile_role,
                    ),
                    ConversationMessage(
                        role="assistant",
                        content=assistant_message,
                        profile_role=profile_role,
                    ),
                )
            )


class EventRouter:
    """Route events and persist successful turns with message-id deduplication."""

    def __init__(
        self,
        *,
        text_handler: ReplyHandler,
        voice_handler: ReplyHandler,
        memory: ConversationMemoryStore | None = None,
        idempotency_store: IdempotencyStore | None = None,
        reel_burst_counter: ReelBurstCounter | None = None,
        burst_reply_sender: BurstReplySender | None = None,
    ) -> None:
        self._text_handler = text_handler
        self._voice_handler = voice_handler
        self._memory = memory if memory is not None else InMemoryConversationMemory()
        self._idempotency_store = (
            idempotency_store
            if idempotency_store is not None
            else InMemoryMessageIdempotencyStore()
        )
        self._reel_burst_counter = (
            reel_burst_counter
            if reel_burst_counter is not None
            else InMemoryReelBurstCounter()
        )
        self._burst_reply_sender = burst_reply_sender

    async def handle_event(self, event: IncomingMessageEvent) -> HandleResult:
        """Process one event; failed handlers leave history and claims retryable."""
        store = self._idempotency_store
        if not await store.claim(event.session_id, event.message_id):
            return HandleResult(status="duplicate")

        completed = False
        try:
            if event.burst_candidate:
                decision = await self._reel_burst_counter.record_candidate(
                    event.session_id,
                    event.sender_id,
                    event.message_id,
                    event.profile_role,
                    REEL_BURST_REPLIES[event.profile_role],
                )
                if not decision.should_reply:
                    logger.info(
                        "Instagram DM sender_id=%s resolved_role=%s "
                        "burst_candidate=true count=%s cooldown_suppressed=%s",
                        event.sender_id,
                        event.profile_role,
                        decision.candidate_count,
                        decision.cooldown_suppressed,
                    )
                    await store.mark_processed(event.session_id, event.message_id)
                    completed = True
                    return HandleResult(status="unsupported")

                if decision.reply is None or decision.variant_index is None:
                    raise RuntimeError("Burst reply was not selected")
                if self._burst_reply_sender is not None:
                    try:
                        sent = await self._burst_reply_sender(
                            event.sender_id,
                            decision.reply,
                        )
                        if not sent:
                            raise RuntimeError("Burst reply sender did not send")
                    except BaseException:
                        await self._reel_burst_counter.release_reply(
                            event.session_id,
                            event.message_id,
                            decision.variant_index,
                        )
                        raise
                await self._memory.save_turn(
                    event.session_id,
                    f"[reel/share burst: {decision.candidate_count} items]",
                    decision.reply,
                    event.profile_role,
                )
                await store.mark_processed(event.session_id, event.message_id)
                completed = True
                logger.info(
                    "Instagram DM sender_id=%s resolved_role=%s "
                    "burst_triggered=true variant_index=%s",
                    event.sender_id,
                    event.profile_role,
                    decision.variant_index,
                )
                return HandleResult(status="processed", reply=decision.reply)

            if event.kind == "unsupported":
                await store.mark_processed(event.session_id, event.message_id)
                completed = True
                return HandleResult(status="unsupported")

            if event.kind == "text":
                handler = self._text_handler
            elif event.kind == "audio":
                handler = self._voice_handler
            else:
                raise ValueError(f"Unknown event kind: {event.kind}")

            history = await self._memory.load_history(event.session_id)
            reply = await handler(event, history)
            logger.info(
                "Instagram DM sender_id=%s resolved_role=%s burst_triggered=false",
                event.sender_id,
                event.profile_role,
            )
            user_message = event.text if event.text is not None else "[audio message]"
            assistant_message = reply.text if isinstance(reply, HandlerReply) else reply
            await self._memory.save_turn(
                event.session_id,
                user_message,
                assistant_message,
                event.profile_role,
            )
            await store.mark_processed(event.session_id, event.message_id)
            completed = True
            return HandleResult(status="processed", reply=reply)
        finally:
            if not completed:
                await store.release(event.session_id, event.message_id)

    async def handle(self, event: IncomingMessageEvent) -> HandleResult:
        """Backward-compatible alias for :meth:`handle_event`."""
        return await self.handle_event(event)
