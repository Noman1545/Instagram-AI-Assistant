"""Default-safe reply handler factories for LLM, RAG, and voice integrations."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from app.ig_webhook import IncomingMessageEvent
from app.router import ConversationMessage, HandlerReply, ReplyHandler

logger = logging.getLogger(__name__)

DEFAULT_REPLY = "I could not process that message right now. Please try again."


class TextCompletion(Protocol):
    async def __call__(
        self,
        prompt: str,
        history: Sequence[ConversationMessage],
    ) -> str: ...


class SpeechToText(Protocol):
    async def __call__(self, event: IncomingMessageEvent) -> str: ...


class TextToSpeech(Protocol):
    async def __call__(self, text: str) -> bytes: ...


def create_text_reply_handler(
    completion: TextCompletion | None = None,
    *,
    fallback: str = DEFAULT_REPLY,
) -> ReplyHandler:
    """Create a text handler with an explicit fallback for empty or failed replies."""

    async def handle(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str:
        if completion is None or event.text is None or not event.text.strip():
            return fallback
        try:
            reply = await completion(event.text, history)
        except Exception:
            logger.exception("Text reply generation failed")
            return fallback
        return reply if reply and reply.strip() else fallback

    return handle


def create_voice_reply_handler(
    speech_to_text: SpeechToText | None = None,
    completion: TextCompletion | None = None,
    text_to_speech: TextToSpeech | None = None,
    *,
    fallback: str = DEFAULT_REPLY,
) -> ReplyHandler:
    """Create an STT-to-completion handler with optional speech synthesis."""

    async def handle(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str | HandlerReply:
        if speech_to_text is None or completion is None:
            return fallback
        try:
            transcript = await speech_to_text(event)
            if not transcript or not transcript.strip():
                return fallback
            reply = await completion(transcript, history)
            if not reply or not reply.strip():
                return fallback
            if text_to_speech is None:
                return reply
            audio = await text_to_speech(reply)
        except Exception:
            logger.exception("Voice reply generation failed")
            return fallback
        return HandlerReply(text=reply, audio=audio) if audio else reply

    return handle
