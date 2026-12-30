from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

if TYPE_CHECKING:
    from app.router import HandleResult

EventKind = Literal["text", "audio", "unsupported"]


@dataclass(frozen=True)
class IncomingMessageEvent:
    session_id: str
    sender_id: str
    message_id: str
    kind: EventKind
    text: str | None = None
    audio_url: str | None = None


class EventDispatcher(Protocol):
    async def handle_event(self, event: IncomingMessageEvent) -> HandleResult: ...


def _verify_token() -> str:
    return os.getenv("IG_VERIFY_TOKEN", "change-me")


def _app_secret() -> bytes:
    return os.getenv("IG_APP_SECRET", "change-me").encode("utf-8")


def verify_signature(raw_body: bytes, signature_header: str | None) -> None:
    """Validate Meta HMAC-SHA256 signature against raw request bytes."""
    if not signature_header or not signature_header.startswith("sha256="):
        raise HTTPException(status_code=401, detail="Missing webhook signature")

    expected = hmac.new(_app_secret(), raw_body, hashlib.sha256).hexdigest()
    received = signature_header.removeprefix("sha256=")
    if not hmac.compare_digest(expected, received):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")


def extract_message_events(
    payload: Mapping[str, object],
) -> list[IncomingMessageEvent]:
    """Normalize Instagram webhook entries into internal message events."""
    events: list[IncomingMessageEvent] = []

    entries = payload.get("entry", [])
    if not isinstance(entries, list):
        raise TypeError("Webhook entry must be a list")

    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("Webhook entry must be an object")
        messaging = entry.get("messaging", [])
        if not isinstance(messaging, list):
            raise TypeError("Webhook messaging must be a list")

        for item in messaging:
            if not isinstance(item, Mapping):
                raise TypeError("Webhook message item must be an object")
            message = item.get("message")
            sender = item.get("sender")
            if not isinstance(message, Mapping) or not isinstance(sender, Mapping):
                continue
            sender_id = sender.get("id")
            message_id = message.get("mid")
            if not isinstance(sender_id, str) or not sender_id:
                continue
            if not isinstance(message_id, str) or not message_id:
                continue

            session_id = f"ig:{sender_id}"
            text = message.get("text")
            if isinstance(text, str):
                events.append(
                    IncomingMessageEvent(
                        session_id=session_id,
                        sender_id=sender_id,
                        message_id=message_id,
                        kind="text",
                        text=text,
                    )
                )
            else:
                attachments = message.get("attachments")
                if not isinstance(attachments, list) or not attachments:
                    continue
                first_attachment = attachments[0]
                attachment_type = (
                    first_attachment.get("type")
                    if isinstance(first_attachment, Mapping)
                    else None
                )
                attachment_payload = (
                    first_attachment.get("payload")
                    if isinstance(first_attachment, Mapping)
                    else None
                )
                audio_url = (
                    attachment_payload.get("url")
                    if isinstance(attachment_payload, Mapping)
                    else None
                )
                events.append(
                    IncomingMessageEvent(
                        session_id=session_id,
                        sender_id=sender_id,
                        message_id=message_id,
                        kind=(
                            "audio"
                            if attachment_type == "audio"
                            else "unsupported"
                        ),
                        audio_url=audio_url if isinstance(audio_url, str) else None,
                    )
                )
    return events


def create_app(router: EventDispatcher | None = None) -> FastAPI:
    """Create the app with an overridable dispatcher.

    Pass an EventRouter backed by PostgreSQL stores to use persistent state.
    """
    if router is None:
        from app.handlers import create_live_handlers
        from app.router import EventRouter

        text_handler, voice_handler = create_live_handlers()
        router = EventRouter(
            text_handler=text_handler,
            voice_handler=voice_handler,
        )

    app = FastAPI()
    app.state.router = router

    @app.get("/webhook/instagram", response_class=PlainTextResponse)
    async def verify_webhook(
        mode: str | None = Query(default=None, alias="hub.mode"),
        verify_token: str | None = Query(default=None, alias="hub.verify_token"),
        challenge: str | None = Query(default=None, alias="hub.challenge"),
    ) -> PlainTextResponse:
        if (
            mode != "subscribe"
            or verify_token is None
            or challenge is None
            or not hmac.compare_digest(verify_token, _verify_token())
        ):
            raise HTTPException(status_code=403, detail="Webhook verification failed")
        return PlainTextResponse(challenge)

    @app.post("/webhook/instagram")
    async def receive_webhook(request: Request) -> dict[str, object]:
        raw_body = await request.body()
        verify_signature(raw_body, request.headers.get("x-hub-signature-256"))
        try:
            payload = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from error
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Webhook payload must be an object")

        try:
            events = extract_message_events(payload)
        except TypeError as error:
            raise HTTPException(
                status_code=400,
                detail="Invalid webhook event structure",
            ) from error
        counts = {"processed": 0, "duplicate": 0, "unsupported": 0}
        event_router: EventDispatcher = request.app.state.router
        for event in events:
            result = await event_router.handle_event(event)
            counts[result.status] += 1
        return {
            "status": "ok",
            "received": len(events),
            "results": counts,
        }

    return app