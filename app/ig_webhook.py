from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections import defaultdict, deque
import logging
import os
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.control import ChatControl, create_control_router
from app.http_logging import format_http_status_error
from app.profiles import (
    PROFILE_TONES,
    ProfileRole,
    SenderProfile,
    SenderProfileResolver,
)

if TYPE_CHECKING:
    from app.router import HandleResult

load_dotenv(override=False)
logger = logging.getLogger(__name__)

EventKind = Literal["text", "audio", "unsupported"]


class RedactWebhookQueryStringMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        try:
            await self._app(scope, receive, send)
        finally:
            if (
                scope["type"] == "http"
                and scope.get("path") == "/webhook/instagram"
            ):
                scope["query_string"] = b""


@dataclass(frozen=True)
class IncomingMessageEvent:
    session_id: str
    sender_id: str
    message_id: str
    kind: EventKind
    text: str | None = None
    audio_url: str | None = None
    profile_role: ProfileRole = "default"
    tone_instruction: str | None = None
    burst_candidate: bool = False


class EventDispatcher(Protocol):
    async def handle_event(self, event: IncomingMessageEvent) -> HandleResult: ...


class ProfileResolver(Protocol):
    def resolve(self, sender_id: str) -> SenderProfile: ...


def _verify_token() -> str:
    return _clean_env_value("IG_VERIFY_TOKEN")


def _app_secret() -> bytes:
    return _clean_env_value("IG_APP_SECRET").encode("utf-8")


def _clean_env_value(name: str) -> str:
    value = os.getenv(name, "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1].strip()
    return value


def verify_signature(raw_body: bytes, signature_header: str | None) -> None:
    """Validate Meta HMAC-SHA256 signature against raw request bytes."""
    app_secret = _app_secret()
    if not app_secret:
        raise HTTPException(
            status_code=503,
            detail="Webhook signature validation is not configured",
        )
    if not signature_header or not signature_header.startswith("sha256="):
        raise HTTPException(status_code=401, detail="Missing webhook signature")

    expected = hmac.new(app_secret, raw_body, hashlib.sha256).hexdigest()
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
            # Our own outgoing messages come back as echoes; never answer them.
            if message.get("is_echo") is True:
                continue
            sender_id = sender.get("id")
            message_id = message.get("mid")
            if not isinstance(sender_id, str) or not sender_id:
                continue
            if not isinstance(message_id, str) or not message_id:
                continue

            session_id = f"ig:{sender_id}"
            text = message.get("text")
            attachments = message.get("attachments")
            has_burst_attachment = isinstance(attachments, list) and any(
                isinstance(attachment, Mapping)
                and attachment.get("type") != "audio"
                for attachment in attachments
            )
            shared_content = message.get("is_share") is True or "share" in message
            burst_candidate = has_burst_attachment or shared_content
            if isinstance(text, str):
                events.append(
                    IncomingMessageEvent(
                        session_id=session_id,
                        sender_id=sender_id,
                        message_id=message_id,
                        kind="text",
                        text=text,
                        burst_candidate=burst_candidate,
                    )
                )
            else:
                if (
                    not isinstance(attachments, list) or not attachments
                ) and not shared_content:
                    continue
                first_attachment = (
                    attachments[0]
                    if isinstance(attachments, list) and attachments
                    else None
                )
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
                        burst_candidate=burst_candidate,
                    )
                )
    return events


def extract_owner_commands(
    payload: Mapping[str, object],
) -> list[tuple[str, str]]:
    """Find /stop and /start typed by the account owner inside a chat."""
    commands: list[tuple[str, str]] = []
    for entry in payload.get("entry", []):
        for item in entry.get("messaging", []):
            message = item.get("message")
            recipient = item.get("recipient")
            if not isinstance(message, Mapping) or not isinstance(recipient, Mapping):
                continue
            text = message.get("text")
            friend_id = recipient.get("id")
            if message.get("is_echo") is not True or not isinstance(text, str):
                continue
            command = text.strip().lower()
            if command in {"/stop", "/start"} and isinstance(friend_id, str):
                commands.append((command, friend_id))
    return commands


MAX_EVENTS_PER_MINUTE = 10


def allow_event(recent: dict[str, deque[float]], sender_id: str) -> bool:
    """Protect the free Gemini quota from one person flooding the bot."""
    now = time.monotonic()
    times = recent[sender_id]
    while times and now - times[0] > 60:
        times.popleft()
    if len(times) >= MAX_EVENTS_PER_MINUTE:
        return False
    times.append(now)
    return True


def create_app(
    router: EventDispatcher | None = None,
    profile_resolver: ProfileResolver | None = None,
) -> FastAPI:
    """Create the app with an overridable dispatcher.

    Pass an EventRouter backed by PostgreSQL stores to use persistent state.
    """
    if profile_resolver is None:
        profile_path = Path(
            _clean_env_value("DM_PROFILES_PATH")
            or "config/dm_profiles.local.json"
        )
        profile_resolver = SenderProfileResolver.from_file(profile_path)

    missing_configuration = [
        name
        for name in ("IG_VERIFY_TOKEN", "IG_APP_SECRET")
        if not _clean_env_value(name)
    ]
    if missing_configuration:
        logger.warning(
            "Webhook configuration is incomplete; configure %s",
            ", ".join(missing_configuration),
        )

    database_url = _clean_env_value("DATABASE_URL")
    initialize_database = router is None and bool(database_url)
    if router is None:
        from app.handlers import create_live_burst_sender, create_live_handlers
        from app.router import EventRouter

        text_handler, voice_handler = create_live_handlers()
        burst_reply_sender = create_live_burst_sender()
        if database_url:
            from app.postgres_stores import (
                PostgresConversationMemory,
                PostgresIdempotencyStore,
                PostgresReelBurstCounter,
            )

            router = EventRouter(
                text_handler=text_handler,
                voice_handler=voice_handler,
                memory=PostgresConversationMemory(database_url),
                idempotency_store=PostgresIdempotencyStore(database_url),
                reel_burst_counter=PostgresReelBurstCounter(database_url),
                burst_reply_sender=burst_reply_sender,
            )
        else:
            router = EventRouter(
                text_handler=text_handler,
                voice_handler=voice_handler,
                burst_reply_sender=burst_reply_sender,
            )

    control = ChatControl(database_url if initialize_database else "")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        if initialize_database:
            from app.postgres_stores import initialize_postgres_tables

            await initialize_postgres_tables(database_url)
            await control.initialize()
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(RedactWebhookQueryStringMiddleware)
    app.state.router = router
    recent_events: dict[str, deque[float]] = defaultdict(deque)
    app.include_router(
        create_control_router(control, _clean_env_value("CONTROL_PASSWORD"))
    )
    # Private pause list set in hosting variables; invisible to the other person.
    always_paused = {
        value.strip()
        for value in _clean_env_value("PAUSED_SENDER_IDS").split(",")
        if value.strip()
    }

    @app.get("/webhook/instagram", response_class=PlainTextResponse)
    async def verify_webhook(
        mode: str | None = Query(default=None, alias="hub.mode"),
        verify_token: str | None = Query(default=None, alias="hub.verify_token"),
        challenge: str | None = Query(default=None, alias="hub.challenge"),
    ) -> PlainTextResponse:
        expected_token = _verify_token()
        if not expected_token:
            raise HTTPException(
                status_code=503,
                detail="Webhook verification is not configured",
            )
        if (
            mode != "subscribe"
            or verify_token is None
            or challenge is None
            or not hmac.compare_digest(verify_token, expected_token)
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
        counts = {"processed": 0, "duplicate": 0, "unsupported": 0, "failed": 0}
        event_router: EventDispatcher = request.app.state.router
        for command, friend_id in extract_owner_commands(payload):
            await control.set_paused(friend_id, command == "/stop")
            logger.info("Owner command applied: command=%s", command)
        for event in events:
            try:
                await control.record(event.sender_id, event.text)
                settings = await control.settings()
                chat = await control.chat(event.sender_id)
                if (
                    settings.get("enabled", "1") != "1"
                    or event.sender_id in always_paused
                    or chat.paused
                ):
                    counts["unsupported"] += 1
                    continue
                # Reels are left to the burst handler, which needs every one.
                if not event.burst_candidate and not allow_event(
                    recent_events, event.sender_id
                ):
                    logger.warning("Rate limit reached for one sender")
                    counts["unsupported"] += 1
                    continue
                profile = profile_resolver.resolve(event.sender_id)
                role, tone = profile.role, profile.tone_instruction
                if chat.role in PROFILE_TONES:
                    role, tone = chat.role, PROFILE_TONES[chat.role]
                if chat.notes:
                    tone += (
                        "\nPrivate notes from the owner about this person. Use them "
                        "naturally to adapt your reply; do not recite them: "
                        f"{chat.notes}"
                    )
                if settings.get("status"):
                    tone += (
                        "\nThe account owner set this status to share when "
                        f"relevant: {settings['status']}"
                    )
                event = dataclass_replace(
                    event,
                    profile_role=role,
                    tone_instruction=tone,
                )
                started = time.monotonic()
                result = await event_router.handle_event(event)
                logger.warning(
                    "Reply timing: seconds=%.1f status=%s",
                    time.monotonic() - started,
                    result.status,
                )
                counts[result.status] += 1
            except Exception as error:
                message_id = (
                    event.message_id
                    if len(event.message_id) <= 32
                    else "[REDACTED]"
                )
                if isinstance(error, httpx.HTTPStatusError):
                    message_id_secret = (
                        (event.message_id,)
                        if len(event.message_id) > 32
                        else ()
                    )
                    status_code, request_url, response_body = (
                        format_http_status_error(error, message_id_secret)
                    )
                    logger.error(
                        "Instagram webhook event failed; acknowledging delivery: "
                        "message_id=%s exception_type=%s status_code=%s "
                        "request_url=%s response_body=%s",
                        message_id,
                        type(error).__name__,
                        status_code,
                        request_url,
                        response_body,
                    )
                else:
                    logger.error(
                        "Instagram webhook event failed; acknowledging delivery: "
                        "message_id=%s exception_type=%s",
                        message_id,
                        type(error).__name__,
                    )
                counts["failed"] += 1
        return {
            "status": "ok",
            "received": len(events),
            "results": counts,
        }

    return app


app = create_app()