import asyncio
import hashlib
import hmac
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.handlers import (
    DEFAULT_REPLY,
    DEFAULT_GEMINI_MODEL,
    FALLBACK_REPLY,
    SYSTEM_PROMPT,
    ElevenLabsVoice,
    GeminiCompletion,
    MetaGraphDMClient,
    create_live_burst_sender,
    create_live_handlers,
    create_outbound_reply_handler,
    create_seasonal_reply_handler,
    create_text_reply_handler,
    create_voice_reply_handler,
)
from app.ig_webhook import (
    IncomingMessageEvent,
    extract_message_events,
    extract_owner_commands,
    RedactWebhookQueryStringMiddleware,
    app as webhook_app,
    create_app,
)
from app.profiles import SenderProfileResolver
from app.reel_bursts import InMemoryReelBurstCounter, REEL_BURST_REPLIES
from app.seasonal_events import (
    SeasonalConfig,
    SeasonalGreetingGuard,
    load_seasonal_config,
    select_active_event,
)
from app.router import (
    ConversationMessage,
    EventRouter,
    HandlerReply,
    InMemoryConversationMemory,
    InMemoryMessageIdempotencyStore,
)
from starlette.types import Message, Receive, Scope, Send

APP_SECRET = "test-app-secret"


def seasonal_settings(
    tmp_path: Path,
    *,
    override: str = "auto",
    sightings: dict[str, str | None] | None = None,
) -> tuple[SeasonalConfig, str]:
    example_path = Path(__file__).parents[1] / "config" / "seasonal_events.example.json"
    settings = json.loads(example_path.read_text(encoding="utf-8"))
    if sightings is not None:
        settings["sightings"].update(sightings)
    config_path = tmp_path / "seasonal.json"
    config_path.write_text(json.dumps(settings), encoding="utf-8")
    return load_seasonal_config(
        {
            "BOT_SEASONAL_CONFIG": str(config_path),
            "BOT_TIMEZONE": "Asia/Karachi",
            "BOT_EVENT_OVERRIDE": override,
        }
    )


def seasonal_event(sender_id: str = "sender-1") -> IncomingMessageEvent:
    return IncomingMessageEvent(
        session_id=f"ig:{sender_id}",
        sender_id=sender_id,
        message_id=f"message-{sender_id}",
        kind="text",
        text="hello",
    )


def test_fastapi_cli_entrypoint_is_available() -> None:
    assert webhook_app.title == "FastAPI"


def signed_headers(body: bytes) -> dict[str, str]:
    signature = hmac.new(
        APP_SECRET.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    return {"X-Hub-Signature-256": f"sha256={signature}"}


def webhook_payload() -> dict[str, object]:
    return {
        "entry": [
            {
                "messaging": [
                    {
                        "sender": {"id": "sender-1"},
                        "message": {"mid": "text-1", "text": "hello"},
                    },
                    {
                        "sender": {"id": "sender-1"},
                        "message": {
                            "mid": "audio-1",
                            "attachments": [
                                {
                                    "type": "audio",
                                    "payload": {
                                        "url": "https://scontent.cdninstagram.com/audio"
                                    },
                                }
                            ],
                        },
                    },
                    {
                        "sender": {"id": "sender-1"},
                        "message": {
                            "mid": "unsupported-1",
                            "attachments": [{"type": "image"}],
                        },
                    },
                ]
            }
        ]
    }


def test_get_verification_and_post_signature_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IG_VERIFY_TOKEN", "verify-me")
    monkeypatch.setenv("IG_APP_SECRET", APP_SECRET)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            accepted = await client.get(
                "/webhook/instagram",
                params={
                    "hub.mode": "subscribe",
                    "hub.verify_token": "verify-me",
                    "hub.challenge": "challenge-value",
                },
            )
            rejected = await client.get(
                "/webhook/instagram",
                params={
                    "hub.mode": "subscribe",
                    "hub.verify_token": "wrong-token",
                    "hub.challenge": "challenge-value",
                },
            )
            body = json.dumps(webhook_payload()).encode("utf-8")
            bad_signature = await client.post(
                "/webhook/instagram",
                content=body,
                headers={"X-Hub-Signature-256": "sha256=invalid"},
            )

        assert accepted.status_code == 200
        assert accepted.text == "challenge-value"
        assert rejected.status_code == 403
        assert bad_signature.status_code == 401

    asyncio.run(scenario())


def test_signed_webhook_dispatches_all_kinds_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IG_APP_SECRET", APP_SECRET)
    received: list[str] = []

    async def text_handler(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        assert _event.kind == "text"
        assert _history == ()
        received.append("text")
        return "text reply"

    async def voice_handler(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        assert _event.kind == "audio"
        assert tuple(message.content for message in _history) == (
            "hello",
            "text reply",
        )
        received.append("audio")
        return "voice reply"

    router = EventRouter(text_handler=text_handler, voice_handler=voice_handler)
    app = create_app(router=router)
    body = json.dumps(webhook_payload(), separators=(",", ":")).encode("utf-8")
    headers = signed_headers(body)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            first = await client.post(
                "/webhook/instagram",
                content=body,
                headers=headers,
            )
            retry = await client.post(
                "/webhook/instagram",
                content=body,
                headers=headers,
            )

        assert first.status_code == 200
        assert first.json() == {
            "status": "ok",
            "received": 3,
            "results": {
                "processed": 2,
                "duplicate": 0,
                "unsupported": 1,
                "failed": 0,
            },
        }
        assert retry.status_code == 200
        assert retry.json()["results"] == {
            "processed": 0,
            "duplicate": 3,
            "unsupported": 0,
            "failed": 0,
        }
        assert received == ["text", "audio"]

    asyncio.run(scenario())


def test_webhook_acknowledges_event_failure_and_continues_batch(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("IG_APP_SECRET", APP_SECRET)
    handled_ids: list[str] = []
    long_message_id = f"m_{'a' * 80}"

    async def text_handler(
        event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        handled_ids.append(event.message_id)
        if event.message_id == long_message_id:
            request = httpx.Request(
                "POST",
                "https://api.example.test/send?access_token=hidden-query-token",
            )
            response = httpx.Response(
                502,
                text=long_message_id + ("x" * 700),
                request=request,
            )
            raise httpx.HTTPStatusError(
                "upstream unavailable",
                request=request,
                response=response,
            )
        return "reply"

    async def voice_handler(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        return "voice reply"

    app = create_app(
        router=EventRouter(
            text_handler=text_handler,
            voice_handler=voice_handler,
        )
    )
    payload = {
        "entry": [
            {
                "messaging": [
                    {
                        "sender": {"id": "sender-1"},
                        "message": {
                            "mid": long_message_id,
                            "text": "first",
                        },
                    },
                    {
                        "sender": {"id": "sender-2"},
                        "message": {"mid": "succeeds", "text": "second"},
                    },
                ]
            }
        ]
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    async def scenario() -> httpx.Response:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/webhook/instagram",
                content=body,
                headers=signed_headers(body),
            )

    response = asyncio.run(scenario())

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "received": 2,
        "results": {
            "processed": 1,
            "duplicate": 0,
            "unsupported": 0,
            "failed": 1,
        },
    }
    assert handled_ids == [long_message_id, "succeeds"]
    assert "message_id=[REDACTED] exception_type=HTTPStatusError" in caplog.text
    assert "status_code=502" in caplog.text
    assert (
        "request_url=https://api.example.test/send?"
        "access_token=%5BREDACTED%5D"
    ) in caplog.text
    assert f"response_body={'[REDACTED]' + ('x' * 487)}..." in caplog.text
    assert long_message_id not in caplog.text
    assert "hidden-query-token" not in caplog.text


def test_reel_burst_replies_once_rotates_and_obeys_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IG_APP_SECRET", APP_SECRET)
    memory = InMemoryConversationMemory()
    idempotency = InMemoryMessageIdempotencyStore()
    clock = [datetime(2026, 12, 31, tzinfo=UTC)]
    burst_counter = InMemoryReelBurstCounter(clock=lambda: clock[0])
    sent_replies: list[str] = []
    gemini_calls = 0

    async def completion(
        prompt: str,
        history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str:
        nonlocal gemini_calls
        assert prompt
        assert not history
        assert system_instruction
        gemini_calls += 1
        return "ordinary reply"

    async def send_burst_reply(sender_id: str, text: str) -> bool:
        assert sender_id == "123456789"
        sent_replies.append(text)
        return True

    text_handler = create_text_reply_handler(completion)

    async def voice_handler(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str:
        assert event.kind == "audio"
        assert not history
        return "voice reply"

    router = EventRouter(
        text_handler=text_handler,
        voice_handler=voice_handler,
        memory=memory,
        idempotency_store=idempotency,
        reel_burst_counter=burst_counter,
        burst_reply_sender=send_burst_reply,
    )
    app = create_app(
        router=router,
        profile_resolver=SenderProfileResolver({"123456789": "friend"}),
    )

    def burst_payload(prefix: str) -> bytes:
        messages = [
            {
                "sender": {"id": "123456789"},
                "message": {
                    "mid": f"{prefix}-{index}",
                    "attachments": [{"type": "video"}],
                },
            }
            for index in range(4)
        ]
        return json.dumps(
            {"entry": [{"messaging": messages}]},
            separators=(",", ":"),
        ).encode()

    async def post_payload(client: httpx.AsyncClient, body: bytes) -> dict[str, object]:
        response = await client.post(
            "/webhook/instagram",
            content=body,
            headers=signed_headers(body),
        )
        assert response.status_code == 200
        return response.json()

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            first_body = burst_payload("first")
            first = await post_payload(client, first_body)
            duplicate = await post_payload(client, first_body)

            clock[0] += timedelta(seconds=61)
            second = await post_payload(client, burst_payload("second"))

            clock[0] += timedelta(seconds=1)
            cooldown = await post_payload(client, burst_payload("cooldown"))

        assert first["results"] == {
            "processed": 1,
            "duplicate": 0,
            "unsupported": 3,
            "failed": 0,
        }
        assert duplicate["results"] == {
            "processed": 0,
            "duplicate": 4,
            "unsupported": 0,
            "failed": 0,
        }
        assert second["results"]["processed"] == 1
        assert cooldown["results"] == {
            "processed": 0,
            "duplicate": 0,
            "unsupported": 4,
            "failed": 0,
        }
        assert len(sent_replies) == 2
        assert sent_replies[0] == REEL_BURST_REPLIES["friend"][0]
        assert sent_replies[1] == REEL_BURST_REPLIES["friend"][1]
        assert gemini_calls == 0
        history = await memory.load_history("ig:123456789")
        assert len(history) == 4
        assert all(message.profile_role == "friend" for message in history)

    asyncio.run(scenario())


def test_failed_burst_send_releases_claim_and_restores_burst_decision() -> None:
    memory = InMemoryConversationMemory()
    idempotency = InMemoryMessageIdempotencyStore()
    burst_counter = InMemoryReelBurstCounter()
    send_attempts: list[str] = []
    should_fail = [True]

    async def unused_handler(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        assert _event.burst_candidate
        assert not _history
        raise AssertionError("Reel burst should bypass regular handlers")

    async def send_burst_reply(_sender_id: str, text: str) -> bool:
        assert _sender_id == "123456789"
        send_attempts.append(text)
        if should_fail[0]:
            raise RuntimeError("simulated outbound failure")
        return True

    router = EventRouter(
        text_handler=unused_handler,
        voice_handler=unused_handler,
        memory=memory,
        idempotency_store=idempotency,
        reel_burst_counter=burst_counter,
        burst_reply_sender=send_burst_reply,
    )

    async def scenario() -> None:
        burst_events = [
            IncomingMessageEvent(
                session_id="ig:123456789",
                sender_id="123456789",
                message_id=f"failure-{index}",
                kind="unsupported",
                profile_role="friend",
                burst_candidate=True,
            )
            for index in range(4)
        ]
        for event in burst_events[:3]:
            assert (await router.handle_event(event)).status == "unsupported"

        with pytest.raises(RuntimeError, match="simulated outbound failure"):
            await router.handle_event(burst_events[3])
        assert await memory.load_history("ig:123456789") == ()

        should_fail[0] = False
        retry = await router.handle_event(burst_events[3])
        assert retry.status == "processed"
        assert len(send_attempts) == 2
        assert send_attempts[0] == send_attempts[1]
        history = await memory.load_history("ig:123456789")
        assert len(history) == 2
        assert all(item.profile_role == "friend" for item in history)

    asyncio.run(scenario())


def test_handler_failure_releases_claim_without_saving_history() -> None:
    async def scenario() -> None:
        memory = InMemoryConversationMemory()
        idempotency = InMemoryMessageIdempotencyStore()
        attempts = 0

        async def handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            assert _event.kind == "text"
            assert _history == ()
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("completion failed")
            return "recovered"

        router = EventRouter(
            text_handler=handler,
            voice_handler=handler,
            memory=memory,
            idempotency_store=idempotency,
        )
        event = IncomingMessageEvent(
            session_id="ig:sender-1",
            sender_id="sender-1",
            message_id="retry-1",
            kind="text",
            text="hello",
        )

        with pytest.raises(RuntimeError, match="completion failed"):
            await router.handle_event(event)
        assert await memory.load_history("ig:sender-1") == ()

        retry = await router.handle_event(event)
        assert retry.status == "processed"
        assert await memory.load_history("ig:sender-1") == (
            ConversationMessage(role="user", content="hello"),
            ConversationMessage(role="assistant", content="recovered"),
        )

    asyncio.run(scenario())


def test_reply_handlers_provide_fallbacks_and_optional_tts() -> None:
    async def scenario() -> None:
        event = IncomingMessageEvent(
            session_id="ig:sender-1",
            sender_id="sender-1",
            message_id="voice-1",
            kind="audio",
        )
        history: tuple[ConversationMessage, ...] = ()

        async def failed_completion(
            _prompt: str,
            _messages: Sequence[ConversationMessage],
            *,
            system_instruction: str,
        ) -> str:
            assert _prompt == "hello"
            assert _messages == ()
            assert "Roman Urdu" in system_instruction
            raise RuntimeError("LLM unavailable")

        text_handler = create_text_reply_handler(failed_completion, fallback="fallback")
        assert await text_handler(
            IncomingMessageEvent(
                session_id="ig:sender-1",
                sender_id="sender-1",
                message_id="text-1",
                kind="text",
                text="hello",
            ),
            history,
        ) == "fallback"

        async def speech_to_text(_message: IncomingMessageEvent) -> str:
            assert _message.kind == "audio"
            return "transcribed question"

        async def completion(
            _prompt: str,
            _messages: Sequence[ConversationMessage],
            *,
            system_instruction: str,
        ) -> str:
            assert _prompt == "transcribed question"
            assert _messages == ()
            assert "Roman Urdu" in system_instruction
            return "voice answer"

        async def text_to_speech(_text: str) -> bytes:
            assert _text == "voice answer"
            return b"audio-content"

        voice_handler = create_voice_reply_handler(
            speech_to_text,
            completion,
            text_to_speech,
        )
        reply = await voice_handler(event, history)
        assert reply == HandlerReply(text="voice answer", audio=b"audio-content")

    asyncio.run(scenario())


def test_text_reply_failure_logs_redacted_exception_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    marker = "private-test-marker"

    async def failed_completion(
        _prompt: str,
        _history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str:
        del _prompt, _history, system_instruction
        raise RuntimeError(marker)

    handler = create_text_reply_handler(
        failed_completion,
        sensitive_values=(marker,),
    )
    event = IncomingMessageEvent(
        session_id="ig:sender-1",
        sender_id="sender-1",
        message_id="failure-1",
        kind="text",
        text="hello",
    )
    assert asyncio.run(handler(event, ())) == FALLBACK_REPLY
    assert "RuntimeError" in caplog.text
    assert "[REDACTED]" in caplog.text
    assert marker not in caplog.text


def test_gemini_http_failure_logs_status_and_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failed_completion(
        _prompt: str,
        _history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str:
        del _prompt, _history, system_instruction
        request = httpx.Request(
            "POST",
            "https://generativelanguage.googleapis.com/v1beta/"
            "models/gemini-test-model:generateContent",
        )
        response = httpx.Response(
            503,
            text="Gemini service unavailable " + ("x" * 700),
            request=request,
        )
        raise httpx.HTTPStatusError(
            "Gemini service unavailable",
            request=request,
            response=response,
        )

    handler = create_text_reply_handler(
        failed_completion,
        model="gemini-test-model",
    )
    event = IncomingMessageEvent(
        session_id="ig:sender-1",
        sender_id="sender-1",
        message_id="gemini-503",
        kind="text",
        text="hello",
    )

    assert asyncio.run(handler(event, ())) == FALLBACK_REPLY
    assert "exception_type=HTTPStatusError" in caplog.text
    assert "status_code=503" in caplog.text
    assert "model=gemini-test-model" in caplog.text
    assert (
        "request_url=https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-test-model:generateContent"
    ) in caplog.text
    assert (
        "response_body="
        + "Gemini service unavailable "
        + ("x" * 470)
        + "..."
    ) in caplog.text
    assert "x" * 700 not in caplog.text


def test_gemini_empty_candidates_log_response_status_and_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def transport_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
        )

    completion = GeminiCompletion(
        "test-key",
        transport=httpx.MockTransport(transport_handler),
    )
    handler = create_text_reply_handler(
        completion,
        model=DEFAULT_GEMINI_MODEL,
    )
    event = IncomingMessageEvent(
        session_id="ig:sender-1",
        sender_id="sender-1",
        message_id="gemini-empty",
        kind="text",
        text="hello",
    )

    assert asyncio.run(handler(event, ())) == FALLBACK_REPLY
    assert "exception_type=GeminiResponseError" in caplog.text
    assert "status_code=200" in caplog.text
    assert f"model={DEFAULT_GEMINI_MODEL}" in caplog.text
    assert "block_reason=SAFETY" in caplog.text


def test_live_gemini_configuration_uses_expected_key_name_and_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    secret_key = "private-test-gemini-key"
    create_live_handlers(
        {
            "GEMINI_API_KEY": secret_key,
            "GEMINI_MODEL": "",
            "BOT_EVENT_OVERRIDE": "none",
        }
    )

    assert (
        f"api_key_env=GEMINI_API_KEY set=True model={DEFAULT_GEMINI_MODEL}"
        in caplog.text
    )
    assert secret_key not in caplog.text


def test_duplicate_fallback_events_send_only_once() -> None:
    sent_replies: list[str] = []

    async def failed_completion(
        _prompt: str,
        _history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str:
        del _prompt, _history, system_instruction
        raise RuntimeError("completion unavailable")

    async def sender(_recipient_id: str, text: str) -> bool:
        sent_replies.append(text)
        return True

    handler = create_outbound_reply_handler(
        create_text_reply_handler(failed_completion),
        sender,
    )
    router = EventRouter(text_handler=handler, voice_handler=handler)
    event = IncomingMessageEvent(
        session_id="ig:sender-1",
        sender_id="sender-1",
        message_id="fallback-duplicate-1",
        kind="text",
        text="hello",
    )

    async def scenario() -> None:
        first = await router.handle_event(event)
        duplicate = await router.handle_event(event)

        assert first.status == "processed"
        assert first.reply == FALLBACK_REPLY
        assert duplicate.status == "duplicate"
        assert sent_replies == [FALLBACK_REPLY]

    asyncio.run(scenario())


def test_webhook_query_is_redacted_after_request() -> None:
    query = b"hub.mode=subscribe&hub.verify_token=test-only-marker&hub.challenge=123"
    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/webhook/instagram",
        "raw_path": b"/webhook/instagram",
        "query_string": query,
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    async def app(
        request_scope: Scope,
        _receive: Receive,
        _send: Send,
    ) -> None:
        del _receive, _send
        assert request_scope["query_string"] == query

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(_message: Message) -> None:
        del _message

    middleware = RedactWebhookQueryStringMiddleware(app)
    asyncio.run(middleware(scope, receive, send))
    assert scope["query_string"] == b""


def test_live_handlers_use_safe_fallbacks_when_keys_are_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        text_handler, voice_handler = create_live_handlers(
            {"BOT_EVENT_OVERRIDE": "none"}
        )
        text_event = IncomingMessageEvent(
            session_id="ig:sender-1",
            sender_id="sender-1",
            message_id="local-text",
            kind="text",
            text="hello",
        )
        audio_event = IncomingMessageEvent(
            session_id="ig:sender-1",
            sender_id="sender-1",
            message_id="local-audio",
            kind="audio",
        )
        assert await text_handler(text_event, ()) == DEFAULT_REPLY
        assert await voice_handler(audio_event, ()) == DEFAULT_REPLY
        assert await MetaGraphDMClient("").send_text("sender-1", "reply") is False

    asyncio.run(scenario())
    assert (
        "Gemini disabled: api_key_env=GEMINI_API_KEY set=False; "
        "fallback replies are active"
    ) in caplog.text


def test_new_year_greeting_is_jan1_only_and_preserves_normal_reply(
    tmp_path: Path,
) -> None:
    config, override = seasonal_settings(tmp_path)
    current = [datetime(2026, 12, 31, 12, tzinfo=ZoneInfo("Asia/Karachi"))]
    normal_replies: list[str] = []

    async def normal_reply(
        event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        normal_replies.append(event.sender_id)
        return "normal reply"

    handler = create_seasonal_reply_handler(
        normal_reply,
        config,
        override,
        clock=lambda: current[0],
    )

    async def scenario() -> tuple[str | HandlerReply, ...]:
        before = await handler(seasonal_event("sender-1"), ())
        current[0] = datetime(2027, 1, 1, 12, tzinfo=ZoneInfo("Asia/Karachi"))
        during = await handler(seasonal_event("sender-1"), ())
        repeat = await handler(seasonal_event("sender-1"), ())
        current[0] = datetime(2027, 1, 2, 12, tzinfo=ZoneInfo("Asia/Karachi"))
        after = await handler(seasonal_event("sender-1"), ())
        return before, during, repeat, after

    before, during, repeat, after = asyncio.run(scenario())
    assert before == "normal reply"
    assert isinstance(during, str) and during.endswith("\nnormal reply")
    assert during.startswith("Main Noman") and "Happy New Year!" in during
    assert repeat == "normal reply"
    assert after == "normal reply"
    assert normal_replies == ["sender-1"] * 4


def test_new_year_manual_override_cannot_greet_outside_jan1(
    tmp_path: Path,
) -> None:
    config, override = seasonal_settings(tmp_path, override="new_year")

    async def normal_reply(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        return "normal reply"

    handler = create_seasonal_reply_handler(
        normal_reply,
        config,
        override,
        clock=lambda: datetime(2026, 12, 31, 12, tzinfo=ZoneInfo("Asia/Karachi")),
    )

    assert asyncio.run(handler(seasonal_event(), ())) == "normal reply"


def test_missing_configured_seasonal_file_falls_back_to_example(
    tmp_path: Path,
) -> None:
    config, override = load_seasonal_config(
        {"BOT_SEASONAL_CONFIG": str(tmp_path / "seasonal_events.local.json")},
        default_path=Path(__file__).parents[1]
        / "config"
        / "seasonal_events.example.json",
    )

    assert "new_year" in config.events
    assert override == "auto"


def test_manual_ramadan_override_switches_event_without_sighting_date(
    tmp_path: Path,
) -> None:
    config, override = seasonal_settings(tmp_path, override="ramadan_mubarak")

    async def normal_reply(
        _event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        return "normal reply"

    handler = create_seasonal_reply_handler(
        normal_reply,
        config,
        override,
        clock=lambda: datetime(2026, 7, 1, tzinfo=ZoneInfo("Asia/Karachi")),
    )
    reply = asyncio.run(handler(seasonal_event(), ()))

    assert reply == (
        "Main Noman ka assistant hoon — Noman abhi busy hain, "
        "unki taraf se Ramadan Mubarak!\nnormal reply"
    )


def test_higher_priority_event_wins_overlapping_windows(tmp_path: Path) -> None:
    config, override = seasonal_settings(
        tmp_path,
        sightings={"ramadan_start_date": "2027-01-01"},
    )
    event = select_active_event(
        config,
        override=override,
        now=datetime(2027, 1, 1, tzinfo=ZoneInfo("Asia/Karachi")),
    )

    assert event is not None
    assert event.name == "ramadan_mubarak"


def test_seasonal_greeting_is_limited_per_sender_and_event(tmp_path: Path) -> None:
    config, override = seasonal_settings(tmp_path, override="new_year")
    guard = SeasonalGreetingGuard()
    normal_replies: list[str] = []

    async def normal_reply(
        event: IncomingMessageEvent,
        _history: Sequence[ConversationMessage],
    ) -> str:
        normal_replies.append(event.sender_id)
        return "normal reply"

    handler = create_seasonal_reply_handler(
        normal_reply,
        config,
        override,
        guard=guard,
        clock=lambda: datetime(2027, 1, 1, tzinfo=ZoneInfo("Asia/Karachi")),
    )

    async def scenario() -> tuple[str | HandlerReply, str | HandlerReply]:
        first = await handler(seasonal_event("sender-1"), ())
        repeat = await handler(seasonal_event("sender-1"), ())
        other_sender = await handler(seasonal_event("sender-2"), ())
        assert other_sender.startswith("Main Noman")
        assert "normal reply" in other_sender
        return first, repeat

    first, repeat = asyncio.run(scenario())

    assert (
        isinstance(first, str)
        and "Happy New Year!" in first
        and first.endswith("\nnormal reply")
    )
    assert repeat == "normal reply"
    assert normal_replies == ["sender-1", "sender-1", "sender-2"]


def test_gemini_and_meta_clients_use_expected_api_requests() -> None:
    async def scenario() -> None:
        calls: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.url.host == "generativelanguage.googleapis.com":
                assert request.headers["x-goog-api-key"] == "gemini-test"
                assert request.url.path.endswith(
                    f"/models/{DEFAULT_GEMINI_MODEL}:generateContent"
                )
                request_body = json.loads(request.content)
                system_instruction = request_body["systemInstruction"]["parts"][0][
                    "text"
                ]
                assert system_instruction == SYSTEM_PROMPT
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": "generated reply"}]}}
                        ]
                    },
                )
            assert request.url == (
                "https://graph.facebook.com/v22.0/123456789/messages"
            )
            assert request.headers["authorization"] == "Bearer ig-test"
            assert request.read() == (
                b'{"recipient":{"id":"recipient-1"},"message":{"text":"DM reply"}}'
            )
            return httpx.Response(200, json={"message_id": "outbound-1"})

        transport = httpx.MockTransport(handler)
        completion = GeminiCompletion("gemini-test", transport=transport)
        generated = await completion("question", ())
        dm_client = MetaGraphDMClient(
            "ig-test",
            ig_user_id="123456789",
            transport=transport,
        )
        sent = await dm_client.send_text("recipient-1", "DM reply")

        assert generated == "generated reply"
        assert sent is True
        assert len(calls) == 2

    asyncio.run(scenario())


def test_meta_client_logs_401_response_and_redacts_access_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    calls: list[str] = []

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            assert request.url == (
                "https://graph.facebook.com/v22.0/123456789/messages"
            )
            assert request.headers["authorization"] == "Bearer ig-test"
            assert json.loads(request.content) == {
                "recipient": {"id": "recipient-1"},
                "message": {"text": "DM reply"},
            }
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "Invalid token ig-test",
                        "code": 190,
                        "error_subcode": 123,
                    }
                },
            )

        client = MetaGraphDMClient(
            "ig-test",
            ig_user_id="123456789",
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(httpx.HTTPStatusError):
            await client.send_text("recipient-1", "DM reply")

    asyncio.run(scenario())

    assert "env_var=IG_ACCESS_TOKEN set=True length=7" in caplog.text
    assert "token=[REDACTED]" in caplog.text
    assert "status_code=401" in caplog.text
    assert (
        "request_url=https://graph.facebook.com/v22.0/123456789/messages"
        in caplog.text
    )
    assert (
        "endpoint=https://graph.facebook.com/v22.0/123456789/messages "
        "endpoint_id_env_var=IG_USER_ID access_token_env_var=IG_ACCESS_TOKEN "
        "recipient_id=recipient-1 "
        "token_type=IG token_prefix=non-EAA "
        "reply_length=8"
    ) in caplog.text
    assert "error.code=190" in caplog.text
    assert "error.subcode=123" in caplog.text
    assert (
        '{"error":{"message":"Invalid token [REDACTED]","code":190,"error_subcode":123}}'
        in caplog.text
    )
    assert "ig-test" not in caplog.text
    assert calls == ["https://graph.facebook.com/v22.0/123456789/messages"]


def test_meta_400_logs_error_code_subcode_message_and_full_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://graph.facebook.com/v22.0/123456789/messages"
        )
        assert request.headers["authorization"] == "Bearer EAA-test-token"
        assert json.loads(request.content) == {
            "recipient": {"id": "instagram-scoped-sender"},
            "message": {"text": "DM reply"},
        }
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid request",
                    "type": "OAuthException",
                    "code": 100,
                    "error_subcode": 33,
                }
            },
        )

    client = MetaGraphDMClient(
        "EAA-test-token",
        ig_user_id="123456789",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.send_text("instagram-scoped-sender", "DM reply"))

    assert "status_code=400" in caplog.text
    assert (
        "request_url=https://graph.facebook.com/v22.0/123456789/messages"
        in caplog.text
    )
    assert (
        "endpoint=https://graph.facebook.com/v22.0/123456789/messages "
        "endpoint_id_env_var=IG_USER_ID access_token_env_var=IG_ACCESS_TOKEN "
        "recipient_id=instagram-scoped-sender token_type=Page "
        "token_prefix=EAA reply_length=8"
    ) in caplog.text
    assert "error.code=100" in caplog.text
    assert "error.subcode=33" in caplog.text
    assert "error.message=Invalid request" in caplog.text
    assert (
        '{"error":{"message":"Invalid request","type":"OAuthException",'
        '"code":100,"error_subcode":33}}'
    ) in caplog.text
    assert "EAA-test-token" not in caplog.text


def test_meta_error_response_body_is_truncated_to_500_chars(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    body = '{"debug":"' + ("x" * 700) + '"}'

    async def handler(request: httpx.Request) -> httpx.Response:
        assert (
            request.url
            == "https://graph.facebook.com/v22.0/987654321/messages"
        )
        return httpx.Response(503, text=body)

    client = MetaGraphDMClient(
        "EAA-test-token",
        ig_user_id="987654321",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.send_text("recipient-1", "DM reply"))

    assert "status_code=503" in caplog.text
    assert (
        "request_url=https://graph.facebook.com/v22.0/987654321/messages"
        in caplog.text
    )
    assert f"response_body={body[:497]}..." in caplog.text
    assert body not in caplog.text


def test_ig_token_uses_facebook_graph_and_instagram_user_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.headers["authorization"] == "Bearer ig-test"
        assert json.loads(request.content) == {
            "recipient": {"id": "recipient-1"},
            "message": {"text": "DM reply"},
        }
        assert request.url == "https://graph.facebook.com/v22.0/987654321/messages"
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Invalid token ig-test",
                    "code": 190,
                    "error_subcode": 123,
                }
            },
        )

    client = MetaGraphDMClient(
        "ig-test",
        ig_user_id="987654321",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.send_text("recipient-1", "DM reply"))

    assert calls == ["https://graph.facebook.com/v22.0/987654321/messages"]
    assert (
        "endpoint=https://graph.facebook.com/v22.0/987654321/messages "
        "endpoint_id_env_var=IG_USER_ID access_token_env_var=IG_ACCESS_TOKEN "
        "recipient_id=recipient-1 "
        "token_type=IG token_prefix=non-EAA "
        "reply_length=8"
    ) in caplog.text


def test_meta_client_requires_ig_user_id_instead_of_using_me() -> None:
    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"message_id": "unexpected"})

    client = MetaGraphDMClient(
        "ig-test",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ValueError, match="IG_USER_ID is required"):
        asyncio.run(client.send_text("recipient-1", "DM reply"))

    assert calls == []


def test_eaa_token_uses_facebook_graph_with_same_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == (
            "https://graph.facebook.com/v22.0/123456789/messages"
        )
        assert request.headers["authorization"] == "Bearer EAA-test-token"
        assert json.loads(request.content) == {
            "recipient": {"id": "recipient-1"},
            "message": {"text": "DM reply"},
        }
        return httpx.Response(200, json={"message_id": "page-token-ok"})

    client = MetaGraphDMClient(
        "EAA-test-token",
        ig_user_id="123456789",
        transport=httpx.MockTransport(handler),
    )
    assert asyncio.run(client.send_text("recipient-1", "DM reply")) is True
    assert (
        "endpoint=https://graph.facebook.com/v22.0/123456789/messages "
        "endpoint_id_env_var=IG_USER_ID access_token_env_var=IG_ACCESS_TOKEN "
        "recipient_id=recipient-1 "
        "token_type=Page token_prefix=EAA "
        "reply_length=8"
    ) in caplog.text
    assert "https://graph.facebook.com/v22.0/me/messages" not in caplog.text


def test_live_senders_use_configured_graph_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_graph_ids: list[str] = []

    async def send_text(
        client: MetaGraphDMClient,
        _recipient_id: str,
        _text: str,
    ) -> bool:
        sent_graph_ids.append(client._ig_user_id)
        return True

    monkeypatch.setattr(MetaGraphDMClient, "send_text", send_text)
    event = IncomingMessageEvent(
        session_id="ig:123456789",
        sender_id="123456789",
        message_id="configured-ig-user-id",
        kind="text",
        text="hello",
    )

    async def scenario() -> None:
        environment = {
            "IG_ACCESS_TOKEN": "test-token",
            "IG_USER_ID": "987654321",
            "BOT_EVENT_OVERRIDE": "none",
        }
        text_handler, _ = create_live_handlers(environment)
        burst_sender = create_live_burst_sender(environment)
        assert burst_sender is not None
        await text_handler(event, ())
        await burst_sender("123456789", "burst reply")

    asyncio.run(scenario())

    assert sent_graph_ids == ["987654321", "987654321"]


def test_profiles_are_resolved_in_webhook_and_saved_to_conversation_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IG_APP_SECRET", APP_SECRET)
    memory = InMemoryConversationMemory()
    idempotency = InMemoryMessageIdempotencyStore()
    seen_roles: list[str] = []

    async def completion(
        prompt: str,
        history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str:
        assert history == ()
        assert "Roman Urdu" in system_instruction
        if "sweet" in system_instruction:
            seen_roles.append("gf")
        else:
            seen_roles.append("default")
        return f"reply to {prompt}"

    text_handler = create_text_reply_handler(completion)

    async def voice_handler(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str:
        assert event.profile_role == "default"
        assert history == ()
        return await text_handler(event, history)

    router = EventRouter(
        text_handler=text_handler,
        voice_handler=voice_handler,
        memory=memory,
        idempotency_store=idempotency,
    )
    profiles = SenderProfileResolver({"123456789": "gf"})
    app = create_app(router=router, profile_resolver=profiles)
    body = json.dumps(
        {
            "entry": [
                {
                    "messaging": [
                        {
                            "sender": {"id": "123456789"},
                            "message": {"mid": "mapped-1", "text": "Hi"},
                        },
                        {
                            "sender": {"id": "987654321"},
                            "message": {"mid": "unknown-1", "text": "Hello"},
                        },
                    ]
                }
            ]
        },
        separators=(",", ":"),
    ).encode()

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/webhook/instagram",
                content=body,
                headers=signed_headers(body),
            )
        assert response.status_code == 200
        assert response.json()["results"]["processed"] == 2
        assert seen_roles == ["gf", "default"]
        mapped = await memory.load_history("ig:123456789")
        unknown = await memory.load_history("ig:987654321")
        assert tuple(message.profile_role for message in mapped) == ("gf", "gf")
        assert tuple(message.profile_role for message in unknown) == (
            "default",
            "default",
        )

    asyncio.run(scenario())


def test_gemini_rate_limit_uses_fallback_reply() -> None:
    async def scenario() -> None:
        async def rate_limited(_request: httpx.Request) -> httpx.Response:
            assert _request.url.host == "generativelanguage.googleapis.com"
            assert _request.url.path.endswith(":generateContent")
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        completion = GeminiCompletion(
            "test-key",
            transport=httpx.MockTransport(rate_limited),
        )
        handler = create_text_reply_handler(completion)
        event = IncomingMessageEvent(
            session_id="ig:123456789",
            sender_id="123456789",
            message_id="rate-limited-1",
            kind="text",
            text="Can you help?",
        )
        assert await handler(event, ()) == FALLBACK_REPLY

    asyncio.run(scenario())


def test_gemini_timeout_uses_fallback_reply() -> None:
    async def scenario() -> None:
        async def timed_out(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Gemini request timed out", request=request)

        completion = GeminiCompletion(
            "test-key",
            transport=httpx.MockTransport(timed_out),
        )
        handler = create_text_reply_handler(completion)
        event = IncomingMessageEvent(
            session_id="ig:123456789",
            sender_id="123456789",
            message_id="timeout-1",
            kind="text",
            text="Can you help?",
        )
        assert await handler(event, ()) == FALLBACK_REPLY

    asyncio.run(scenario())


def test_profile_file_accepts_roles_and_rejects_non_numeric_senders(
    tmp_path: Path,
) -> None:
    profile_file = tmp_path / "dm_profiles.local.json"
    profile_file.write_text(
        '{"senders": {"123456789": "bestie"}}',
        encoding="utf-8",
    )
    resolver = SenderProfileResolver.from_file(profile_file)
    assert resolver.resolve("123456789").role == "bestie"
    assert resolver.resolve("999999999").role == "default"

    profile_file.write_text(
        '{"senders": {"not-an-id": "gf"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="digits only"):
        SenderProfileResolver.from_file(profile_file)


def test_elevenlabs_voice_transcribes_and_synthesizes_with_configured_key() -> None:
    async def scenario() -> None:
        calls: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.url.host == "scontent.cdninstagram.com":
                return httpx.Response(
                    200,
                    content=b"audio-data",
                    headers={"content-type": "audio/mp4"},
                )
            assert request.headers["xi-api-key"] == "eleven-test"
            if request.url.path == "/v1/speech-to-text":
                assert request.method == "POST"
                return httpx.Response(200, json={"text": "spoken question"})
            assert request.url.path == "/v1/text-to-speech/voice-test"
            return httpx.Response(200, content=b"spoken-reply-audio")

        voice = ElevenLabsVoice(
            "eleven-test",
            voice_id="voice-test",
            transport=httpx.MockTransport(handler),
        )
        event = IncomingMessageEvent(
            session_id="ig:sender-1",
            sender_id="sender-1",
            message_id="voice-in-1",
            kind="audio",
            audio_url="https://scontent.cdninstagram.com/message/audio",
        )

        assert await voice.transcribe(event) == "spoken question"
        assert await voice.synthesize("spoken reply") == b"spoken-reply-audio"
        assert len(calls) == 3

    asyncio.run(scenario())


def test_meta_error_logs_fbtrace_id_and_redacts_message_id(caplog) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://graph.facebook.com/v22.0/123/messages"
        return httpx.Response(
            403,
            json={
                "error": {"code": 100, "error_subcode": 33, "fbtrace_id": "trace-1"},
                "message_id": "very-long-private-id",
            },
        )

    client = MetaGraphDMClient(
        "EAAsecret", ig_user_id="123", transport=httpx.MockTransport(respond)
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.send_text("42", "private reply"))

    assert "fbtrace_id=trace-1" in caplog.text
    assert "very-long-private-id" not in caplog.text
    assert "private reply" not in caplog.text
    assert "EAAsecret" not in caplog.text


def test_instagram_login_token_uses_instagram_host() -> None:
    urls = []

    def respond(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json={})

    client = MetaGraphDMClient(
        "IGAAtest", ig_user_id="123", transport=httpx.MockTransport(respond)
    )
    asyncio.run(client.send_text("42", "hi"))

    assert urls == ["https://graph.instagram.com/v22.0/123/messages"]


def test_echo_messages_are_ignored() -> None:
    payload = {
        "entry": [
            {
                "messaging": [
                    {
                        "sender": {"id": "123"},
                        "message": {"mid": "m1", "text": "hi", "is_echo": True},
                    }
                ]
            }
        ]
    }

    assert extract_message_events(payload) == []


def test_owner_commands_come_only_from_echoes() -> None:
    def item(text: str, is_echo: bool) -> dict:
        return {
            "recipient": {"id": "42"},
            "message": {"mid": "m", "text": text, "is_echo": is_echo},
        }

    payload = {"entry": [{"messaging": [item("/stop", True), item("/stop", False)]}]}

    assert extract_owner_commands(payload) == [("/stop", "42")]
