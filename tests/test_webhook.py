import asyncio
import hashlib
import hmac
import json
from collections.abc import Sequence

import httpx
import pytest

from app.handlers import (
    DEFAULT_REPLY,
    ElevenLabsVoice,
    GeminiCompletion,
    MetaGraphDMClient,
    create_live_handlers,
    create_text_reply_handler,
    create_voice_reply_handler,
)
from app.ig_webhook import IncomingMessageEvent, create_app
from app.router import (
    ConversationMessage,
    EventRouter,
    HandlerReply,
    InMemoryConversationMemory,
    InMemoryMessageIdempotencyStore,
)

APP_SECRET = "test-app-secret"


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
            "results": {"processed": 2, "duplicate": 0, "unsupported": 1},
        }
        assert retry.status_code == 200
        assert retry.json()["results"] == {
            "processed": 0,
            "duplicate": 3,
            "unsupported": 0,
        }
        assert received == ["text", "audio"]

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
        ) -> str:
            assert _prompt == "hello"
            assert _messages == ()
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
        ) -> str:
            assert _prompt == "transcribed question"
            assert _messages == ()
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


def test_live_handlers_use_safe_fallbacks_when_keys_are_missing() -> None:
    async def scenario() -> None:
        text_handler, voice_handler = create_live_handlers({})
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


def test_gemini_and_meta_clients_use_expected_api_requests() -> None:
    async def scenario() -> None:
        calls: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if request.url.host == "generativelanguage.googleapis.com":
                assert request.headers["x-goog-api-key"] == "gemini-test"
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": "generated reply"}]}}
                        ]
                    },
                )
            assert request.url == (
                "https://graph.facebook.com/v22.0/me/messages"
            )
            assert request.headers["authorization"] == "Bearer ig-test"
            assert request.read() == (
                b'{"recipient":{"id":"recipient-1"},"message":{"text":"DM reply"}}'
            )
            return httpx.Response(200, json={"message_id": "outbound-1"})

        transport = httpx.MockTransport(handler)
        completion = GeminiCompletion("gemini-test", transport=transport)
        generated = await completion("question", ())
        dm_client = MetaGraphDMClient("ig-test", transport=transport)
        sent = await dm_client.send_text("recipient-1", "DM reply")

        assert generated == "generated reply"
        assert sent is True
        assert len(calls) == 2

    asyncio.run(scenario())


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
