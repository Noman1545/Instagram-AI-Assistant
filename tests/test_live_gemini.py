import asyncio
import os

import pytest

from app.handlers import (
    DEFAULT_GEMINI_MODEL,
    FALLBACK_REPLY,
    MetaGraphDMClient,
    create_live_handlers,
)
from app.ig_webhook import IncomingMessageEvent


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TEST") != "1",
    reason="set RUN_LIVE_GEMINI_TEST=1 to call Gemini",
)
def test_live_gemini_reply_without_meta_outbound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY is not configured")

    async def fail_if_meta_send_is_called(
        *_args: object,
        **_kwargs: object,
    ) -> bool:
        del _args, _kwargs
        raise AssertionError("Meta outbound sending must stay disabled in this test")

    monkeypatch.setattr(MetaGraphDMClient, "send_text", fail_if_meta_send_is_called)
    text_handler, _ = create_live_handlers(
        {
            "GEMINI_API_KEY": api_key,
            "GEMINI_MODEL": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            "BOT_EVENT_OVERRIDE": "none",
        }
    )
    event = IncomingMessageEvent(
        session_id="ig:local-gemini-dry-run",
        sender_id="900000000000001",
        message_id="local-gemini-dry-run",
        kind="text",
        text="Reply with a short friendly greeting.",
    )

    reply = asyncio.run(text_handler(event, ()))

    assert reply.strip()
    assert reply != FALLBACK_REPLY
