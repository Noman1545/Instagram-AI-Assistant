import unittest
from collections.abc import Sequence

from app.ig_webhook import EventKind, IncomingMessageEvent, extract_message_events
from app.router import (
    ConversationMessage,
    EventRouter,
    InMemoryConversationMemory,
    InMemoryMessageIdempotencyStore,
)


def make_event(
    message_id: str = "mid.1",
    kind: EventKind = "text",
    text: str | None = "hello",
) -> IncomingMessageEvent:
    return IncomingMessageEvent(
        session_id="ig:sender-1",
        sender_id="sender-1",
        message_id=message_id,
        kind=kind,
        text=text,
    )


class EventRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_event_uses_voice_handler(self) -> None:
        event = extract_message_events(
            {
                "entry": [
                    {
                        "messaging": [
                            {
                                "sender": {"id": "sender-1"},
                                "message": {
                                    "mid": "audio.1",
                                    "attachments": [{"type": "audio"}],
                                },
                            }
                        ]
                    }
                ]
            }
        )[0]
        self.assertEqual(event.session_id, "ig:sender-1")
        self.assertEqual(event.kind, "audio")

        async def text_handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            self.assertEqual(_event.kind, "text")
            self.assertEqual(_history, ())
            self.fail("audio events must not call the text handler")

        async def voice_handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            self.assertEqual(_event.kind, "audio")
            self.assertEqual(_history, ())
            return "transcribed and answered"

        router = EventRouter(text_handler=text_handler, voice_handler=voice_handler)
        result = await router.handle(event)
        self.assertEqual(result.reply, "transcribed and answered")

    async def test_successful_turn_is_saved_and_duplicate_is_skipped(self) -> None:
        memory = InMemoryConversationMemory()
        calls = 0

        async def handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            nonlocal calls
            calls += 1
            self.assertEqual(_event.message_id, "mid.1")
            self.assertEqual(_history, ())
            return "hello back"

        router = EventRouter(
            text_handler=handler,
            voice_handler=handler,
            memory=memory,
            idempotency_store=InMemoryMessageIdempotencyStore(),
        )

        result = await router.handle(make_event())
        duplicate = await router.handle(make_event())

        self.assertEqual(result.status, "processed")
        self.assertEqual(result.reply, "hello back")
        self.assertEqual(duplicate.status, "duplicate")
        self.assertEqual(calls, 1)
        self.assertEqual(
            await memory.load_history("ig:sender-1"),
            (
                ConversationMessage(role="user", content="hello"),
                ConversationMessage(role="assistant", content="hello back"),
            ),
        )

    async def test_handler_failure_does_not_save_history_and_can_retry(self) -> None:
        memory = InMemoryConversationMemory()
        calls = 0

        async def handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            self.assertEqual(_event.kind, "text")
            self.assertEqual(_history, ())
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("handler unavailable")
            return "recovered"

        router = EventRouter(text_handler=handler, voice_handler=handler, memory=memory)

        with self.assertRaisesRegex(RuntimeError, "handler unavailable"):
            await router.handle(make_event())

        self.assertEqual(await memory.load_history("ig:sender-1"), ())
        retry = await router.handle(make_event())
        self.assertEqual(retry.status, "processed")

    async def test_unsupported_event_is_a_no_op(self) -> None:
        memory = InMemoryConversationMemory()

        async def handler(
            _event: IncomingMessageEvent,
            _history: Sequence[ConversationMessage],
        ) -> str:
            self.assertEqual(_event.kind, "unsupported")
            self.assertEqual(_history, ())
            self.fail("unsupported events must not call a reply handler")

        router = EventRouter(text_handler=handler, voice_handler=handler, memory=memory)

        result = await router.handle(make_event(kind="unsupported", text=None))

        self.assertEqual(result.status, "unsupported")
        self.assertIsNone(result.reply)
        self.assertEqual(await memory.load_history("ig:sender-1"), ())


if __name__ == "__main__":
    unittest.main()
