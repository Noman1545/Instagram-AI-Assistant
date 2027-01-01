"""Default-safe Gemini, ElevenLabs, and Instagram Messaging integrations."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from traceback import format_exception
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

import httpx

from app.http_logging import (
    format_http_response,
    format_http_status_error,
    redact_sensitive_text,
    truncate_log_text,
)
from app.profiles import PROFILE_TONES
from app.router import ConversationMessage, HandlerReply, ReplyHandler
from app.seasonal_events import (
    Clock,
    SeasonalConfig,
    SeasonalGreetingGuard,
    load_seasonal_config,
    select_active_event,
)

if TYPE_CHECKING:
    from app.ig_webhook import IncomingMessageEvent

logger = logging.getLogger(__name__)

FALLBACK_REPLY = "I couldn't reply just now. Please try again in a little while."
DEFAULT_REPLY = FALLBACK_REPLY
DEFAULT_GRAPH_VERSION = "v22.0"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
IG_ACCESS_TOKEN_ENV_VAR = "IG_ACCESS_TOKEN"
GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"
SYSTEM_PROMPT = (
    "You are Noman's Instagram DM assistant: reply briefly in a witty, warm mix "
    "of Roman Urdu and English, always kind and never rude, toxic, or offensive.\n"
    "For serious, urgent, or unclear DMs, skip jokes and answer directly, "
    "helpfully, and calmly."
)
MAX_AUDIO_BYTES = 25 * 1024 * 1024
TRUSTED_AUDIO_HOSTS = ("cdninstagram.com", "fbcdn.net", "fbsbx.com")


class TextCompletion(Protocol):
    async def __call__(
        self,
        prompt: str,
        history: Sequence[ConversationMessage],
        *,
        system_instruction: str,
    ) -> str: ...


class GeminiResponseError(RuntimeError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class SpeechToText(Protocol):
    async def __call__(self, event: IncomingMessageEvent) -> str: ...


class TextToSpeech(Protocol):
    async def __call__(self, text: str) -> bytes: ...


class MessageSender(Protocol):
    async def __call__(self, recipient_id: str, text: str) -> bool: ...


class GeminiCompletion:
    """Generate a reply with the Gemini generateContent API."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self._api_key = api_key
        self._model = model
        self._transport = transport

    async def __call__(
        self,
        prompt: str,
        history: Sequence[ConversationMessage],
        *,
        system_instruction: str = SYSTEM_PROMPT,
    ) -> str:
        contents = [
            {
                "role": "model" if message.role == "assistant" else "user",
                "parts": [{"text": message.content}],
            }
            for message in history
        ]
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=30.0,
        ) as client:
            response = await client.post(
                "https://generativelanguage.googleapis.com/v1beta/"
                f"models/{self._model}:generateContent",
                headers={"x-goog-api-key": self._api_key},
                json={
                    "systemInstruction": {
                        "parts": [{"text": system_instruction}]
                    },
                    "contents": contents,
                },
            )
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError as error:
                raise GeminiResponseError(
                    "Gemini returned invalid JSON",
                    status_code=response.status_code,
                ) from error

        if not isinstance(payload, Mapping):
            raise GeminiResponseError(
                "Gemini returned a non-object response",
                status_code=response.status_code,
            )
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = payload.get("promptFeedback")
            block_reason = (
                feedback.get("blockReason")
                if isinstance(feedback, Mapping)
                else None
            )
            reason = (
                f" (block_reason={block_reason})"
                if isinstance(block_reason, str)
                else ""
            )
            raise GeminiResponseError(
                f"Gemini returned no candidates{reason}",
                status_code=response.status_code,
            )
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise GeminiResponseError(
                "Gemini returned a malformed candidate",
                status_code=response.status_code,
            )
        content = candidate.get("content")
        if not isinstance(content, Mapping):
            raise GeminiResponseError(
                "Gemini candidate did not contain content",
                status_code=response.status_code,
            )
        parts = content.get("parts")
        if not isinstance(parts, list):
            raise GeminiResponseError(
                "Gemini candidate did not contain text parts",
                status_code=response.status_code,
            )
        reply = "".join(
            part["text"]
            for part in parts
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        )
        if not reply.strip():
            raise GeminiResponseError(
                "Gemini returned empty text content",
                status_code=response.status_code,
            )
        return reply


class ElevenLabsVoice:
    """Transcribe Instagram audio and optionally synthesize spoken replies."""

    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self._api_key = api_key
        self._voice_id = voice_id
        self._transport = transport

    async def transcribe(self, event: IncomingMessageEvent) -> str:
        if event.audio_url is None or not _is_trusted_audio_url(event.audio_url):
            raise ValueError("Audio event has no trusted media URL")
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=30.0,
            follow_redirects=False,
        ) as client:
            audio = bytearray()
            async with client.stream("GET", event.audio_url) as download:
                download.raise_for_status()
                mime_type = download.headers.get(
                    "content-type",
                    "audio/mp4",
                ).split(";", maxsplit=1)[0]
                async for chunk in download.aiter_bytes():
                    if len(audio) + len(chunk) > MAX_AUDIO_BYTES:
                        raise ValueError("Audio attachment exceeds the supported size")
                    audio.extend(chunk)
            response = await client.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": self._api_key},
                data={"model_id": "scribe_v1"},
                files={"file": ("instagram-audio", bytes(audio), mime_type)},
            )
            response.raise_for_status()
            payload = response.json()
        transcript = payload.get("text")
        return transcript if isinstance(transcript, str) else ""

    async def synthesize(self, text: str) -> bytes:
        if self._voice_id is None:
            return b""
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=30.0,
        ) as client:
            response = await client.post(
                "https://api.elevenlabs.io/v1/text-to-speech/"
                f"{self._voice_id}",
                params={"output_format": "mp3_44100_128"},
                headers={"xi-api-key": self._api_key},
                json={
                    "text": text,
                    "model_id": "eleven_multilingual_v2",
                },
            )
            response.raise_for_status()
            return response.content


class MetaGraphDMClient:
    """Send text DMs through the Meta Messenger Platform Instagram endpoint."""

    def __init__(
        self,
        access_token: str | None,
        *,
        graph_version: str = DEFAULT_GRAPH_VERSION,
        page_id: str | None = None,
        ig_user_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not re.fullmatch(r"v\d+\.\d+", graph_version):
            raise ValueError("graph_version must look like v22.0")
        self._access_token = access_token.strip() if access_token else ""
        self._graph_version = graph_version
        self._page_id = page_id.strip() if page_id else ""
        self._ig_user_id = ig_user_id.strip() if ig_user_id else ""
        self._transport = transport

    @property
    def enabled(self) -> bool:
        return bool(self._access_token)

    async def send_text(self, recipient_id: str, text: str) -> bool:
        """Send a DM when configured; return false in local dry-run mode."""
        logger.info(
            "Instagram sender credential: env_var=%s set=%s length=%d token=[REDACTED]",
            IG_ACCESS_TOKEN_ENV_VAR,
            bool(self._access_token),
            len(self._access_token),
        )
        if not self.enabled:
            logger.info("Instagram DM dry-run: outbound access token is not configured")
            return False
        if not recipient_id or not text.strip():
            raise ValueError("recipient_id and text must not be empty")
        if len(text.encode("utf-8")) > 1000:
            raise ValueError("Instagram text messages must be at most 1000 bytes")

        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=20.0,
        ) as client:
            headers = {"Authorization": f"Bearer {self._access_token}"}
            payload = {
                "recipient": {"id": recipient_id},
                "message": {"text": text},
            }
            page_token = self._access_token.startswith("EAA")
            token_type = "Page" if page_token else "IG"
            token_prefix = "EAA" if page_token else "non-EAA"
            graph_host = (
                "https://graph.facebook.com"
                if page_token
                else "https://graph.instagram.com"
            )
            if page_token:
                if self._ig_user_id:
                    endpoint_id = self._ig_user_id
                    endpoint_id_source = "IG_USER_ID"
                elif self._page_id:
                    endpoint_id = self._page_id
                    endpoint_id_source = "FACEBOOK_PAGE_ID"
                else:
                    endpoint_id = ""
                    endpoint_id_source = "me"
            else:
                endpoint_id = self._ig_user_id
                endpoint_id_source = "IG_USER_ID" if endpoint_id else "me"
            endpoint = (
                f"{graph_host}/{self._graph_version}/"
                f"{endpoint_id or 'me'}/messages"
            )

            async def post(url: str) -> httpx.Response:
                logger.info(
                    "Instagram DM send: endpoint=%s endpoint_id_source=%s "
                    "recipient_id=%s token_type=%s token_prefix=%s reply_text=%s",
                    url,
                    endpoint_id_source,
                    recipient_id,
                    token_type,
                    token_prefix,
                    redact_sensitive_text(text, (self._access_token,)),
                )
                return await client.post(url, headers=headers, json=payload)

            response = await post(endpoint)
            _log_meta_response(response, self._access_token)
            response.raise_for_status()
        return True


def _log_meta_response(response: httpx.Response, access_token: str) -> None:
    request_url, response_body = format_http_response(response, (access_token,))
    if response.status_code in {400, 401}:
        try:
            response_json = response.json()
        except ValueError:
            response_json = None
        error = response_json.get("error") if isinstance(response_json, Mapping) else None
        error_code = error.get("code") if isinstance(error, Mapping) else None
        error_subcode = (
            error.get("error_subcode", error.get("subcode"))
            if isinstance(error, Mapping)
            else None
        )
        error_message = error.get("message") if isinstance(error, Mapping) else None
        logger.error(
            "Instagram API error: status_code=%s request_url=%s "
            "error.code=%s error.subcode=%s error.message=%s response_body=%s",
            response.status_code,
            request_url,
            error_code if error_code is not None else "unavailable",
            error_subcode if error_subcode is not None else "unavailable",
            truncate_log_text(
                redact_sensitive_text(
                    error_message
                    if isinstance(error_message, str)
                    else "unavailable",
                    (access_token,),
                )
            ),
            response_body,
        )
        return

    log_response = logger.error if response.is_error else logger.info
    log_response(
        "Instagram API response: status_code=%s request_url=%s response_body=%s",
        response.status_code,
        request_url,
        response_body,
    )


def _format_redacted_exception(
    error: Exception,
    sensitive_values: Sequence[str],
) -> str:
    details = "".join(format_exception(error))
    return redact_sensitive_text(details, sensitive_values)


def _log_reply_failure(
    context: str,
    error: Exception,
    model: str | None,
    sensitive_values: Sequence[str],
) -> None:
    if isinstance(error, httpx.HTTPStatusError):
        status_code, request_url, response_body = format_http_status_error(
            error,
            sensitive_values,
        )
        logger.error(
            "%s failed: exception_type=%s status_code=%s model=%s "
            "request_url=%s response_body=%s",
            context,
            type(error).__name__,
            status_code,
            model or "unavailable",
            request_url,
            response_body,
        )
        return

    status_code = (
        error.status_code
        if isinstance(error, GeminiResponseError)
        else "unavailable"
    )
    logger.error(
        "%s failed: exception_type=%s status_code=%s model=%s\n%s",
        context,
        type(error).__name__,
        status_code,
        model or "unavailable",
        _format_redacted_exception(error, sensitive_values),
    )


def create_text_reply_handler(
    completion: TextCompletion | None = None,
    *,
    fallback: str = DEFAULT_REPLY,
    sensitive_values: Sequence[str] = (),
    model: str | None = None,
) -> ReplyHandler:
    """Create a text handler with an explicit fallback for empty or failed replies."""

    async def handle(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str:
        if completion is None or event.text is None or not event.text.strip():
            return fallback
        try:
            reply = await completion(
                event.text,
                history,
                system_instruction=_system_instruction(event),
            )
        except Exception as error:
            _log_reply_failure(
                "Text reply generation",
                error,
                model,
                sensitive_values,
            )
            return fallback
        return reply if reply and reply.strip() else fallback

    return handle


def create_voice_reply_handler(
    speech_to_text: SpeechToText | None = None,
    completion: TextCompletion | None = None,
    text_to_speech: TextToSpeech | None = None,
    *,
    fallback: str = DEFAULT_REPLY,
    sensitive_values: Sequence[str] = (),
    model: str | None = None,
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
            reply = await completion(
                transcript,
                history,
                system_instruction=_system_instruction(event),
            )
            if not reply or not reply.strip():
                return fallback
            if text_to_speech is None:
                return reply
            audio = await text_to_speech(reply)
        except Exception as error:
            _log_reply_failure(
                "Voice reply generation",
                error,
                model,
                sensitive_values,
            )
            return fallback
        return HandlerReply(text=reply, audio=audio) if audio else reply

    return handle


def create_outbound_reply_handler(
    handler: ReplyHandler,
    sender: MessageSender | None,
) -> ReplyHandler:
    """Send generated text as a DM when configured, otherwise stay in dry-run."""

    async def handle(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str | HandlerReply:
        reply = await handler(event, history)
        if sender is not None:
            text = reply.text if isinstance(reply, HandlerReply) else reply
            await sender(event.sender_id, text)
        return reply

    return handle


def create_seasonal_reply_handler(
    handler: ReplyHandler,
    config: SeasonalConfig,
    override: str,
    *,
    guard: SeasonalGreetingGuard | None = None,
    clock: Clock | None = None,
) -> ReplyHandler:
    """Add an eligible one-time seasonal greeting to the normal reply."""
    greeting_guard = guard if guard is not None else SeasonalGreetingGuard()

    async def handle(
        event: IncomingMessageEvent,
        history: Sequence[ConversationMessage],
    ) -> str | HandlerReply:
        current = clock() if clock is not None else datetime.now(config.timezone)
        local_now = current.astimezone(config.timezone)
        seasonal_event = select_active_event(
            config,
            override=override,
            now=current,
        )
        if (
            seasonal_event is not None
            and seasonal_event.name == "new_year"
            and (local_now.month, local_now.day) != (1, 1)
        ):
            seasonal_event = None
        if seasonal_event is not None:
            if (
                not seasonal_event.once_per_sender_per_event
                or await greeting_guard.claim(
                    event.sender_id,
                    f"{seasonal_event.name}:"
                    f"{seasonal_event.instance_key(config, current, override)}",
                )
            ):
                reply = await handler(event, history)
                greeting = seasonal_event.message_for(event.profile_role)
                if isinstance(reply, HandlerReply):
                    return HandlerReply(
                        text=f"{greeting}\n{reply.text}",
                        audio=reply.audio,
                    )
                return f"{greeting}\n{reply}"
        return await handler(event, history)

    return handle


def create_live_handlers(
    environment: Mapping[str, str] | None = None,
) -> tuple[ReplyHandler, ReplyHandler]:
    """Build environment-configured handlers with no-network defaults."""
    env = os.environ if environment is None else environment
    gemini_key = env.get(GEMINI_API_KEY_ENV_VAR, "").strip()
    gemini_model = (
        env.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL
    )
    if gemini_key:
        logger.info(
            "Gemini configured: api_key_env=%s set=True model=%s",
            GEMINI_API_KEY_ENV_VAR,
            gemini_model,
        )
    else:
        logger.warning(
            "Gemini disabled: api_key_env=%s set=False; fallback replies are active",
            GEMINI_API_KEY_ENV_VAR,
        )
    elevenlabs_key = env.get("ELEVENLABS_API_KEY", "").strip()
    access_token = env.get(IG_ACCESS_TOKEN_ENV_VAR, "").strip()
    page_id = env.get("FACEBOOK_PAGE_ID", "").strip()
    graph_version = env.get("IG_GRAPH_VERSION", DEFAULT_GRAPH_VERSION).strip()
    voice_id = env.get("ELEVENLABS_VOICE_ID", "").strip()
    ig_user_id = (
        env.get("IG_USER_ID", "").strip()
        or env.get("INSTAGRAM_USER_ID", "").strip()
    )
    seasonal_config, event_override = load_seasonal_config(env)
    seasonal_guard = SeasonalGreetingGuard()

    completion = (
        GeminiCompletion(gemini_key, model=gemini_model)
        if gemini_key
        else None
    )
    voice = ElevenLabsVoice(
        elevenlabs_key,
        voice_id=voice_id or None,
    ) if elevenlabs_key else None
    dm_client = MetaGraphDMClient(
        access_token,
        graph_version=graph_version or DEFAULT_GRAPH_VERSION,
        page_id=page_id,
        ig_user_id=ig_user_id,
    )
    sender = dm_client.send_text if dm_client.enabled else None

    text_handler = create_outbound_reply_handler(
        create_seasonal_reply_handler(
            create_text_reply_handler(
                completion,
                sensitive_values=(gemini_key,),
                model=gemini_model,
            ),
            seasonal_config,
            event_override,
            guard=seasonal_guard,
        ),
        sender,
    )
    voice_handler = create_outbound_reply_handler(
        create_seasonal_reply_handler(
            create_voice_reply_handler(
                voice.transcribe if voice is not None else None,
                completion,
                voice.synthesize if voice is not None and voice_id else None,
                sensitive_values=(gemini_key, elevenlabs_key),
                model=gemini_model,
            ),
            seasonal_config,
            event_override,
            guard=seasonal_guard,
        ),
        sender,
    )
    return text_handler, voice_handler


def create_live_burst_sender(
    environment: Mapping[str, str] | None = None,
) -> MessageSender | None:
    """Create an optional Meta sender for rotating burst replies."""
    env = os.environ if environment is None else environment
    access_token = env.get(IG_ACCESS_TOKEN_ENV_VAR, "").strip()
    page_id = env.get("FACEBOOK_PAGE_ID", "").strip()
    ig_user_id = (
        env.get("IG_USER_ID", "").strip()
        or env.get("INSTAGRAM_USER_ID", "").strip()
    )
    graph_version = env.get("IG_GRAPH_VERSION", DEFAULT_GRAPH_VERSION).strip()
    if not access_token:
        return None
    return MetaGraphDMClient(
        access_token,
        graph_version=graph_version or DEFAULT_GRAPH_VERSION,
        page_id=page_id,
        ig_user_id=ig_user_id,
    ).send_text


def _is_trusted_audio_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname is None:
        return False
    hostname = parsed.hostname.lower()
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in TRUSTED_AUDIO_HOSTS
    )


def _system_instruction(event: IncomingMessageEvent) -> str:
    tone = event.tone_instruction or PROFILE_TONES[event.profile_role]
    return f"{SYSTEM_PROMPT}\n{tone}"
