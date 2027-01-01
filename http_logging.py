from __future__ import annotations

import os
import re
from collections.abc import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

_SECRET_ENV_VARS = (
    "GEMINI_API_KEY",
    "IG_ACCESS_TOKEN",
    "IG_APP_SECRET",
    "IG_VERIFY_TOKEN",
    "ELEVENLABS_API_KEY",
    "DATABASE_URL",
    "CONTROL_PASSWORD",
)
_MAX_RESPONSE_LOG_LENGTH = 500


def redact_sensitive_text(
    text: str,
    extra_secrets: Sequence[str] = (),
) -> str:
    secrets = {
        os.getenv(name, "")
        for name in _SECRET_ENV_VARS
    }
    secrets.update(extra_secrets)
    for secret in sorted(
        (value for value in secrets if value),
        key=len,
        reverse=True,
    ):
        text = text.replace(secret, "[REDACTED]")
    return text


def format_http_status_error(
    error: httpx.HTTPStatusError,
    extra_secrets: Sequence[str] = (),
) -> tuple[int, str, str]:
    request_url, response_body = format_http_response(
        error.response,
        extra_secrets,
    )
    return error.response.status_code, request_url, response_body


def format_http_response(
    response: httpx.Response,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, str]:
    parts = urlsplit(str(response.request.url))
    redacted_query = urlencode(
        [
            (key, "[REDACTED]")
            for key, _ in parse_qsl(parts.query, keep_blank_values=True)
        ]
    )
    request_url = redact_sensitive_text(
        urlunsplit((parts.scheme, parts.netloc, parts.path, redacted_query, "")),
        extra_secrets,
    )
    response_body = redact_sensitive_text(response.text, extra_secrets)
    response_body = re.sub(
        r'("(?:message_id|mid)"\s*:\s*")[^"]*(")',
        r"\1[REDACTED]\2",
        response_body,
    )
    response_body = truncate_log_text(response_body)
    return request_url, response_body


def truncate_log_text(text: str) -> str:
    if len(text) > _MAX_RESPONSE_LOG_LENGTH:
        return text[: _MAX_RESPONSE_LOG_LENGTH - 3] + "..."
    return text
