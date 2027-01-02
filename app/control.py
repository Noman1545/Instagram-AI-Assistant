"""Private phone-friendly control panel: pause, roles, status and on/off."""

from __future__ import annotations

import asyncio
import html
import secrets
from dataclasses import dataclass
from urllib.parse import parse_qs

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

MIN_PASSWORD_LENGTH = 12
MAX_STATUS_LENGTH = 200
MAX_NOTES_LENGTH = 500
ROLES = ("default", "friend", "bestie", "gf")


@dataclass
class Chat:
    sender_id: str
    paused: bool = False
    last_text: str = ""
    role: str = ""
    notes: str = ""


class ChatControl:
    """Bot settings, kept in PostgreSQL when a database URL is given."""

    def __init__(self, database_url: str = "") -> None:
        self._database_url = database_url
        self._chats: dict[str, Chat] = {}
        self._settings: dict[str, str] = {}

    async def _run(self, query: str, params: tuple = ()) -> list[tuple]:
        async with await psycopg.AsyncConnection.connect(
            self._database_url
        ) as connection:
            cursor = await connection.execute(query, params)
            return await cursor.fetchall() if cursor.description else []

    async def initialize(self) -> None:
        if not self._database_url:
            return
        await self._run(
            "CREATE TABLE IF NOT EXISTS dm_chat_control ("
            "sender_id TEXT PRIMARY KEY, paused BOOLEAN NOT NULL DEFAULT FALSE, "
            "last_text TEXT NOT NULL DEFAULT '', "
            "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        await self._run(
            "ALTER TABLE dm_chat_control "
            "ADD COLUMN IF NOT EXISTS role TEXT NOT NULL DEFAULT ''"
        )
        await self._run(
            "ALTER TABLE dm_chat_control "
            "ADD COLUMN IF NOT EXISTS notes TEXT NOT NULL DEFAULT ''"
        )
        await self._run(
            "CREATE TABLE IF NOT EXISTS dm_bot_settings ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )

    async def record(self, sender_id: str, text: str | None) -> None:
        preview = (text or "[media]")[:60]
        if not self._database_url:
            self._chats.setdefault(sender_id, Chat(sender_id)).last_text = preview
            return
        await self._run(
            "INSERT INTO dm_chat_control (sender_id, last_text) VALUES (%s, %s) "
            "ON CONFLICT (sender_id) DO UPDATE "
            "SET last_text = EXCLUDED.last_text, updated_at = now()",
            (sender_id, preview),
        )

    async def set_paused(self, sender_id: str, paused: bool) -> None:
        if not self._database_url:
            self._chats.setdefault(sender_id, Chat(sender_id)).paused = paused
            return
        await self._run(
            "INSERT INTO dm_chat_control (sender_id, paused) VALUES (%s, %s) "
            "ON CONFLICT (sender_id) DO UPDATE SET paused = EXCLUDED.paused",
            (sender_id, paused),
        )

    async def set_role(self, sender_id: str, role: str) -> None:
        if not self._database_url:
            self._chats.setdefault(sender_id, Chat(sender_id)).role = role
            return
        await self._run(
            "INSERT INTO dm_chat_control (sender_id, role) VALUES (%s, %s) "
            "ON CONFLICT (sender_id) DO UPDATE SET role = EXCLUDED.role",
            (sender_id, role),
        )

    async def set_notes(self, sender_id: str, notes: str) -> None:
        if not self._database_url:
            self._chats.setdefault(sender_id, Chat(sender_id)).notes = notes
            return
        await self._run(
            "INSERT INTO dm_chat_control (sender_id, notes) VALUES (%s, %s) "
            "ON CONFLICT (sender_id) DO UPDATE SET notes = EXCLUDED.notes",
            (sender_id, notes),
        )

    async def chat(self, sender_id: str) -> Chat:
        if not self._database_url:
            return self._chats.get(sender_id) or Chat(sender_id)
        rows = await self._run(
            "SELECT sender_id, paused, last_text, role, notes FROM dm_chat_control "
            "WHERE sender_id = %s",
            (sender_id,),
        )
        return Chat(*rows[0]) if rows else Chat(sender_id)

    async def is_paused(self, sender_id: str) -> bool:
        return (await self.chat(sender_id)).paused

    async def chats(self) -> list[Chat]:
        if not self._database_url:
            return list(self._chats.values())
        rows = await self._run(
            "SELECT sender_id, paused, last_text, role, notes FROM dm_chat_control "
            "ORDER BY updated_at DESC LIMIT 100"
        )
        return [Chat(*row) for row in rows]

    async def settings(self) -> dict[str, str]:
        if not self._database_url:
            return dict(self._settings)
        rows = await self._run("SELECT key, value FROM dm_bot_settings")
        return dict(rows)

    async def set_setting(self, key: str, value: str) -> None:
        if not self._database_url:
            self._settings[key] = value
            return
        await self._run(
            "INSERT INTO dm_bot_settings (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (key, value),
        )


PRIVACY_PAGE = """<!doctype html><meta charset=utf-8>
<meta name=viewport content='width=device-width'>
<title>Privacy Policy</title>
<body style='font:17px sans-serif;max-width:640px;margin:auto;padding:16px'>
<h2>Privacy Policy</h2>
<p>This is an automated assistant that replies to Instagram direct messages sent
to this account.</p>
<p><b>What is processed:</b> your Instagram-scoped ID, the messages you send and
the replies you receive, plus any short notes the owner keeps about how to talk
with you.</p>
<p><b>Why:</b> to answer you and keep the context of the conversation.</p>
<p><b>Who processes it:</b> the account owner, Meta (Instagram), the hosting
provider, and Google (Gemini API), which generates the replies. On Google's free
tier, content may be used to improve Google's products. Do not send sensitive
information.</p>
<p><b>Storage and deletion:</b> conversations are stored until deleted. To have
yours deleted or to stop automated replies, send a direct message to this
account asking for it.</p>
"""


def create_control_router(control: ChatControl, password: str) -> APIRouter:
    router = APIRouter()
    basic = HTTPBasic()

    async def authorize(
        request: Request, credentials: HTTPBasicCredentials = Depends(basic)
    ) -> None:
        if len(password) < MIN_PASSWORD_LENGTH:
            raise HTTPException(503, "Set CONTROL_PASSWORD (12+ characters)")
        if not secrets.compare_digest(
            credentials.password.encode(), password.encode()
        ):
            await asyncio.sleep(1)
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})
        # Browsers label cross-site form posts; refuse them.
        if (
            request.method == "POST"
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            raise HTTPException(403)

    def back() -> RedirectResponse:
        return RedirectResponse("/control", status_code=303)

    async def form_value(request: Request, name: str) -> str:
        fields = parse_qs((await request.body()).decode("utf-8", "replace"))
        return fields.get(name, [""])[0].strip()

    @router.get("/privacy")
    async def privacy() -> HTMLResponse:
        return HTMLResponse(PRIVACY_PAGE)

    @router.get("/control", dependencies=[Depends(authorize)])
    async def page() -> HTMLResponse:
        settings = await control.settings()
        enabled = settings.get("enabled", "1") == "1"
        status = html.escape(settings.get("status", ""))
        rows = ""
        for chat in await control.chats():
            sender = html.escape(chat.sender_id)
            options = "".join(
                f"<option{' selected' if role == (chat.role or 'default') else ''}>"
                f"{role}</option>"
                for role in ROLES
            )
            rows += (
                f"<div class=card><b>{html.escape(chat.last_text)}</b><br>"
                f"<small>ID {sender}</small>"
                f"<form method=post action='/control/{sender}/"
                f"{'active' if chat.paused else 'pause'}'>"
                f"{'⏸ Paused' if chat.paused else '✅ Active'} "
                f"<button>{'Active karo' if chat.paused else 'Pause karo'}</button>"
                f"</form><form method=post action='/control/{sender}/role'>"
                f"<select name=role>{options}</select> "
                "<button>Mode save</button></form>"
                f"<form method=post action='/control/{sender}/notes'>"
                f"<textarea name=notes rows=3 maxlength={MAX_NOTES_LENGTH} "
                "placeholder='Naam Ali, cricket pasand hai'>"
                f"{html.escape(chat.notes)}</textarea><br>"
                "<button>Info save</button></form></div>"
            )
        return HTMLResponse(
            "<!doctype html><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width'>"
            "<style>body{font:17px sans-serif;max-width:640px;margin:auto;"
            "padding:12px}button,select,input{font-size:17px;padding:8px}"
            "input,textarea{width:95%;font-size:17px}.card{border:1px solid #ccc;border-radius:10px;"
            "padding:10px;margin:10px 0}form{margin:8px 0}</style>"
            "<h2>Bot control</h2><div class=card>"
            f"<form method=post action='/control/power'>Bot: "
            f"<b>{'🟢 ON' if enabled else '🔴 OFF'}</b> "
            f"<input type=hidden name=enabled value={'0' if enabled else '1'}>"
            f"<button>{'Sab band karo' if enabled else 'Bot chalu karo'}</button>"
            "</form><form method=post action='/control/status'>"
            "Mera status (khali chhorein to koi status nahi)<br>"
            f"<input name=status maxlength={MAX_STATUS_LENGTH} value=\"{status}\" "
            "placeholder='Gym mein hoon'><br><button>Status save</button>"
            "</form></div><h3>Chats</h3>" + (rows or "Abhi koi chat nahi."),
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/control/power", dependencies=[Depends(authorize)])
    async def power(request: Request):
        value = "1" if await form_value(request, "enabled") == "1" else "0"
        await control.set_setting("enabled", value)
        return back()

    @router.post("/control/status", dependencies=[Depends(authorize)])
    async def status(request: Request):
        value = await form_value(request, "status")
        await control.set_setting("status", value[:MAX_STATUS_LENGTH])
        return back()

    @router.post("/control/{sender_id}/{action}", dependencies=[Depends(authorize)])
    async def change(sender_id: str, action: str, request: Request):
        if action not in {"pause", "active", "role", "notes"} or not sender_id.isdecimal():
            raise HTTPException(404)
        if action == "role":
            role = await form_value(request, "role")
            if role not in ROLES:
                raise HTTPException(400)
            await control.set_role(sender_id, role)
        elif action == "notes":
            notes = await form_value(request, "notes")
            await control.set_notes(sender_id, notes[:MAX_NOTES_LENGTH])
        else:
            await control.set_paused(sender_id, action == "pause")
        return back()

    return router
