"""Private phone-friendly page to pause or resume the bot per chat."""

from __future__ import annotations

import asyncio
import html
import secrets
from dataclasses import dataclass

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

MIN_PASSWORD_LENGTH = 12


@dataclass
class Chat:
    sender_id: str
    paused: bool = False
    last_text: str = ""


class ChatControl:
    """Pause state, kept in PostgreSQL when a database URL is given."""

    def __init__(self, database_url: str = "") -> None:
        self._database_url = database_url
        self._chats: dict[str, Chat] = {}

    async def _run(self, query: str, params: tuple = ()) -> list[tuple]:
        async with await psycopg.AsyncConnection.connect(
            self._database_url
        ) as connection:
            cursor = await connection.execute(query, params)
            return await cursor.fetchall() if cursor.description else []

    async def initialize(self) -> None:
        if self._database_url:
            await self._run(
                "CREATE TABLE IF NOT EXISTS dm_chat_control ("
                "sender_id TEXT PRIMARY KEY, paused BOOLEAN NOT NULL DEFAULT FALSE, "
                "last_text TEXT NOT NULL DEFAULT '', "
                "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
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

    async def is_paused(self, sender_id: str) -> bool:
        if not self._database_url:
            chat = self._chats.get(sender_id)
            return chat is not None and chat.paused
        rows = await self._run(
            "SELECT paused FROM dm_chat_control WHERE sender_id = %s", (sender_id,)
        )
        return bool(rows and rows[0][0])

    async def chats(self) -> list[Chat]:
        if not self._database_url:
            return list(self._chats.values())
        rows = await self._run(
            "SELECT sender_id, paused, last_text FROM dm_chat_control "
            "ORDER BY updated_at DESC LIMIT 100"
        )
        return [Chat(*row) for row in rows]


def create_control_router(control: ChatControl, password: str) -> APIRouter:
    router = APIRouter()
    basic = HTTPBasic()

    async def authorize(credentials: HTTPBasicCredentials = Depends(basic)) -> None:
        if len(password) < MIN_PASSWORD_LENGTH:
            raise HTTPException(503, "Set CONTROL_PASSWORD (12+ characters)")
        if not secrets.compare_digest(
            credentials.password.encode(), password.encode()
        ):
            await asyncio.sleep(1)
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    @router.get("/control", dependencies=[Depends(authorize)])
    async def page() -> HTMLResponse:
        rows = "".join(
            f"<form method=post action='/control/{html.escape(chat.sender_id)}/"
            f"{'active' if chat.paused else 'pause'}'>"
            f"<p><b>{html.escape(chat.last_text)}</b><br>"
            f"ID {html.escape(chat.sender_id)}<br>"
            f"{'⏸ Paused' if chat.paused else '✅ Active'} "
            f"<button>{'Active karo' if chat.paused else 'Pause karo'}</button>"
            "</p></form>"
            for chat in await control.chats()
        )
        return HTMLResponse(
            "<!doctype html><meta name=viewport content='width=device-width'>"
            "<style>body{font:18px sans-serif;padding:12px}"
            "button{font-size:18px;padding:8px 16px}</style>"
            "<h2>Bot control</h2>" + (rows or "Abhi koi chat nahi."),
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/control/{sender_id}/{action}", dependencies=[Depends(authorize)])
    async def change(sender_id: str, action: str, request: Request):
        # Browsers label cross-site form posts; refuse them.
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403)
        if action not in {"pause", "active"} or not sender_id.isdecimal():
            raise HTTPException(404)
        await control.set_paused(sender_id, action == "pause")
        return RedirectResponse("/control", status_code=303)

    return router
