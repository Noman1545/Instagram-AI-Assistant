import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.control import ChatControl, create_control_router


def test_control_page_needs_password_and_toggles_pause() -> None:
    control = ChatControl()
    asyncio.run(control.record("42", "<b>hi</b>"))
    app = FastAPI()
    app.include_router(create_control_router(control, "long-test-password"))
    client = TestClient(app)
    auth = ("me", "long-test-password")

    assert client.get("/control").status_code == 401
    assert "&lt;b&gt;hi" in client.get("/control", auth=auth).text

    client.post("/control/42/pause", auth=auth, follow_redirects=False)
    assert asyncio.run(control.is_paused("42"))
    client.post("/control/42/active", auth=auth, follow_redirects=False)
    assert not asyncio.run(control.is_paused("42"))
