# Instagram AI Assistant

FastAPI webhook receiver with duplicate-delivery protection, conversation memory,
and optional Gemini, ElevenLabs, and Instagram Messaging integrations.

## Local setup

1. Copy `.env.example` to `.env` and set `IG_VERIFY_TOKEN` and `IG_APP_SECRET`.
2. Set `DATABASE_URL` to a PostgreSQL 18 database that already exists. The
   `DATABASE_URL` account must be able to create the application's two tables.
3. Optional integrations stay in dry-run/fallback mode when their keys are blank:
   `GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, and `IG_ACCESS_TOKEN`. Set
   `ELEVENLABS_VOICE_ID` to enable synthesized voice replies. Instagram outbound
   messaging needs a Meta Page access token with the required messaging access.
4. Start the local webhook app:

   ```powershell
   uv run --env-file .env uvicorn app.ig_webhook:create_app --factory --reload
   ```

Without a database-backed router, the app uses in-memory idempotency and history.
For PostgreSQL persistence, call `initialize_postgres_tables(DATABASE_URL)` at
startup and inject an `EventRouter` configured with `PostgresIdempotencyStore`
and `PostgresConversationMemory` into `create_app(router=...)`.

The default handlers do not send outbound DMs unless `IG_ACCESS_TOKEN` is set.
With a configured token, generated or fallback text replies are sent to the
Instagram-scoped sender ID through the Meta Graph `/me/messages` endpoint.

## Tests

```powershell
uv run pytest -q
```
