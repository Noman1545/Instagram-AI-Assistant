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
   Sender roles may be configured by numeric Instagram sender ID in the ignored
   `config/dm_profiles.local.json`; start from `config/dm_profiles.example.json`.
4. Start the local webhook app:

   ```powershell
   uv run --env-file .env fastapi dev app/ig_webhook.py
   ```

When `DATABASE_URL` is configured, app startup initializes the PostgreSQL tables
and uses PostgreSQL idempotency and conversation stores. Without it, the app
uses in-memory stores for local dry runs. `create_app(router=...)` can still
receive an explicit router for tests or custom deployments.

Copy `config/dm_profiles.example.json` to the ignored
`config/dm_profiles.local.json`, then map numeric sender IDs to `friend`,
`bestie`, or `gf` under its `senders` object. Unknown senders use `default`.

The default handlers do not send outbound DMs unless `IG_ACCESS_TOKEN` is set.
With a configured token, generated or fallback text replies are sent to the
Instagram-scoped sender ID through the Meta Graph `/me/messages` endpoint.
Only fixed role tone instructions are added to Gemini's system prompt. Resolved
roles are stored with both messages in the PostgreSQL conversation history.

Four reel/share/media attachment events from one sender within 10 seconds
trigger one role-specific rotating reply without a Gemini call. Burst replies
are rate-limited per sender for 60 seconds; PostgreSQL stores the cooldown,
rotation state, and trigger log.

## Tests

```powershell
uv run pytest -q
```
