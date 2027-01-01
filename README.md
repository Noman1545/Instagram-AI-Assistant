---
title: Instagram AI Assistant
sdk: docker
app_port: 7860
---

# Instagram AI Assistant

FastAPI webhook receiver with duplicate-delivery protection, conversation memory,
and optional Gemini, ElevenLabs, and Instagram Messaging integrations.

## Local setup

1. Copy `.env.example` to `.env` and set `IG_VERIFY_TOKEN` and `IG_APP_SECRET`.
2. Set `DATABASE_URL` to a PostgreSQL 18 database that already exists. The
   `DATABASE_URL` account must be able to create the application's two tables.
3. Optional integrations stay in dry-run/fallback mode when their keys are blank:
   `GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, and `IG_ACCESS_TOKEN`. Gemini uses
   `GEMINI_MODEL=gemini-3.6-flash` by default; override it with a model available
   to your API key. Set `ELEVENLABS_VOICE_ID` to enable synthesized voice
   replies. Instagram outbound messaging needs a token with the required
   messaging access. The client uses
   `https://graph.instagram.com/{version}/me/messages` by default; Page tokens
   beginning with `EAA` use Facebook Graph directly. On Instagram Graph 401, it
   logs the response and retries Facebook Graph. For Facebook Graph requests,
   `FACEBOOK_PAGE_ID` takes precedence; otherwise `IG_USER_ID` (or legacy
   `INSTAGRAM_USER_ID`) selects `/{id}/messages`. It uses `/me/messages` only
   when neither ID is configured.
   Sender roles may be configured by numeric Instagram sender ID in the ignored
   `config/dm_profiles.local.json`; start from `config/dm_profiles.example.json`.
4. Start the local webhook app:

   ```powershell
   uv run --env-file .env fastapi dev app/ig_webhook.py
   ```

## Docker and Hugging Face Spaces

Use the Docker SDK and the repository-root `Dockerfile`. Configure Space secrets
for `IG_VERIFY_TOKEN`, `IG_APP_SECRET`, and `DATABASE_URL`; add
`GEMINI_API_KEY` and `IG_ACCESS_TOKEN` to enable generated replies and outbound
Instagram messages. Do not copy local `.env` or `*.local.json` files into the
image. The container listens on port 7860. Missing optional profile and seasonal
local files use the default profile and checked-in seasonal example.

When `DATABASE_URL` is configured, app startup initializes the PostgreSQL tables
and uses PostgreSQL idempotency and conversation stores. Without it, the app
uses in-memory stores for local dry runs. `create_app(router=...)` can still
receive an explicit router for tests or custom deployments.

## Local webhook test with Cloudflare Tunnel

The webhook GET verification and POST handler are both mounted at
`/webhook/instagram`. Start the local server from the repository root:

```powershell
uv run --env-file .env python -c "import os,uvicorn; os.environ['IG_ACCESS_TOKEN']=''; os.environ['BOT_EVENT_OVERRIDE']='none'; uvicorn.run('app.ig_webhook:app', host='127.0.0.1', port=8000, access_log=False)"
```

This keeps the `.env` Instagram token out of the app process, disables
seasonal greetings, and suppresses access logs. The app still uses the Gemini
key and Neon `DATABASE_URL` from `.env`.

To exercise a real Gemini reply without making a Meta request:

```powershell
$env:RUN_LIVE_GEMINI_TEST = '1'
uv run --env-file .env pytest -q tests/test_live_gemini.py
Remove-Item Env:RUN_LIVE_GEMINI_TEST
```

The test passes only for a non-fallback Gemini response and guards against
calling the Meta sender. It is skipped in the normal test suite unless
explicitly enabled.

In another terminal, install `cloudflared` if needed (`winget install --id
Cloudflare.cloudflared -e` on Windows), then start a temporary HTTPS tunnel:

```powershell
cloudflared tunnel --url http://127.0.0.1:8000
```

Use the printed HTTPS URL followed by `/webhook/instagram` as the Meta callback
URL. The tunnel remains available only while its process is running. Keep
`IG_VERIFY_TOKEN` and `IG_APP_SECRET` configured in `.env`; send a sample POST
with an `X-Hub-Signature-256` HMAC-SHA256 header calculated over the exact raw
JSON request body. With `DATABASE_URL` set, check the
`instagram_conversation_messages` and `instagram_message_idempotency` tables for
the processed test turn.

Copy `config/dm_profiles.example.json` to the ignored
`config/dm_profiles.local.json`, then map numeric sender IDs to `friend`,
`bestie`, or `gf` under its `senders` object. Unknown senders use `default`.

## Seasonal greetings

The bot loads seasonal event definitions from `config/seasonal_events.example.json`.
Set `BOT_TIMEZONE=Asia/Karachi` to evaluate calendar dates in the configured
timezone and `BOT_SEASONAL_CONFIG=config/seasonal_events.example.json` to select
the configuration file. To customize it locally, copy the example to the
git-ignored `config/seasonal_events.local.json` and set
`BOT_SEASONAL_CONFIG=config/seasonal_events.local.json`. Neither config file
contains credentials.

Fixed calendar events use `fixed_date` and an inclusive `active_window`; the
example New Year greeting runs only on Jan 1 in the configured timezone and is
included with that sender's normal reply once per event. Explicit overrides do
not extend New Year beyond Jan 1. Moon-dependent events support optional
`approximate_windows` (disabled by default via
`approximate_windows_enabled: false`) and manual `sightings` dates. For example,
set `"ramadan_start_date": "YYYY-MM-DD"` in the local config when the moon is
sighted; the configured Ramadan duration then applies. Eid sighting dates can
be supplied the same way. To immediately select a manually confirmed event,
set `BOT_EVENT_OVERRIDE=ramadan_mubarak`; use `auto` to return to date/priority
selection or `none` to disable seasonal greetings. Higher `priority` wins when
active windows overlap. A sender who already received that event's seasonal
line receives normal conversational replies on every DM; the greeting is
included only once. Existing role tones and the four-reel burst replies continue
to take precedence as before.

The default handlers do not send outbound DMs unless `IG_ACCESS_TOKEN` is set.
With a configured token, generated or fallback text replies are sent to the
Instagram-scoped sender ID through the Meta Graph `/me/messages` endpoint.
Facebook Graph uses the Page selected by the Page access token (`/me/messages`)
unless `FACEBOOK_PAGE_ID`, `IG_USER_ID`, or legacy `INSTAGRAM_USER_ID` is set.
The recipient ID remains the sender's Instagram-scoped ID from the webhook.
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
