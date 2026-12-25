# 24/7 Inbound AI Calling Agent

A clean, scratch-built real-time AI phone receptionist built with **FastAPI**, **WebSockets**, **Telnyx TeXML**, **Deepgram Nova-3 STT**, an **OpenAI-compatible streaming LLM** (OpenAI or Telnyx Inference), and **Deepgram Aura TTS** — no Vapi, Retell, or Bland.

Repository: https://github.com/abdul-0987654321/calling_project

## How It Works

```text
Caller (Telnyx PCMU 8kHz) ──WS /media-stream──┐
                                              ├──▶ VoiceCallAgent (agent.py)
Browser Mic (PCM 16kHz)  ──WS /web-stream─────┘       ├── Deepgram Nova-3 STT (streaming WS)
                                                      ├── LLM (streaming OpenAI-compatible)
                                                      └── Deepgram Aura TTS (streaming WS)
```

Both phone calls and the live browser demo share the exact same `VoiceCallAgent` pipeline, including natural **barge-in / interruption handling**.

## Project Files

- `main.py` — FastAPI server (`GET /`, `POST /incoming-call`, `WS /media-stream`, `WS /web-stream`, `GET /demo`, `GET /dashboard`, `GET /api/ping-status`, `POST /api/ping-now`, `GET /api/calls`, `DELETE /api/calls`, `GET /api/calls/{call_id}/transcript`), modular `TelephonyAdapter` layer (`TelnyxAdapter`), in-memory `CallHistoryStore`, and built-in 4-minute self-ping keep-alive monitor
- `agent.py` — Real-time voice pipeline (Deepgram Nova-3 STT → streaming LLM → Deepgram Aura TTS + barge-in)
- `config.py` — Environment variables, LLM provider switcher (OpenAI / Telnyx Inference), `DEEPGRAM_TTS_MODEL` option, and customizable receptionist prompt
- `static/demo.html` — Live browser voice call demo UI with side-panel Self-Ping latency/uptime graph and Call History preview
- `static/dashboard.html` — Dedicated Call History & Transcript Dashboard (`GET /dashboard`) with KPI counts, source filters, search, copy, `.txt` download, and JSON export
- `requirements.txt` — Minimal Python 3.11+ dependencies
- `render.yaml` — Render free-tier Web Service blueprint
- `.env.example` — Template for required environment variables
- `.gitignore` — Excludes `.env`, `.venv/`, `__pycache__/`, `*.pyc`, and logs

## Local Setup

1. Create and activate a virtual environment (Python 3.11+):
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Fill in `DEEPGRAM_API_KEY`, `OPENAI_API_KEY` (or `TELNYX_API_KEY` if using Telnyx Inference), and your Telnyx values.
4. Start the server:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```
5. Open the live browser demo at `http://localhost:8000/demo` (health check at `http://localhost:8000/`).

## Switching LLM Provider

- **OpenAI (default):**
  ```env
  OPENAI_API_KEY=sk-...
  LLM_BASE_URL=https://api.openai.com/v1
  LLM_MODEL=gpt-4o-mini
  ```
- **Telnyx Inference:**
  ```env
  TELNYX_API_KEY=KEY...
  LLM_BASE_URL=https://api.telnyx.com/v2/ai/openai
  LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
  ```
  (`config.py` also accepts `https://api.telnyx.com/v2/ai` and automatically switches to `TELNYX_API_KEY`.)

## Call History (In-Memory)

- Completed browser (`/web-stream`) and Telnyx phone (`/media-stream`) calls are stored automatically in memory (latest 50 calls, no database needed) and shown on `/demo` under **Call History** with expandable transcripts and a **Copy Transcript** button.
- API endpoints: `GET /api/calls` (newest first) and `DELETE /api/calls` (clear history).
- Because history is in-memory, it survives browser refreshes but clears whenever the Render server restarts or redeploys.

## TTS Cost Option

`DEEPGRAM_TTS_MODEL` defaults to `aura-2-thalia-en`. If you want to cut Deepgram TTS cost roughly in half, set `DEEPGRAM_TTS_MODEL=aura-asteria-en` (Aura-1) in `.env` or Render environment variables.

## Customizing the Receptionist

Edit the top section of `config.py` (`BUSINESS_NAME`, `BUSINESS_LOCATION`, `BUSINESS_HOURS`, `BUSINESS_SERVICES`, `BOOKING_QUESTIONS`, `GREETING_MESSAGE`, and `SYSTEM_PROMPT`).

## Deploy to Render (Free Tier)

1. Push this repo to GitHub (confirm `.env` is ignored and never committed).
2. In Render, choose **New → Blueprint** and connect `https://github.com/abdul-0987654321/calling_project` (or create a **Web Service** manually with build `pip install -r requirements.txt` and start `uvicorn main:app --host 0.0.0.0 --port $PORT`).
3. Set the environment variables marked `sync: false` in Render (`TELNYX_API_KEY`, `TELNYX_PHONE_NUMBER`, `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`, `PUBLIC_URL`).
4. Note that Render free-tier services sleep when idle; the first request after idle takes a few seconds to wake up.

## Connect Telnyx TeXML

1. In the Telnyx Mission Control Portal, create or edit a **TeXML Application**.
2. Set the Voice URL (`POST`) to:
   ```text
   https://<your-render-service>.onrender.com/incoming-call
   ```
3. Assign your Telnyx phone number to that TeXML Application and place a test call.

## Swapping Telephony Providers Later

Telephony code is isolated behind `TelephonyAdapter` and `CallTransport` in `main.py`. To add Twilio or Plivo later, subclass both, register the provider in `get_telephony_adapter()`, and set `TELEPHONY_PROVIDER`.
