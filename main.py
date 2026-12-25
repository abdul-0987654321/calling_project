"""FastAPI server for the 24/7 inbound AI calling agent (Telnyx TeXML + browser demo)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from agent import AudioFormat, CallTransport, VoiceCallAgent
from config import GITHUB_REPO_URL, resolve_llm_config, settings

# =============================================================================
# Logging Setup
# =============================================================================

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("calling_agent")

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_HTML_PATH = STATIC_DIR / "demo.html"

TELNYX_AUDIO_FORMAT = AudioFormat(encoding="mulaw", sample_rate=8000, channels=1)
BROWSER_INPUT_FORMAT = AudioFormat(encoding="linear16", sample_rate=16000, channels=1)
BROWSER_OUTPUT_FORMAT = AudioFormat(encoding="linear16", sample_rate=24000, channels=1)

# Max raw PCMU bytes per outbound Telnyx WebSocket frame (1600 bytes = 200ms at 8kHz).
TELNYX_MAX_CHUNK_BYTES = 1600


# =============================================================================
# Modular Telephony Layer (swap in Twilio or Plivo by subclassing TelephonyAdapter)
# =============================================================================


class TelephonyAdapter(ABC):
    """Contract for inbound telephony providers using bidirectional WebSocket media."""

    provider_name: str

    @abstractmethod
    def build_incoming_call_response(self, stream_url: str) -> Response:
        """Return the provider webhook response (TeXML / TwiML / Plivo XML)."""

    @abstractmethod
    async def handle_media_stream(self, websocket: WebSocket) -> None:
        """Run the provider's WebSocket media stream loop connected to VoiceCallAgent."""


class TelnyxMediaStreamTransport(CallTransport):
    """Telnyx TeXML bidirectional WebSocket transport (PCMU 8kHz mu-law)."""

    source = "telnyx"
    input_format = TELNYX_AUDIO_FORMAT
    output_format = TELNYX_AUDIO_FORMAT

    def __init__(self, websocket: WebSocket, stream_id: str, call_id: str) -> None:
        self._ws = websocket
        self._stream_id = stream_id
        self.call_id = call_id
        self._send_lock = asyncio.Lock()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            await self._ws.send_text(json.dumps(payload))

    async def send_audio(self, chunk: bytes) -> None:
        for offset in range(0, len(chunk), TELNYX_MAX_CHUNK_BYTES):
            slice_bytes = chunk[offset : offset + TELNYX_MAX_CHUNK_BYTES]
            encoded = base64.b64encode(slice_bytes).decode("ascii")
            try:
                await self._send_json(
                    {
                        "event": "media",
                        "stream_id": self._stream_id,
                        "media": {"payload": encoded},
                    }
                )
            except Exception:
                return

    async def clear_audio(self) -> None:
        try:
            await self._send_json(
                {
                    "event": "clear",
                    "stream_id": self._stream_id,
                }
            )
        except Exception:
            pass

    async def send_mark(self, name: str) -> None:
        try:
            await self._send_json(
                {
                    "event": "mark",
                    "stream_id": self._stream_id,
                    "mark": {"name": name},
                }
            )
        except Exception:
            pass


class TelnyxAdapter(TelephonyAdapter):
    """Telnyx TeXML implementation of TelephonyAdapter."""

    provider_name = "telnyx"

    def build_incoming_call_response(self, stream_url: str) -> Response:
        # Quote/escape URL cleanly for XML attributes.
        escaped_url = quoteattr(stream_url)
        texml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            "  <Connect>\n"
            f"    <Stream url={escaped_url} "
            'track="inbound_track" '
            'bidirectionalMode="rtp" '
            'bidirectionalCodec="PCMU" '
            'bidirectionalSamplingRate="8000" />\n'
            "  </Connect>\n"
            "</Response>"
        )
        return Response(content=texml, media_type="application/xml")

    async def handle_media_stream(self, websocket: WebSocket) -> None:
        await websocket.accept()
        agent: VoiceCallAgent | None = None
        disconnect_reason = "stream_closed"

        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue

                event = msg.get("event")

                if event == "connected":
                    logger.info("Telnyx media WebSocket connected")

                elif event == "start":
                    start_info = msg.get("start") or {}
                    stream_id = (
                        msg.get("stream_id")
                        or start_info.get("stream_id")
                        or msg.get("streamSid")
                        or uuid.uuid4().hex[:12]
                    )
                    raw_call_id = (
                        start_info.get("call_control_id")
                        or start_info.get("call_sid")
                        or stream_id
                    )
                    short_call_id = str(raw_call_id)[-10:]

                    caller_info = {
                        "from": start_info.get("from") or start_info.get("caller"),
                        "to": start_info.get("to") or start_info.get("callee"),
                    }

                    transport = TelnyxMediaStreamTransport(
                        websocket=websocket,
                        stream_id=str(stream_id),
                        call_id=short_call_id,
                    )
                    agent = VoiceCallAgent(
                        transport=transport,
                        app_settings=settings,
                        caller_info=caller_info,
                    )
                    await agent.start()

                elif event == "media" and agent is not None:
                    media = msg.get("media") or {}
                    track = media.get("track", "inbound_track")
                    # Never feed outbound AI audio back into STT.
                    if track not in ("inbound_track", "inbound"):
                        continue
                    payload_b64 = media.get("payload")
                    if payload_b64:
                        try:
                            pcm_bytes = base64.b64decode(payload_b64)
                            await agent.push_audio(pcm_bytes)
                        except Exception as exc:
                            logger.warning("Failed decoding inbound media chunk: %s", exc)

                elif event == "mark" and agent is not None:
                    mark_name = (msg.get("mark") or {}).get("name", "")
                    if mark_name:
                        agent.on_mark(mark_name)

                elif event == "stop":
                    disconnect_reason = "caller_hangup"
                    break

        except WebSocketDisconnect:
            disconnect_reason = "websocket_disconnect"
        except Exception as exc:
            disconnect_reason = f"error:{type(exc).__name__}"
            logger.error("Telnyx media stream error: %s", exc)
        finally:
            if agent is not None:
                await agent.close(reason=disconnect_reason)


def get_telephony_adapter(provider: str) -> TelephonyAdapter:
    """Factory returning the configured telephony adapter.

    To add Twilio or Plivo later:
      1. Subclass CallTransport and TelephonyAdapter.
      2. Register the new provider name here.
      3. Set TELEPHONY_PROVIDER=twilio (or plivo).
    """
    adapters: dict[str, type[TelephonyAdapter]] = {
        "telnyx": TelnyxAdapter,
    }
    adapter_cls = adapters.get(provider)
    if adapter_cls is None:
        supported = ", ".join(sorted(adapters))
        raise ValueError(
            f"Unsupported TELEPHONY_PROVIDER='{provider}'. Supported: {supported}."
        )
    return adapter_cls()


# =============================================================================
# Browser Demo Transport (reuses the exact same VoiceCallAgent pipeline)
# =============================================================================


class BrowserWebSocketTransport(CallTransport):
    """Browser demo transport streaming raw linear16 PCM audio + live transcript JSON."""

    source = "browser"
    input_format = BROWSER_INPUT_FORMAT
    output_format = BROWSER_OUTPUT_FORMAT

    def __init__(self, websocket: WebSocket, call_id: str) -> None:
        self._ws = websocket
        self.call_id = call_id
        self._send_lock = asyncio.Lock()

    async def send_audio(self, chunk: bytes) -> None:
        try:
            async with self._send_lock:
                await self._ws.send_bytes(chunk)
        except Exception:
            pass

    async def emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            async with self._send_lock:
                await self._ws.send_text(json.dumps({"type": event_type, **payload}))
        except Exception:
            pass

    async def clear_audio(self) -> None:
        await self.emit_event("clear_audio", {})

    async def send_mark(self, name: str) -> None:
        await self.emit_event("mark", {"name": name})


# =============================================================================
# Helpers
# =============================================================================


def resolve_stream_url(request: Request, path: str = "/media-stream") -> str:
    """Build a wss:// (or ws://) WebSocket URL using PUBLIC_URL or request headers."""
    if settings.public_url:
        base = settings.public_url
        if base.startswith("https://"):
            ws_base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            ws_base = "ws://" + base[len("http://") :]
        elif base.startswith(("wss://", "ws://")):
            ws_base = base
        else:
            ws_base = f"wss://{base}"
        return f"{ws_base.rstrip('/')}{path}"

    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    scheme = forwarded_proto or request.url.scheme or "https"
    ws_scheme = "wss" if scheme in ("https", "wss") else "ws"

    forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    host = forwarded_host or request.headers.get("host") or request.url.netloc
    return f"{ws_scheme}://{host}{path}"


# =============================================================================
# FastAPI App
# =============================================================================

telephony_adapter = get_telephony_adapter(settings.telephony_provider)


@asynccontextmanager
async def lifespan(_: FastAPI):
    llm_cfg = resolve_llm_config(settings)
    logger.info(
        "Starting AI Calling Agent | business=%s | telephony=%s | llm=%s/%s (%s) | "
        "stt=%s | tts=%s | deepgram_key=%s | llm_key=%s",
        settings.business_name,
        telephony_adapter.provider_name,
        llm_cfg.provider,
        llm_cfg.model,
        llm_cfg.base_url,
        settings.deepgram_stt_model,
        settings.deepgram_tts_model,
        "set" if settings.deepgram_api_key else "MISSING",
        "set" if llm_cfg.api_key else "MISSING",
    )
    yield
    logger.info("Shutting down AI Calling Agent")


app = FastAPI(
    title=f"{settings.business_name} - AI Calling Agent",
    description="Scratch-built 24/7 inbound AI receptionist using Telnyx TeXML, Deepgram Nova-3, OpenAI-compatible LLM, and Deepgram Aura.",
    lifespan=lifespan,
)


@app.get("/")
async def health_check() -> dict[str, Any]:
    """Health check endpoint (also used by Render)."""
    llm_cfg = resolve_llm_config(settings)
    return {
        "status": "ok",
        "service": "calling_project",
        "business_name": settings.business_name,
        "telephony_provider": telephony_adapter.provider_name,
        "llm_provider": llm_cfg.provider,
        "llm_model": llm_cfg.model,
        "stt_model": settings.deepgram_stt_model,
        "tts_model": settings.deepgram_tts_model,
        "demo_url": "/demo",
        "repo_url": GITHUB_REPO_URL,
        "config_ready": {
            "deepgram_api_key": bool(settings.deepgram_api_key),
            "llm_api_key": bool(llm_cfg.api_key),
            "telnyx_api_key": bool(settings.telnyx_api_key),
            "telnyx_phone_number": bool(settings.telnyx_phone_number),
        },
    }


@app.get("/demo")
async def demo_page() -> FileResponse:
    """Serve the live browser voice demo UI."""
    return FileResponse(
        DEMO_HTML_PATH,
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/incoming-call")
async def incoming_call(request: Request) -> Response:
    """Telnyx TeXML webhook returning bidirectional WebSocket streaming instructions."""
    caller_from = ""
    caller_to = ""
    call_sid = ""
    content_type = request.headers.get("content-type", "")
    try:
        if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
            form = await request.form()
            caller_from = str(form.get("From", ""))
            caller_to = str(form.get("To", ""))
            call_sid = str(form.get("CallSid", ""))
        elif "application/json" in content_type:
            body = await request.json()
            caller_from = str(body.get("from", ""))
            caller_to = str(body.get("to", ""))
            call_sid = str(body.get("call_control_id", ""))
    except Exception:
        pass

    stream_url = resolve_stream_url(request, "/media-stream")
    logger.info(
        "Incoming call webhook | provider=%s | call=%s | from=%s | to=%s | stream_url=%s",
        telephony_adapter.provider_name,
        call_sid or "unknown",
        caller_from or "unknown",
        caller_to or "unknown",
        stream_url,
    )
    return telephony_adapter.build_incoming_call_response(stream_url)


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket) -> None:
    """Bidirectional telephony media WebSocket endpoint."""
    await telephony_adapter.handle_media_stream(websocket)


@app.websocket("/web-stream")
async def web_stream(websocket: WebSocket) -> None:
    """Browser demo WebSocket endpoint connected to the exact same AI voice pipeline."""
    await websocket.accept()
    call_id = f"web-{uuid.uuid4().hex[:6]}"
    transport = BrowserWebSocketTransport(websocket=websocket, call_id=call_id)
    agent = VoiceCallAgent(transport=transport, app_settings=settings)
    disconnect_reason = "ended_by_user"

    try:
        await transport.emit_event(
            "ready",
            {
                "call_id": call_id,
                "business_name": settings.business_name,
                "input_sample_rate": BROWSER_INPUT_FORMAT.sample_rate,
                "output_sample_rate": BROWSER_OUTPUT_FORMAT.sample_rate,
            },
        )
        await agent.start()

        while True:
            message = await websocket.receive()
            msg_type = message.get("type")

            if msg_type == "websocket.disconnect":
                disconnect_reason = "websocket_disconnect"
                break

            raw_bytes = message.get("bytes")
            if raw_bytes:
                await agent.push_audio(raw_bytes)
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue

            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            cmd = data.get("type")
            if cmd == "stop":
                disconnect_reason = "ended_by_user"
                break
            elif cmd == "playback_done":
                turn = data.get("turn")
                if turn is not None:
                    agent.on_mark(f"turn-{turn}")
            elif cmd == "ping":
                await transport.emit_event("pong", {})

    except WebSocketDisconnect:
        disconnect_reason = "websocket_disconnect"
    except Exception as exc:
        disconnect_reason = f"error:{type(exc).__name__}"
        logger.error("[CALL %s] Browser stream error: %s", call_id, exc)
    finally:
        await agent.close(reason=disconnect_reason)
