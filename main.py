"""FastAPI server for the 24/7 inbound AI calling agent (Telnyx TeXML + browser demo)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import quoteattr

import httpx
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse

from openai import AsyncOpenAI

from agent import AudioFormat, CallTransport, VoiceCallAgent
from config import GITHUB_REPO_URL, LLMConfig, build_llm_client, resolve_llm_config, settings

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
DASHBOARD_HTML_PATH = STATIC_DIR / "dashboard.html"

TELNYX_AUDIO_FORMAT = AudioFormat(encoding="mulaw", sample_rate=8000, channels=1)
BROWSER_INPUT_FORMAT = AudioFormat(encoding="linear16", sample_rate=16000, channels=1)
BROWSER_OUTPUT_FORMAT = AudioFormat(encoding="linear16", sample_rate=24000, channels=1)

# Strict G.711 mu-law (PCMU) 8kHz telephony RTP packetization: 160 bytes = 20ms.
# Sending larger unpaced chunks overflows Telnyx's jitter buffer and garbles audio.
TELNYX_FRAME_BYTES = 160
TELNYX_FRAME_INTERVAL_SEC = 0.020
MULAW_SILENCE_BYTE = 0xFF


def _mulaw_byte_to_linear(u_val: int) -> int:
    """Decode one ITU-T G.711 mu-law byte (0..255) into a signed 16-bit linear sample."""
    u_val = (~u_val) & 0xFF
    sign = u_val & 0x80
    exponent = (u_val >> 4) & 0x07
    mantissa = u_val & 0x0F
    sample = ((mantissa << 3) + 0x84) << exponent
    sample -= 0x84
    return -sample if sign else sample


def _linear_to_mulaw_byte(sample: int) -> int:
    """Encode a signed 16-bit linear sample into one ITU-T G.711 mu-law byte."""
    bias = 0x84
    clip = 32635
    sign = 0x80 if sample < 0 else 0
    if sample < 0:
        sample = -sample
    if sample > clip:
        sample = clip
    sample += bias
    exponent = 7
    mask = 0x4000
    while exponent > 0 and (sample & mask) == 0:
        exponent -= 1
        mask >>= 1
    mantissa = (sample >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def _build_mulaw_gain_table(gain: float) -> bytes:
    """Precompute a 256-byte soft-limited G.711 mu-law gain lookup table."""
    if abs(gain - 1.0) < 0.01:
        return bytes(range(256))
    table = bytearray(256)
    for b in range(256):
        linear = _mulaw_byte_to_linear(b)
        if linear == 0:
            table[b] = b
            continue
        # Soft tanh saturation keeps quiet speech louder without harsh clipping.
        normalized = (linear / 32768.0) * gain
        shaped = math.tanh(normalized * 1.15) / math.tanh(1.15)
        boosted = int(round(shaped * 32635.0))
        table[b] = _linear_to_mulaw_byte(boosted)
    return bytes(table)


TELNYX_MULAW_GAIN_TABLE = _build_mulaw_gain_table(settings.tts_volume_gain)
TELNYX_LINEAR_RMS_LUT = [_mulaw_byte_to_linear(b) for b in range(256)]

# Keep-alive monitor history capacity (~4 hours at 4-minute intervals).
KEEPALIVE_HISTORY_LIMIT = 60
KEEPALIVE_STARTUP_DELAY_SECONDS = 10.0

# In-memory call history capacity (newest 50 completed calls; resets on restart).
CALL_HISTORY_LIMIT = 50
PENDING_CALLERS_LIMIT = 100


# =============================================================================
# In-Memory Call History & Transcript Store (no database required)
# =============================================================================


class CallHistoryStore:
    """Thread-safe in-memory store for the latest completed phone and web calls."""

    def __init__(self, maxlen: int = CALL_HISTORY_LIMIT) -> None:
        self._calls: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._pending_callers: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def remember_caller(self, call_sid: str, caller_from: str) -> None:
        """Cache caller number from POST /incoming-call in case WS start omits it."""
        if not call_sid or not caller_from:
            return
        with self._lock:
            self._pending_callers[call_sid] = caller_from
            self._pending_callers.move_to_end(call_sid)
            while len(self._pending_callers) > PENDING_CALLERS_LIMIT:
                self._pending_callers.popitem(last=False)

    def pop_caller(self, *call_ids: str | None) -> str | None:
        with self._lock:
            for cid in call_ids:
                if cid and cid in self._pending_callers:
                    return self._pending_callers.pop(cid)
        return None

    def add(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._calls.append(record)

    def list_newest_first(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._calls))

    def get_by_id(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            for call in self._calls:
                if call.get("id") == call_id:
                    return call
        return None

    def clear(self) -> int:
        with self._lock:
            count = len(self._calls)
            self._calls.clear()
            return count


# =============================================================================
# Built-in 24/7 Self-Ping Keep-Alive Monitor
# =============================================================================


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_keepalive_target(public_url: str) -> str:
    if not public_url:
        return ""
    base = public_url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"https://{base}"
    return f"{base}/?keepalive=1"


class KeepAliveMonitor:
    """Periodically pings the deployed service URL and tracks latency/uptime history."""

    def __init__(self, target_url: str, interval_seconds: int, enabled: bool) -> None:
        self.target_url = target_url
        self.interval_seconds = interval_seconds
        self.enabled = enabled
        self.history: deque[dict[str, Any]] = deque(maxlen=KEEPALIVE_HISTORY_LIMIT)
        self.total_pings = 0
        self.success_count = 0
        self.fail_count = 0
        self.next_ping_ts: float | None = None

        self._task: asyncio.Task[None] | None = None
        self._ping_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if not self.enabled:
            logger.info("Self-ping disabled (KEEPALIVE_ENABLED=false)")
            return
        if not self.target_url:
            logger.info(
                "Self-ping waiting for URL (set PUBLIC_URL or deploy on Render with RENDER_EXTERNAL_URL)"
            )
            return
        if self._task and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="self-ping-keepalive")
        logger.info(
            "Self-ping enabled | target=%s | interval=%ds",
            self.target_url,
            self.interval_seconds,
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        self.next_ping_ts = None

    async def _loop(self) -> None:
        self.next_ping_ts = time.time() + KEEPALIVE_STARTUP_DELAY_SECONDS
        try:
            await asyncio.wait_for(
                self._stop_event.wait(), timeout=KEEPALIVE_STARTUP_DELAY_SECONDS
            )
            return
        except asyncio.TimeoutError:
            pass

        while not self._stop_event.is_set():
            await self.ping_once(trigger="auto")
            self.next_ping_ts = time.time() + self.interval_seconds
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.interval_seconds
                )
                return
            except asyncio.TimeoutError:
                continue

    async def ping_once(self, trigger: str = "manual") -> dict[str, Any]:
        if not self.target_url:
            return {
                "timestamp": _utc_iso(),
                "epoch_ms": int(time.time() * 1000),
                "ok": False,
                "status_code": None,
                "latency_ms": 0.0,
                "error": "No target URL configured (set PUBLIC_URL).",
                "trigger": trigger,
            }

        async with self._ping_lock:
            started = time.perf_counter()
            ok = False
            status_code: int | None = None
            error: str | None = None

            try:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    response = await client.get(
                        self.target_url,
                        headers={"User-Agent": "calling-project-self-ping/1.0"},
                    )
                status_code = response.status_code
                ok = 200 <= response.status_code < 400
                if not ok:
                    error = f"HTTP {response.status_code}"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            now = time.time()
            entry: dict[str, Any] = {
                "timestamp": _utc_iso(now),
                "epoch_ms": int(now * 1000),
                "ok": ok,
                "status_code": status_code,
                "latency_ms": latency_ms,
                "error": error,
                "trigger": trigger,
            }

            self.total_pings += 1
            if ok:
                self.success_count += 1
                logger.info(
                    "[KEEPALIVE] OK %s in %.1fms (%s) -> %s",
                    status_code,
                    latency_ms,
                    trigger,
                    self.target_url,
                )
            else:
                self.fail_count += 1
                logger.warning(
                    "[KEEPALIVE] FAIL %s in %.1fms (%s) -> %s",
                    error,
                    latency_ms,
                    trigger,
                    self.target_url,
                )

            self.history.append(entry)
            return entry

    def snapshot(self) -> dict[str, Any]:
        uptime_pct = (
            round((self.success_count / self.total_pings) * 100, 1)
            if self.total_pings > 0
            else None
        )
        history_list = list(self.history)
        return {
            "enabled": self.enabled,
            "active": bool(self.enabled and self.target_url and self._task and not self._task.done()),
            "target_url": self.target_url or None,
            "interval_seconds": self.interval_seconds,
            "total_pings": self.total_pings,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "uptime_pct": uptime_pct,
            "last_ping": history_list[-1] if history_list else None,
            "next_ping_at": _utc_iso(self.next_ping_ts) if self.next_ping_ts else None,
            "next_ping_epoch_ms": int(self.next_ping_ts * 1000) if self.next_ping_ts else None,
            "history": history_list,
        }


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
    async def handle_media_stream(
        self,
        websocket: WebSocket,
        on_call_complete: Callable[[dict[str, Any]], None] | None = None,
        llm_client: AsyncOpenAI | None = None,
        llm_config: LLMConfig | None = None,
    ) -> None:
        """Run the provider's WebSocket media stream loop connected to VoiceCallAgent."""


class TelnyxMediaStreamTransport(CallTransport):
    """Telnyx TeXML bidirectional WebSocket transport (PCMU 8kHz, paced 20ms RTP frames)."""

    source = "telnyx"
    input_format = TELNYX_AUDIO_FORMAT
    output_format = TELNYX_AUDIO_FORMAT

    def __init__(self, websocket: WebSocket, stream_id: str, call_id: str) -> None:
        self._ws = websocket
        self._stream_id = stream_id
        self.call_id = call_id
        self._send_lock = asyncio.Lock()
        self._carry = bytearray()
        self._out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._closed = False
        self._pacer_task = asyncio.create_task(self._pacer_loop(), name=f"telnyx-pacer-{call_id}")

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            await self._ws.send_text(json.dumps(payload))

    async def _pacer_loop(self) -> None:
        """Pace outbound PCMU frames at exact 160-byte / 20ms intervals for clean RTP audio."""
        loop = asyncio.get_running_loop()
        next_send_at = loop.time()
        try:
            while not self._closed:
                kind, payload = await self._out_queue.get()
                if kind == "mark":
                    # Flush any remaining partial bytes (<160) padded with mu-law silence.
                    if self._carry:
                        frame = bytes(self._carry) + bytes([MULAW_SILENCE_BYTE]) * (
                            TELNYX_FRAME_BYTES - len(self._carry)
                        )
                        self._carry.clear()
                        await self._send_raw_frame(frame)
                    try:
                        await self._send_json(
                            {
                                "event": "mark",
                                "stream_id": self._stream_id,
                                "mark": {"name": payload},
                            }
                        )
                    except Exception:
                        return
                    continue

                if kind == "audio":
                    now = loop.time()
                    if next_send_at < now - 0.12:
                        next_send_at = now
                    delay = next_send_at - now
                    if delay > 0:
                        await asyncio.sleep(delay)
                    await self._send_raw_frame(payload)
                    next_send_at += TELNYX_FRAME_INTERVAL_SEC
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _send_raw_frame(self, frame: bytes) -> None:
        encoded = base64.b64encode(frame).decode("ascii")
        try:
            await self._send_json(
                {
                    "event": "media",
                    "stream_id": self._stream_id,
                    "media": {"payload": encoded},
                }
            )
        except Exception:
            pass

    async def send_audio(self, chunk: bytes) -> None:
        if self._closed or not chunk:
            return
        # Apply pure-Python soft-limited gain boost so phone audio is crisp & loud.
        boosted = chunk.translate(TELNYX_MULAW_GAIN_TABLE)
        self._carry.extend(boosted)
        while len(self._carry) >= TELNYX_FRAME_BYTES:
            frame = bytes(self._carry[:TELNYX_FRAME_BYTES])
            del self._carry[:TELNYX_FRAME_BYTES]
            self._out_queue.put_nowait(("audio", frame))

    async def clear_audio(self) -> None:
        # Drain queued outbound frames immediately on barge-in.
        self._carry.clear()
        while not self._out_queue.empty():
            try:
                self._out_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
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
        if self._closed:
            return
        self._out_queue.put_nowait(("mark", name))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pacer_task and not self._pacer_task.done():
            self._pacer_task.cancel()
            try:
                await self._pacer_task
            except (asyncio.CancelledError, Exception):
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

    async def handle_media_stream(
        self,
        websocket: WebSocket,
        on_call_complete: Callable[[dict[str, Any]], None] | None = None,
        llm_client: AsyncOpenAI | None = None,
        llm_config: LLMConfig | None = None,
    ) -> None:
        await websocket.accept()
        agent: VoiceCallAgent | None = None
        disconnect_reason = "stream_closed"
        inbound_level_logged = False
        inbound_bytes = 0
        inbound_peak = 0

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
                    custom_params = start_info.get("custom_parameters") or {}
                    stream_id = (
                        msg.get("stream_id")
                        or start_info.get("stream_id")
                        or msg.get("streamSid")
                        or uuid.uuid4().hex[:12]
                    )
                    call_control_id = start_info.get("call_control_id")
                    call_sid = start_info.get("call_sid")
                    raw_call_id = call_control_id or call_sid or stream_id
                    short_call_id = str(raw_call_id)[-10:]

                    cached_from = call_history_store.pop_caller(
                        str(call_sid) if call_sid else None,
                        str(call_control_id) if call_control_id else None,
                    )
                    caller_from = (
                        start_info.get("from")
                        or start_info.get("caller")
                        or custom_params.get("from")
                        or cached_from
                    )
                    caller_info = {
                        "from": caller_from,
                        "to": start_info.get("to") or start_info.get("callee"),
                    }
                    logger.info(
                        "[CALL %s] Telnyx stream start | media_format=%s | tracks=%s",
                        short_call_id,
                        start_info.get("media_format"),
                        start_info.get("tracks"),
                    )

                    transport = TelnyxMediaStreamTransport(
                        websocket=websocket,
                        stream_id=str(stream_id),
                        call_id=short_call_id,
                    )
                    agent = VoiceCallAgent(
                        transport=transport,
                        app_settings=settings,
                        caller_info=caller_info,
                        on_call_complete=on_call_complete,
                        llm_client=llm_client,
                        llm_config=llm_config,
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
                            if not inbound_level_logged:
                                inbound_bytes += len(pcm_bytes)
                                for byte_val in pcm_bytes:
                                    amp = abs(TELNYX_LINEAR_RMS_LUT[byte_val])
                                    if amp > inbound_peak:
                                        inbound_peak = amp
                                if inbound_bytes >= 16000:
                                    inbound_level_logged = True
                                    logger.info(
                                        "[CALL %s] Inbound audio level check | bytes=%d | peak=%.0f/32635",
                                        agent.transport.call_id,
                                        inbound_bytes,
                                        inbound_peak,
                                    )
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
call_history_store = CallHistoryStore(maxlen=CALL_HISTORY_LIMIT)
keepalive_monitor = KeepAliveMonitor(
    target_url=_resolve_keepalive_target(settings.public_url),
    interval_seconds=settings.keepalive_interval_seconds,
    enabled=settings.keepalive_enabled,
)
shared_llm_client: AsyncOpenAI | None = None
shared_llm_config: LLMConfig | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global shared_llm_client, shared_llm_config
    llm_cfg = resolve_llm_config(settings)
    if llm_cfg.api_key:
        try:
            shared_llm_client, shared_llm_config = build_llm_client(settings)
        except Exception as exc:
            logger.warning("Could not initialize shared LLM client at startup: %s", exc)
    logger.info(
        "Starting AI Calling Agent | business=%s | telephony=%s | llm=%s/%s (%s) | "
        "stt=%s | tts=%s | deepgram_key=%s | llm_key=%s | keepalive=%s (%ds)",
        settings.business_name,
        telephony_adapter.provider_name,
        llm_cfg.provider,
        llm_cfg.model,
        llm_cfg.base_url,
        settings.deepgram_stt_model,
        settings.deepgram_tts_model,
        "set" if settings.deepgram_api_key else "MISSING",
        "set" if llm_cfg.api_key else "MISSING",
        "on" if (settings.keepalive_enabled and keepalive_monitor.target_url) else "standby",
        settings.keepalive_interval_seconds,
    )
    keepalive_monitor.start()
    yield
    await keepalive_monitor.stop()
    if shared_llm_client is not None:
        try:
            await shared_llm_client.close()
        except Exception:
            pass
        shared_llm_client = None
        shared_llm_config = None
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
        "dashboard_url": "/dashboard",
        "repo_url": GITHUB_REPO_URL,
        "config_ready": {
            "deepgram_api_key": bool(settings.deepgram_api_key),
            "llm_api_key": bool(llm_cfg.api_key),
            "telnyx_api_key": bool(settings.telnyx_api_key),
            "telnyx_phone_number": bool(settings.telnyx_phone_number),
        },
        "keepalive": {
            "enabled": keepalive_monitor.enabled,
            "active": bool(
                keepalive_monitor.enabled
                and keepalive_monitor.target_url
                and keepalive_monitor._task
                and not keepalive_monitor._task.done()
            ),
            "interval_seconds": keepalive_monitor.interval_seconds,
            "total_pings": keepalive_monitor.total_pings,
        },
    }


@app.get("/api/ping-status")
async def ping_status() -> dict[str, Any]:
    """Return built-in self-ping status and history for the dashboard graph."""
    return keepalive_monitor.snapshot()


@app.post("/api/ping-now")
async def ping_now() -> dict[str, Any]:
    """Trigger an immediate self-ping check against the configured public URL."""
    result = await keepalive_monitor.ping_once(trigger="manual")
    return {"ping": result, **keepalive_monitor.snapshot()}


@app.get("/api/calls")
async def get_calls() -> dict[str, Any]:
    """Return latest completed phone and browser calls (newest first, in-memory)."""
    calls = call_history_store.list_newest_first()
    return {"calls": calls, "total": len(calls), "storage": "in-memory"}


@app.delete("/api/calls")
async def clear_calls() -> dict[str, Any]:
    """Clear the in-memory call history for fresh demos."""
    cleared = call_history_store.clear()
    logger.info("Cleared %d call(s) from in-memory call history", cleared)
    return {"cleared": cleared, "calls": [], "total": 0, "storage": "in-memory"}


@app.get("/api/calls/{call_id}/transcript")
async def download_call_transcript(call_id: str) -> Response:
    """Download a single call's transcript as a clean plain-text file."""
    call = call_history_store.get_by_id(call_id)
    if call is None:
        return PlainTextResponse("Call not found.", status_code=404)

    source_label = "Phone" if call.get("source") == "phone" else "Web Demo"
    lines = [
        f"Call ID:  {call.get('id')}",
        f"Source:   {source_label}",
        f"Caller:   {call.get('caller')}",
        f"Started:  {call.get('started_at')}",
        f"Duration: {call.get('duration_sec', 0)}s",
        "-" * 48,
        "",
    ]
    transcript = call.get("transcript") or []
    if not transcript:
        lines.append("(No transcript messages recorded.)")
    else:
        for entry in transcript:
            speaker = "Caller" if entry.get("role") == "caller" else "AI"
            lines.append(f"[{entry.get('time', '--:--:--')}] {speaker}: {entry.get('text', '')}")

    safe_id = "".join(ch for ch in call_id if ch.isalnum() or ch in ("-", "_")) or "call"
    return PlainTextResponse(
        "\n".join(lines) + "\n",
        headers={"Content-Disposition": f'attachment; filename="call-{safe_id}.txt"'},
    )


@app.get("/dashboard")
async def dashboard_page() -> FileResponse:
    """Serve the dedicated Call History & Transcript Dashboard."""
    return FileResponse(
        DASHBOARD_HTML_PATH,
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    """Silence browser favicon 404 log noise."""
    return Response(status_code=204)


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

    if call_sid and caller_from:
        call_history_store.remember_caller(call_sid, caller_from)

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
    await telephony_adapter.handle_media_stream(
        websocket,
        on_call_complete=call_history_store.add,
        llm_client=shared_llm_client,
        llm_config=shared_llm_config,
    )


@app.websocket("/web-stream")
async def web_stream(websocket: WebSocket) -> None:
    """Browser demo WebSocket endpoint connected to the exact same AI voice pipeline."""
    await websocket.accept()
    call_id = f"web-{uuid.uuid4().hex[:6]}"
    transport = BrowserWebSocketTransport(websocket=websocket, call_id=call_id)
    agent = VoiceCallAgent(
        transport=transport,
        app_settings=settings,
        on_call_complete=call_history_store.add,
        llm_client=shared_llm_client,
        llm_config=shared_llm_config,
    )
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
