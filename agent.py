"""Real-time inbound AI voice pipeline: Deepgram Nova-3 STT -> LLM -> Deepgram Aura TTS.

Both telephony streams (Telnyx PCMU 8kHz) and the browser demo (PCM linear16)
plug into the exact same VoiceCallAgent through the CallTransport interface.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlencode

import websockets
from openai import AsyncOpenAI
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from config import LLMConfig, Settings, build_llm_client

logger = logging.getLogger("calling_agent")

MAX_HISTORY_MESSAGES = 24
STT_KEEPALIVE_INTERVAL_SEC = 8.0
STT_IDLE_THRESHOLD_SEC = 4.5
TTS_CLEAR_WAIT_TIMEOUT_SEC = 0.35

_MARKDOWN_CLEAN_RE = re.compile(r"[*_`#~]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?;\n]+(?:\s+|$)|:\s+)")
_COMMA_BOUNDARY_RE = re.compile(r"(,\s+)")


@dataclass(frozen=True)
class AudioFormat:
    encoding: str  # "mulaw" | "linear16"
    sample_rate: int
    channels: int = 1

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self.encoding == "linear16" else 1

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.bytes_per_sample


class CallTransport(ABC):
    """Provider-agnostic bidirectional audio transport for one live call."""

    call_id: str
    source: str
    input_format: AudioFormat
    output_format: AudioFormat

    @abstractmethod
    async def send_audio(self, chunk: bytes) -> None:
        """Send raw encoded audio matching output_format to the caller."""

    @abstractmethod
    async def clear_audio(self) -> None:
        """Immediately halt and discard buffered outbound playback (barge-in)."""

    async def send_mark(self, name: str) -> None:
        """Optional playback marker echoed back when audio finishes playing."""

    async def emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Optional structured event hook (used by the browser live demo UI)."""

    async def close(self) -> None:
        """Close the underlying transport if needed."""


def _clean_for_speech(text: str) -> str:
    cleaned = _MARKDOWN_CLEAN_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _is_meaningful_barge_in(transcript: str) -> bool:
    """Ignore single-char cough/click artifacts while staying responsive to words."""
    words = _ALNUM_RE.findall(transcript)
    if not words:
        return False
    total_chars = sum(len(w) for w in words)
    return total_chars >= 2


def _pop_speakable_chunk(
    buffer: str, *, flush_all: bool = False, is_first_chunk: bool = False
) -> tuple[str, str]:
    """Slice natural sentence/clause chunks from streamed LLM text for low-latency TTS."""
    if not buffer:
        return "", ""

    if flush_all:
        return buffer.strip(), ""

    match = _SENTENCE_BOUNDARY_RE.search(buffer)
    if match:
        split_at = match.end()
        return buffer[:split_at].strip(), buffer[split_at:]

    # Flush the very first phrase quickly so the caller doesn't sit in silence.
    if is_first_chunk:
        if len(buffer) >= 12:
            comma_match = _COMMA_BOUNDARY_RE.search(buffer)
            if comma_match:
                split_at = comma_match.end()
                return buffer[:split_at].strip(), buffer[split_at:]
        if len(buffer) >= 34:
            last_space = buffer.rfind(" ")
            if last_space >= 12:
                return buffer[:last_space].strip(), buffer[last_space + 1 :]
        return "", buffer

    if len(buffer) >= 36:
        comma_match = _COMMA_BOUNDARY_RE.search(buffer)
        if comma_match:
            split_at = comma_match.end()
            return buffer[:split_at].strip(), buffer[split_at:]

    if len(buffer) >= 80:
        last_space = buffer.rfind(" ")
        if last_space > 20:
            return buffer[:last_space].strip(), buffer[last_space + 1 :]

    return "", buffer


class VoiceCallAgent:
    """Manages one bidirectional AI phone or browser call end-to-end."""

    def __init__(
        self,
        transport: CallTransport,
        app_settings: Settings,
        caller_info: dict[str, Any] | None = None,
        on_call_complete: Callable[[dict[str, Any]], None] | None = None,
        llm_client: AsyncOpenAI | None = None,
        llm_config: LLMConfig | None = None,
    ) -> None:
        self.transport = transport
        self.settings = app_settings
        self.caller_info = caller_info or {}
        self._on_call_complete = on_call_complete

        self._llm_client: AsyncOpenAI | None = llm_client
        self._llm_config: LLMConfig | None = llm_config
        self._owns_llm_client = llm_client is None

        self._stt_ws: ClientConnection | None = None
        self._tts_ws: ClientConnection | None = None
        self._tts_lock = asyncio.Lock()

        self._tasks: list[asyncio.Task[Any]] = []
        self._tts_reader_task: asyncio.Task[Any] | None = None
        self._response_task: asyncio.Task[Any] | None = None

        self._closed = False
        self._started_at = 0.0
        self._started_at_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._last_audio_sent_at = 0.0
        self._turn_count = 0

        system_content = app_settings.system_prompt
        caller_from = self.caller_info.get("from") or self.caller_info.get("caller")
        if caller_from:
            system_content = (
                f"{system_content}\nCurrent caller phone number (Caller ID): {caller_from}. "
                "If they say 'this same number', use it without asking again."
            )

        self._transcript_buffer: list[str] = []
        self._transcript_log: list[dict[str, str]] = []
        self._history: list[dict[str, str]] = [
            {"role": "system", "content": system_content}
        ]

        # Response / barge-in state
        self._response_epoch = 0
        self._tts_active_epoch = 0
        self._is_speaking = False
        self._playback_end_estimate = 0.0
        self._drop_tts_audio = False
        self._tts_cleared_event = asyncio.Event()
        self._tts_cleared_event.set()
        self._pcm_carry = b""
        self._current_ai_text = ""
        self._turn_started_at = 0.0
        self._tts_first_audio_logged = False

    def _log(self, level: int, message: str, *args: Any, **kwargs: Any) -> None:
        logger.log(
            level,
            "[CALL %s] " + message,
            self.transport.call_id,
            *args,
            **kwargs,
        )

    def _record_transcript(self, role: str, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self._transcript_log.append(
            {
                "role": role,
                "text": clean,
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            }
        )

    def _build_call_record(self, duration_sec: float) -> dict[str, Any]:
        source = "web" if self.transport.source == "browser" else "phone"
        if source == "web":
            caller = "Browser Demo"
        else:
            caller = str(
                self.caller_info.get("from")
                or self.caller_info.get("caller")
                or "Unknown Caller"
            )
        return {
            "id": uuid.uuid4().hex[:8],
            "source": source,
            "caller": caller,
            "started_at": self._started_at_iso,
            "duration_sec": int(round(duration_sec)),
            "transcript": list(self._transcript_log),
        }

    async def start(self) -> None:
        """Connect STT, TTS, and LLM client, then greet the caller."""
        self._started_at = time.monotonic()
        self._started_at_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._last_audio_sent_at = self._started_at

        meta = f"source={self.transport.source}"
        if self.caller_info.get("from"):
            meta += f" from={self.caller_info['from']}"
        if self.caller_info.get("to"):
            meta += f" to={self.caller_info['to']}"
        self._log(logging.INFO, "Call started (%s)", meta)

        if not self.settings.deepgram_api_key:
            err = "Missing DEEPGRAM_API_KEY in environment."
            self._log(logging.ERROR, "%s", err)
            await self.transport.emit_event("error", {"message": err})
            raise RuntimeError(err)

        if self._llm_client is None or self._llm_config is None:
            try:
                self._llm_client, self._llm_config = build_llm_client(self.settings)
                self._owns_llm_client = True
            except Exception as exc:
                self._log(logging.ERROR, "LLM configuration error: %s", exc)
                await self.transport.emit_event("error", {"message": str(exc)})
                raise

        self._log(
            logging.INFO,
            "Pipeline ready (stt=%s %s@%dHz, llm=%s/%s, tts=%s %s@%dHz)",
            self.settings.deepgram_stt_model,
            self.transport.input_format.encoding,
            self.transport.input_format.sample_rate,
            self._llm_config.provider,
            self._llm_config.model,
            self.settings.deepgram_tts_model,
            self.transport.output_format.encoding,
            self.transport.output_format.sample_rate,
        )

        try:
            # Connect STT and TTS in parallel to shave ~400-800ms off call answer latency.
            await asyncio.gather(self._connect_stt(), self._connect_tts())
        except Exception as exc:
            self._log(logging.ERROR, "Deepgram connection failed: %s", exc)
            await self.transport.emit_event(
                "error",
                {"message": f"Deepgram connection failed: {exc}"},
            )
            await self.close(reason="deepgram_connect_error")
            raise

        self._tasks.append(asyncio.create_task(self._stt_reader_loop(), name="stt-reader"))
        self._tasks.append(
            asyncio.create_task(self._stt_keepalive_loop(), name="stt-keepalive")
        )

        await self.transport.emit_event("status", {"status": "listening"})

        if self.settings.greeting_message.strip():
            await self._start_greeting(self.settings.greeting_message.strip())

        # Warm the LLM TCP/TLS connection during the greeting so Turn 1 stays ~1s instead of ~6s.
        self._tasks.append(asyncio.create_task(self._warm_llm_connection(), name="llm-warmup"))

    async def _warm_llm_connection(self) -> None:
        if self._closed or self._llm_client is None or self._llm_config is None:
            return
        started = time.monotonic()
        try:
            await self._llm_client.chat.completions.create(
                model=self._llm_config.model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                temperature=0.0,
            )
            self._log(logging.INFO, "LLM connection warmed in %.2fs", time.monotonic() - started)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._log(logging.DEBUG, "LLM warmup skipped: %s", exc)

    # -------------------------------------------------------------------------
    # Deepgram Connections
    # -------------------------------------------------------------------------

    def _deepgram_headers(self) -> dict[str, str]:
        return {"Authorization": f"Token {self.settings.deepgram_api_key}"}

    async def _connect_stt(self) -> None:
        query_pairs: list[tuple[str, str]] = [
            ("model", self.settings.deepgram_stt_model),
            ("language", self.settings.deepgram_stt_language),
            ("encoding", self.transport.input_format.encoding),
            ("sample_rate", str(self.transport.input_format.sample_rate)),
            ("channels", str(self.transport.input_format.channels)),
            ("interim_results", "true"),
            ("punctuate", "true"),
            ("smart_format", "true"),
            ("endpointing", str(self.settings.deepgram_endpointing_ms)),
            ("utterance_end_ms", str(self.settings.deepgram_utterance_end_ms)),
            ("vad_events", "true"),
        ]
        # Deepgram Nova-3 accepts repeated keyterm= parameters (never comma-separated).
        if self.settings.deepgram_stt_model.startswith("nova-3"):
            for term in self.settings.deepgram_keyterms:
                query_pairs.append(("keyterm", term))
        url = f"wss://api.deepgram.com/v1/listen?{urlencode(query_pairs)}"
        self._stt_ws = await websockets.connect(
            url,
            additional_headers=self._deepgram_headers(),
            ping_interval=20,
            ping_timeout=20,
            open_timeout=15,
            max_size=2 * 1024 * 1024,
        )

    async def _connect_tts(self) -> None:
        params = {
            "model": self.settings.deepgram_tts_model,
            "encoding": self.transport.output_format.encoding,
            "sample_rate": str(self.transport.output_format.sample_rate),
        }
        url = f"wss://api.deepgram.com/v1/speak?{urlencode(params)}"
        ws = await websockets.connect(
            url,
            additional_headers=self._deepgram_headers(),
            ping_interval=20,
            ping_timeout=20,
            open_timeout=15,
            max_size=4 * 1024 * 1024,
        )
        self._tts_ws = ws
        self._pcm_carry = b""
        self._tts_cleared_event.set()
        self._drop_tts_audio = False
        self._tts_reader_task = asyncio.create_task(
            self._tts_reader_loop(ws), name="tts-reader"
        )

    async def _ensure_tts_connected(self) -> bool:
        if self._closed:
            return False
        async with self._tts_lock:
            if self._tts_ws is not None and self._tts_ws.close_code is None:
                return True
            try:
                await self._connect_tts()
                return True
            except Exception as exc:
                self._log(logging.ERROR, "Failed to reconnect Deepgram TTS: %s", exc)
                return False

    async def _reconnect_tts(self) -> bool:
        async with self._tts_lock:
            old_ws = self._tts_ws
            old_task = self._tts_reader_task
            self._tts_ws = None
            self._tts_reader_task = None
            if old_task and not old_task.done():
                old_task.cancel()
            if old_ws is not None:
                try:
                    await asyncio.wait_for(old_ws.close(), timeout=1.0)
                except Exception:
                    pass
            if self._closed:
                return False
            try:
                await self._connect_tts()
                return True
            except Exception as exc:
                self._log(logging.ERROR, "TTS reconnect error: %s", exc)
                return False

    # -------------------------------------------------------------------------
    # Inbound Audio & Playback Markers
    # -------------------------------------------------------------------------

    async def push_audio(self, chunk: bytes) -> None:
        """Forward caller audio directly into Deepgram Nova-3 STT."""
        if self._closed or not chunk or self._stt_ws is None:
            return
        if self._stt_ws.close_code is not None:
            return
        try:
            await self._stt_ws.send(chunk)
            self._last_audio_sent_at = time.monotonic()
        except ConnectionClosed:
            pass
        except Exception as exc:
            self._log(logging.ERROR, "Error sending audio to Deepgram STT: %s", exc)

    def on_mark(self, name: str) -> None:
        """Called when the transport finishes playing audio up to a marker."""
        if name == f"turn-{self._response_epoch}":
            self._is_speaking = False
            self._playback_end_estimate = 0.0
            if not self._closed:
                asyncio.create_task(
                    self.transport.emit_event("status", {"status": "listening"})
                )

    def _is_currently_speaking(self) -> bool:
        if not self._is_speaking:
            return False
        if self._playback_end_estimate and time.monotonic() > self._playback_end_estimate + 0.35:
            self._is_speaking = False
            return False
        return True

    # -------------------------------------------------------------------------
    # Deepgram STT Reader & KeepAlive
    # -------------------------------------------------------------------------

    async def _stt_keepalive_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(STT_KEEPALIVE_INTERVAL_SEC)
                if self._stt_ws is None or self._stt_ws.close_code is not None:
                    break
                idle_for = time.monotonic() - self._last_audio_sent_at
                if idle_for >= STT_IDLE_THRESHOLD_SEC:
                    try:
                        await self._stt_ws.send(json.dumps({"type": "KeepAlive"}))
                    except ConnectionClosed:
                        break
        except asyncio.CancelledError:
            pass

    async def _stt_reader_loop(self) -> None:
        assert self._stt_ws is not None
        try:
            async for raw in self._stt_ws:
                if self._closed:
                    break
                if not isinstance(raw, str):
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self._handle_stt_message(data)
        except ConnectionClosed as exc:
            if not self._closed:
                self._log(logging.INFO, "Deepgram STT stream closed (code=%s)", exc.code)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._log(logging.ERROR, "Deepgram STT loop error: %s", exc)
            await self.transport.emit_event("error", {"message": f"STT error: {exc}"})

    async def _handle_stt_message(self, data: dict[str, Any]) -> None:
        msg_type = data.get("type", "")

        if msg_type == "Results":
            alternatives = data.get("channel", {}).get("alternatives", [])
            transcript = (alternatives[0].get("transcript", "") if alternatives else "").strip()
            is_final = bool(data.get("is_final", False))
            speech_final = bool(data.get("speech_final", False))

            if transcript:
                # Barge-in as soon as a real word is heard while AI is speaking/thinking.
                if (
                    self._is_currently_speaking()
                    or (self._response_task is not None and not self._response_task.done())
                ) and _is_meaningful_barge_in(transcript):
                    # Ignore echo-like single clicks within the first 300ms of call connect.
                    if time.monotonic() - self._started_at > 0.3:
                        await self._interrupt()

                if is_final:
                    self._transcript_buffer.append(transcript)
                    combined = " ".join(self._transcript_buffer).strip()
                    await self.transport.emit_event(
                        "transcript_interim", {"text": combined}
                    )
                else:
                    preview = " ".join([*self._transcript_buffer, transcript]).strip()
                    await self.transport.emit_event(
                        "transcript_interim", {"text": preview}
                    )

            if speech_final and self._transcript_buffer:
                await self._flush_user_turn()

        elif msg_type == "UtteranceEnd":
            if self._transcript_buffer:
                await self._flush_user_turn()

        elif msg_type == "SpeechStarted":
            # Meaningful words from interim STT trigger barge-in with fewer false alarms.
            return

        elif msg_type == "Error":
            err = data.get("description") or data.get("message") or str(data)
            self._log(logging.ERROR, "Deepgram STT error message: %s", err)
            await self.transport.emit_event("error", {"message": f"STT: {err}"})

    async def _flush_user_turn(self) -> None:
        user_text = _WHITESPACE_RE.sub(" ", " ".join(self._transcript_buffer)).strip()
        self._transcript_buffer.clear()
        if not user_text:
            return
        self._turn_count += 1
        self._record_transcript("caller", user_text)
        self._log(logging.INFO, "Caller: %s", user_text)
        await self.transport.emit_event(
            "transcript_final", {"role": "user", "text": user_text}
        )
        await self._start_response_turn(user_text)

    # -------------------------------------------------------------------------
    # Deepgram Aura TTS Reader & Helpers
    # -------------------------------------------------------------------------

    async def _tts_reader_loop(self, ws: ClientConnection) -> None:
        try:
            async for message in ws:
                if self._closed:
                    break
                if isinstance(message, (bytes, bytearray)):
                    if self._drop_tts_audio or self._tts_active_epoch != self._response_epoch:
                        continue
                    audio = bytes(message)
                    if self.transport.output_format.encoding == "linear16":
                        if self._pcm_carry:
                            audio = self._pcm_carry + audio
                            self._pcm_carry = b""
                        if len(audio) % 2 == 1:
                            self._pcm_carry = audio[-1:]
                            audio = audio[:-1]
                    if not audio:
                        continue

                    duration = len(audio) / self.transport.output_format.bytes_per_second
                    now = time.monotonic()
                    if not self._tts_first_audio_logged and self._turn_started_at:
                        self._tts_first_audio_logged = True
                        self._log(
                            logging.INFO,
                            "TTS first audio in %.2fs",
                            now - self._turn_started_at,
                        )
                    self._playback_end_estimate = (
                        max(self._playback_end_estimate, now) + duration
                    )
                    self._is_speaking = True
                    await self.transport.send_audio(audio)
                else:
                    try:
                        evt = json.loads(message)
                    except json.JSONDecodeError:
                        continue
                    evt_type = evt.get("type", "")
                    if evt_type == "Cleared":
                        self._pcm_carry = b""
                        self._drop_tts_audio = False
                        self._tts_cleared_event.set()
                    elif evt_type == "Flushed":
                        epoch = self._tts_active_epoch
                        if epoch == self._response_epoch and not self._drop_tts_audio:
                            await self.transport.send_mark(f"turn-{epoch}")
                    elif evt_type == "Warning":
                        self._log(
                            logging.WARNING,
                            "Deepgram TTS warning: %s",
                            evt.get("description", evt),
                        )
                    elif evt_type == "Error":
                        self._log(
                            logging.ERROR,
                            "Deepgram TTS error: %s",
                            evt.get("description", evt),
                        )
                        await self.transport.emit_event(
                            "error",
                            {"message": f"TTS: {evt.get('description', evt)}"},
                        )
        except ConnectionClosed as exc:
            if not self._closed and ws is self._tts_ws:
                self._log(logging.INFO, "Deepgram TTS stream closed (code=%s)", exc.code)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed and ws is self._tts_ws:
                self._log(logging.ERROR, "Deepgram TTS loop error: %s", exc)

    async def _tts_send_json(self, payload: dict[str, Any]) -> bool:
        if self._closed or self._tts_ws is None or self._tts_ws.close_code is not None:
            return False
        try:
            await self._tts_ws.send(json.dumps(payload))
            return True
        except ConnectionClosed:
            return False
        except Exception as exc:
            self._log(logging.ERROR, "Failed sending TTS control frame: %s", exc)
            return False

    async def _wait_for_tts_clear(self) -> None:
        if self._tts_cleared_event.is_set() and not self._drop_tts_audio:
            return
        try:
            await asyncio.wait_for(
                self._tts_cleared_event.wait(), timeout=TTS_CLEAR_WAIT_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            self._log(logging.WARNING, "TTS Clear ack timed out; reconnecting TTS socket.")
            await self._reconnect_tts()

    # -------------------------------------------------------------------------
    # Greeting, LLM Streaming & Barge-In
    # -------------------------------------------------------------------------

    async def _interrupt(self) -> None:
        """Stop active LLM generation and flush caller playback immediately."""
        had_ai_output = bool(self._current_ai_text.strip())
        interrupted_epoch = self._response_epoch
        partial_text = self._current_ai_text.strip()

        self._response_epoch += 1
        self._is_speaking = False
        self._playback_end_estimate = 0.0
        self._drop_tts_audio = True
        self._current_ai_text = ""

        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except (asyncio.CancelledError, Exception):
                pass
        self._response_task = None

        self._tts_cleared_event.clear()
        sent_clear = await self._tts_send_json({"type": "Clear"})
        if not sent_clear:
            self._tts_cleared_event.set()
            self._drop_tts_audio = False

        await self.transport.clear_audio()
        self._log(logging.INFO, "Caller interrupted AI playback (barge-in)")

        if had_ai_output:
            await self.transport.emit_event(
                "ai_final",
                {
                    "turn": interrupted_epoch,
                    "text": partial_text,
                    "interrupted": True,
                },
            )
        await self.transport.emit_event("status", {"status": "listening"})

    async def _start_greeting(self, greeting: str) -> None:
        self._response_epoch += 1
        epoch = self._response_epoch
        self._response_task = asyncio.create_task(
            self._speak_static_turn(epoch, greeting), name=f"greeting-{epoch}"
        )

    async def _speak_static_turn(self, epoch: int, text: str) -> None:
        try:
            await self._wait_for_tts_clear()
            if self._closed or epoch != self._response_epoch:
                return
            if not await self._ensure_tts_connected():
                return

            clean = _clean_for_speech(text)
            if not clean:
                return

            self._tts_active_epoch = epoch
            self._drop_tts_audio = False
            self._current_ai_text = clean
            self._history.append({"role": "assistant", "content": clean})
            self._trim_history()
            self._record_transcript("ai", clean)

            self._log(logging.INFO, "AI: %s", clean)
            await self.transport.emit_event("status", {"status": "speaking"})
            await self.transport.emit_event(
                "ai_final", {"turn": epoch, "text": clean, "interrupted": False}
            )

            await self._tts_send_json({"type": "Speak", "text": clean})
            await self._tts_send_json({"type": "Flush"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log(logging.ERROR, "Error speaking greeting: %s", exc)
        finally:
            if epoch == self._response_epoch:
                self._current_ai_text = ""

    async def _start_response_turn(self, user_text: str) -> None:
        if self._response_task and not self._response_task.done():
            await self._interrupt()

        self._history.append({"role": "user", "content": user_text})
        self._trim_history()

        self._response_epoch += 1
        epoch = self._response_epoch
        self._response_task = asyncio.create_task(
            self._run_response_turn(epoch), name=f"llm-turn-{epoch}"
        )

    async def _run_response_turn(self, epoch: int) -> None:
        assert self._llm_client is not None and self._llm_config is not None

        spoken_parts: list[str] = []
        tts_buffer = ""
        history_recorded = False
        first_token_logged = False
        first_chunk_sent = False
        turn_started = time.monotonic()
        self._turn_started_at = turn_started
        self._tts_first_audio_logged = False

        try:
            await self.transport.emit_event("status", {"status": "thinking"})
            await self._wait_for_tts_clear()
            if self._closed or epoch != self._response_epoch:
                return
            if not await self._ensure_tts_connected():
                await self.transport.emit_event(
                    "error", {"message": "Deepgram TTS is unavailable."}
                )
                return

            self._tts_active_epoch = epoch
            self._drop_tts_audio = False
            self._current_ai_text = ""

            stream = await self._llm_client.chat.completions.create(
                model=self._llm_config.model,
                messages=self._history,  # type: ignore[arg-type]
                stream=True,
                temperature=0.4,
                max_tokens=140,
            )

            async for chunk in stream:
                if self._closed or epoch != self._response_epoch:
                    break
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if not delta:
                    continue

                if not first_token_logged:
                    first_token_logged = True
                    self._log(
                        logging.INFO,
                        "LLM first token in %.2fs",
                        time.monotonic() - turn_started,
                    )
                    await self.transport.emit_event("status", {"status": "speaking"})

                spoken_parts.append(delta)
                self._current_ai_text = _clean_for_speech("".join(spoken_parts))
                await self.transport.emit_event(
                    "ai_delta", {"turn": epoch, "text": self._current_ai_text}
                )

                tts_buffer += delta
                to_speak, tts_buffer = _pop_speakable_chunk(
                    tts_buffer, flush_all=False, is_first_chunk=not first_chunk_sent
                )
                if to_speak:
                    clean_chunk = _clean_for_speech(to_speak)
                    if clean_chunk:
                        sent = await self._tts_send_json(
                            {"type": "Speak", "text": clean_chunk}
                        )
                        if not sent and await self._reconnect_tts():
                            if self._closed or epoch != self._response_epoch:
                                return
                            self._tts_active_epoch = epoch
                            await self._tts_send_json(
                                {"type": "Speak", "text": clean_chunk}
                            )
                        first_chunk_sent = True

            if self._closed or epoch != self._response_epoch:
                return

            remainder, _ = _pop_speakable_chunk(tts_buffer, flush_all=True)
            if remainder:
                clean_rem = _clean_for_speech(remainder)
                if clean_rem:
                    await self._tts_send_json({"type": "Speak", "text": clean_rem})

            await self._tts_send_json({"type": "Flush"})

            final_reply = _clean_for_speech("".join(spoken_parts))
            if final_reply:
                self._history.append({"role": "assistant", "content": final_reply})
                self._trim_history()
                self._record_transcript("ai", final_reply)
                history_recorded = True
                self._log(logging.INFO, "AI: %s", final_reply)
                await self.transport.emit_event(
                    "ai_final",
                    {"turn": epoch, "text": final_reply, "interrupted": False},
                )
            else:
                await self.transport.emit_event("status", {"status": "listening"})

        except asyncio.CancelledError:
            partial = _clean_for_speech("".join(spoken_parts))
            if partial and not history_recorded:
                self._history.append({"role": "assistant", "content": f"{partial}..."})
                self._trim_history()
                self._record_transcript("ai", f"{partial}...")
            raise
        except Exception as exc:
            self._log(logging.ERROR, "LLM/TTS turn failed: %s", exc)
            await self.transport.emit_event(
                "error", {"message": f"LLM error: {exc}"}
            )
            await self.transport.emit_event("status", {"status": "listening"})
        finally:
            if epoch == self._response_epoch:
                self._current_ai_text = ""

    def _trim_history(self) -> None:
        if len(self._history) <= MAX_HISTORY_MESSAGES + 1:
            return
        self._history = [
            self._history[0],
            *self._history[-MAX_HISTORY_MESSAGES:],
        ]

    # -------------------------------------------------------------------------
    # Shutdown
    # -------------------------------------------------------------------------

    async def close(self, reason: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True

        if self._response_task and not self._response_task.done():
            self._response_task.cancel()

        for task in [*self._tasks, self._tts_reader_task]:
            if task and not task.done():
                task.cancel()

        if self._stt_ws is not None:
            try:
                if self._stt_ws.close_code is None:
                    await asyncio.wait_for(
                        self._stt_ws.send(json.dumps({"type": "CloseStream"})),
                        timeout=1.0,
                    )
                await asyncio.wait_for(self._stt_ws.close(), timeout=1.0)
            except Exception:
                pass
            self._stt_ws = None

        if self._tts_ws is not None:
            try:
                if self._tts_ws.close_code is None:
                    await asyncio.wait_for(
                        self._tts_ws.send(json.dumps({"type": "Close"})),
                        timeout=1.0,
                    )
                await asyncio.wait_for(self._tts_ws.close(), timeout=1.0)
            except Exception:
                pass
            self._tts_ws = None

        if self._llm_client is not None:
            if self._owns_llm_client:
                try:
                    await self._llm_client.close()
                except Exception:
                    pass
            self._llm_client = None

        try:
            await self.transport.close()
        except Exception:
            pass

        if self._transcript_buffer:
            leftover = _WHITESPACE_RE.sub(" ", " ".join(self._transcript_buffer)).strip()
            self._transcript_buffer.clear()
            if leftover:
                self._record_transcript("caller", leftover)

        duration = time.monotonic() - self._started_at if self._started_at else 0.0
        if self._on_call_complete is not None:
            try:
                self._on_call_complete(self._build_call_record(duration))
            except Exception as exc:
                self._log(logging.WARNING, "Failed saving call history record: %s", exc)

        self._log(
            logging.INFO,
            "Call ended (reason=%s, duration=%.1fs, caller_turns=%d)",
            reason,
            duration,
            self._turn_count,
        )
