"""FastAPI server orchestrating the real-time AssemblyAI language-learning voice agent.

Pipeline (single ASSEMBLYAI_API_KEY):
  Browser Mic / Sample PCM (16kHz pcm_s16le)
    -> AssemblyAI STT-3.7 Realtime Agent (WS v3, US/EU)
    -> AssemblyAI LLM Gateway (streaming SSE + [KEYTERMS] extraction)
    -> Dynamic UpdateConfiguration (keyterms_prompt + agent_context back to STT)
    -> AssemblyAI-TTS-1 (WS v1, 24kHz pcm_s16le + WordBoundaries + Cancel barge-in)
    -> Browser WebAudio Player + Synchronized Karaoke Highlighting + Telemetry HUD
"""

from __future__ import annotations

import asyncio
import json
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    AVAILABLE_LLM_MODELS,
    STT_PRICING_USD_PER_HOUR,
    SUPPORTED_LANGUAGES,
    Region,
    load_settings,
)
from app.llm_client import AssemblyAILLMClient
from app.stt_client import AssemblyAISTTClient
from app.telemetry import SessionTelemetry, TurnMetrics
from app.tts_client import AssemblyAITTSClient

STATIC_DIR = Path(__file__).resolve().parent / "static"
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "eval" / "fixtures"
EVAL_REPORT_PATH = Path(__file__).resolve().parent.parent / "eval" / "latest_report.json"

settings = load_settings()
llm_client: AssemblyAILLMClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global llm_client
    llm_client = AssemblyAILLMClient(settings)
    try:
        yield
    finally:
        if llm_client:
            await llm_client.close()


app = FastAPI(
    title="AssemblyAI Language Tutor Voice Agent POC",
    version="0.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "api_key_configured": bool(settings.api_key),
            "default_region": settings.region,
            "default_stt_model": settings.stt_model,
            "default_llm_model": settings.llm_model,
            "tts_voice_id": settings.tts_voice_id,
        }
    )


@app.get("/api/config")
async def get_config() -> JSONResponse:
    fixtures: list[dict[str, Any]] = []
    manifest_path = FIXTURES_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            fixtures = [
                {
                    "id": item["id"],
                    "label": item["label"],
                    "category": item["category"],
                    "language": item["language"],
                    "reference_text": item["reference_text"],
                    "keyterms": item.get("keyterms", []),
                }
                for item in manifest.get("cases", [])
                if (FIXTURES_DIR / item["file"]).exists()
            ]
        except Exception:
            fixtures = []

    latest_eval = None
    if EVAL_REPORT_PATH.exists():
        try:
            latest_eval = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            latest_eval = None

    return JSONResponse(
        {
            "api_key_configured": bool(settings.api_key),
            "default_region": settings.region,
            "default_stt_model": settings.stt_model,
            "stt_models": list(STT_PRICING_USD_PER_HOUR.keys()),
            "default_llm_model": settings.llm_model,
            "llm_models": AVAILABLE_LLM_MODELS,
            "languages": SUPPORTED_LANGUAGES,
            "tts_voice_id": settings.tts_voice_id,
            "tts_sample_rate": settings.tts_sample_rate,
            "stt_sample_rate": settings.stt_sample_rate,
            "idle_timeout_seconds": settings.idle_timeout_seconds,
            "fixtures": fixtures,
            "latest_eval": latest_eval,
        }
    )


class VoiceAgentSession:
    """Manages one full-duplex learner session across Browser WS, STT WS, LLM Gateway, and TTS WS."""

    def __init__(self, browser_ws: WebSocket) -> None:
        self.browser_ws = browser_ws
        self.stt: AssemblyAISTTClient | None = None
        self.tts: AssemblyAITTSClient | None = None
        self.telemetry: SessionTelemetry | None = None

        self.region: Region = settings.region
        self.target_language: str = "Spanish"
        self.stt_model: str = settings.stt_model
        self.llm_model: str = settings.llm_model
        self.keyterms_enabled: bool = True
        self.active_keyterms: list[str] = []
        self.history: list[dict[str, str]] = []

        self._send_lock = asyncio.Lock()
        self._active_reply_task: asyncio.Task[None] | None = None
        self._fixture_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._telemetry_task: asyncio.Task[None] | None = None

        self._running: bool = False
        self._last_activity: float = time.monotonic()
        self._processed_turn_orders: set[int] = set()
        self._last_partial_text: str = ""
        self._last_partial_change_at: float | None = None

        # Per-turn timing correlation between LLM->TTS and incoming TTS Audio frames
        self._turn_counter: int = 0
        self._current_turn_id: int = 0
        self._t_turn_final: float | None = None
        self._t_tts_first_send: float | None = None
        self._t_tts_first_audio: float | None = None
        self._current_metrics: TurnMetrics | None = None
        self._is_agent_speaking: bool = False

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            try:
                await self.browser_ws.send_json(payload)
            except Exception:
                pass

    async def start(self, config: dict[str, Any]) -> None:
        if not settings.api_key:
            await self.send_json(
                {"type": "error", "message": "ASSEMBLYAI_API_KEY is not set in poc/.env."}
            )
            return

        # Clean up any prior session before starting a fresh one
        await self.stop(reason="restart")

        region_raw = str(config.get("region", settings.region)).lower()
        self.region = "us" if region_raw == "us" else "eu"
        self.target_language = str(config.get("target_language", "Spanish"))
        self.stt_model = str(config.get("stt_model", settings.stt_model))
        self.llm_model = str(config.get("llm_model", settings.llm_model))
        self.keyterms_enabled = bool(config.get("keyterms_enabled", True))
        min_silence = int(config.get("min_turn_silence", 550))
        max_silence = int(config.get("max_turn_silence", 1600))

        self.active_keyterms = list(config.get("initial_keyterms", []))
        self.history = []
        self._processed_turn_orders.clear()
        self._turn_counter = 0
        self._last_activity = time.monotonic()
        self.telemetry = SessionTelemetry(stt_model=self.stt_model)

        self.stt = AssemblyAISTTClient(
            settings,
            region=self.region,
            speech_model=self.stt_model,
            min_turn_silence=min_silence,
            max_turn_silence=max_silence,
            keyterms_prompt=self.active_keyterms if self.keyterms_enabled else [],
            on_event=self._on_stt_event,
            on_wire=self._on_wire_event,
        )
        self.tts = AssemblyAITTSClient(
            settings,
            region=self.region,
            voice_id=settings.tts_voice_id,
            on_event=self._on_tts_event,
            on_wire=self._on_wire_event,
        )

        stt_begin, tts_begin = await asyncio.gather(self.stt.connect(), self.tts.connect())
        self._running = True
        self._idle_task = asyncio.create_task(self._idle_watchdog())
        self._telemetry_task = asyncio.create_task(self._telemetry_heartbeat())

        await self.send_json(
            {
                "type": "session_ready",
                "region": self.region,
                "target_language": self.target_language,
                "stt_model": self.stt_model,
                "llm_model": self.llm_model,
                "keyterms_enabled": self.keyterms_enabled,
                "active_keyterms": self.active_keyterms,
                "stt_session_id": stt_begin.get("id"),
                "tts_session_id": tts_begin.get("id"),
                "stt_endpoint": self.settings_endpoint_summary(),
            }
        )
        await self._emit_telemetry()

    def settings_endpoint_summary(self) -> dict[str, str]:
        return {
            "stt": settings.stt_ws_base(self.region),
            "tts": settings.tts_ws_base(self.region),
            "llm": settings.llm_base_url,
        }

    async def handle_audio(self, pcm_bytes: bytes) -> None:
        self._last_activity = time.monotonic()
        if self.stt and self._running:
            await self.stt.send_audio(pcm_bytes)

    async def toggle_keyterms(self, enabled: bool) -> None:
        self._last_activity = time.monotonic()
        self.keyterms_enabled = enabled
        applied = self.active_keyterms if enabled else []
        if self.stt and self._running:
            await self.stt.update_configuration(keyterms_prompt=applied)
        await self.send_json(
            {
                "type": "keyterms_updated",
                "enabled": self.keyterms_enabled,
                "keyterms": applied,
                "stored_keyterms": self.active_keyterms,
            }
        )

    async def inject_keyterms(self, terms: list[str]) -> None:
        self._last_activity = time.monotonic()
        cleaned = [t.strip() for t in terms if t.strip()]
        self.active_keyterms = list(dict.fromkeys(cleaned + self.active_keyterms))[:20]
        applied = self.active_keyterms if self.keyterms_enabled else []
        if self.stt and self._running:
            await self.stt.update_configuration(keyterms_prompt=applied)
        await self.send_json(
            {
                "type": "keyterms_updated",
                "enabled": self.keyterms_enabled,
                "keyterms": applied,
                "stored_keyterms": self.active_keyterms,
            }
        )

    async def stream_fixture(self, fixture_id: str) -> None:
        """Stream a committed 16kHz mono PCM fixture live through AssemblyAI STT."""
        self._last_activity = time.monotonic()
        manifest_path = FIXTURES_DIR / "manifest.json"
        if not manifest_path.exists():
            await self.send_json({"type": "error", "message": "Fixtures manifest not found."})
            return

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        case = next((c for c in manifest.get("cases", []) if c["id"] == fixture_id), None)
        if not case:
            await self.send_json({"type": "error", "message": f"Unknown fixture: {fixture_id}"})
            return

        wav_path = FIXTURES_DIR / case["file"]
        if not wav_path.exists():
            await self.send_json({"type": "error", "message": f"Missing audio file: {wav_path.name}"})
            return

        if self._fixture_task and not self._fixture_task.done():
            self._fixture_task.cancel()

        async def _streamer() -> None:
            await self.send_json(
                {
                    "type": "fixture_streaming",
                    "fixture_id": fixture_id,
                    "label": case["label"],
                    "status": "started",
                }
            )
            with wave.open(str(wav_path), "rb") as wf:
                raw_pcm = wf.readframes(wf.getnframes())
            # Append 1.6s of silence so semantic endpointing completes naturally
            padded = raw_pcm + (b"\x00" * int(settings.stt_sample_rate * 2 * 1.6))
            chunk_bytes = int(settings.stt_sample_rate * 2 * 0.1)  # 100ms chunks
            for i in range(0, len(padded), chunk_bytes):
                if not self._running:
                    break
                await self.handle_audio(padded[i : i + chunk_bytes])
                await asyncio.sleep(0.1)
            await self.send_json(
                {
                    "type": "fixture_streaming",
                    "fixture_id": fixture_id,
                    "label": case["label"],
                    "status": "finished",
                }
            )

        self._fixture_task = asyncio.create_task(_streamer())

    async def send_text_turn(self, text: str) -> None:
        """Optional text fallback so reviewers without a mic can test LLM + TTS + Keyterms live."""
        self._last_activity = time.monotonic()
        cleaned = text.strip()
        if not cleaned or not self._running:
            return
        await self.send_json(
            {
                "type": "stt_final",
                "transcript": cleaned,
                "end_of_turn_confidence": 1.0,
                "stt_final_ms": 0.0,
                "source": "text",
            }
        )
        self._launch_reply(cleaned, stt_final_ms=0.0, confidence=1.0)

    async def stop(self, reason: str = "user") -> None:
        was_running = self._running
        self._running = False

        for task in (self._active_reply_task, self._fixture_task, self._idle_task, self._telemetry_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        stt_term = await self.stt.terminate() if self.stt else None
        tts_term = await self.tts.terminate() if self.tts else None
        self.stt = None
        self.tts = None

        if self.telemetry:
            self.telemetry.set_server_termination(
                stt_session_seconds=stt_term.get("session_duration_seconds") if stt_term else None,
                tts_chars=tts_term.get("total_input_char_length") if tts_term else None,
            )

        if was_running:
            await self.send_json(
                {
                    "type": "session_terminated",
                    "reason": reason,
                    "stt_termination": stt_term,
                    "tts_termination": tts_term,
                    "telemetry": self.telemetry.snapshot() if self.telemetry else None,
                }
            )

    async def _on_wire_event(self, event: dict[str, Any]) -> None:
        await self.send_json({"type": "wire_event", **event})

    async def _on_stt_event(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "SpeechStarted":
            self._last_activity = time.monotonic()
            if self._is_agent_speaking:
                # Instant barge-in: cancel in-flight LLM/TTS and clear browser audio queue
                self._is_agent_speaking = False
                if self._active_reply_task and not self._active_reply_task.done():
                    self._active_reply_task.cancel()
                if self.tts:
                    await self.tts.cancel()
            await self.send_json(
                {
                    "type": "speech_started",
                    "confidence": msg.get("confidence"),
                    "timestamp": msg.get("timestamp"),
                }
            )

        elif mtype == "Turn":
            transcript = (msg.get("transcript") or "").strip()
            end_of_turn = bool(msg.get("end_of_turn"))
            turn_order = msg.get("turn_order")
            confidence = msg.get("end_of_turn_confidence")

            if not end_of_turn:
                if transcript and transcript != self._last_partial_text:
                    self._last_partial_text = transcript
                    self._last_partial_change_at = time.monotonic()
                await self.send_json({"type": "stt_partial", "transcript": transcript})
                return

            # End-of-turn reached
            if not transcript:
                return
            if isinstance(turn_order, int) and turn_order in self._processed_turn_orders:
                return
            if isinstance(turn_order, int):
                self._processed_turn_orders.add(turn_order)

            now = time.monotonic()
            stt_final_ms = (
                max(15.0, (now - self._last_partial_change_at) * 1000.0)
                if self._last_partial_change_at is not None
                else None
            )
            self._last_partial_text = ""
            self._last_partial_change_at = None

            await self.send_json(
                {
                    "type": "stt_final",
                    "transcript": transcript,
                    "end_of_turn_confidence": confidence,
                    "stt_final_ms": round(stt_final_ms, 1) if stt_final_ms is not None else None,
                    "source": "voice",
                }
            )
            self._launch_reply(transcript, stt_final_ms=stt_final_ms, confidence=confidence)

        elif mtype == "Error":
            await self.send_json({"type": "error", "message": f"STT error: {msg.get('error', msg)}"})

    def _launch_reply(
        self,
        transcript: str,
        *,
        stt_final_ms: float | None,
        confidence: float | None,
    ) -> None:
        if self._active_reply_task and not self._active_reply_task.done():
            self._active_reply_task.cancel()
        self._active_reply_task = asyncio.create_task(
            self._run_tutor_turn(transcript, stt_final_ms=stt_final_ms, confidence=confidence)
        )

    async def _run_tutor_turn(
        self,
        user_transcript: str,
        *,
        stt_final_ms: float | None,
        confidence: float | None,
    ) -> None:
        assert llm_client is not None
        self._turn_counter += 1
        turn_id = self._turn_counter
        self._current_turn_id = turn_id
        self._t_turn_final = time.perf_counter()
        self._t_tts_first_send = None
        self._t_tts_first_audio = None
        self._is_agent_speaking = True

        self._current_metrics = TurnMetrics(
            turn_index=turn_id,
            transcript=user_transcript,
            end_of_turn_confidence=confidence,
            stt_final_ms=stt_final_ms,
            keyterms_active=list(self.active_keyterms) if self.keyterms_enabled else [],
        )

        self.history.append({"role": "user", "content": user_transcript})
        # Keep rolling window crisp for low LLM TTFT
        recent_history = self.history[-10:]

        spoken_reply = ""
        new_keyterms: list[str] = []
        sent_any_tts = False

        try:
            async for chunk in llm_client.stream_tutor_reply(
                history=recent_history,
                target_language=self.target_language,
                model=self.llm_model,
            ):
                if chunk.kind == "token":
                    if self._current_metrics.llm_ttft_ms is None and chunk.ttft_ms is not None:
                        self._current_metrics.llm_ttft_ms = chunk.ttft_ms
                    await self.send_json(
                        {"type": "llm_token", "turn_id": turn_id, "text": chunk.text}
                    )
                elif chunk.kind == "sentence":
                    if self.tts and self._running:
                        if self._t_tts_first_send is None:
                            self._t_tts_first_send = time.perf_counter()
                        await self.tts.generate(chunk.text)
                        sent_any_tts = True
                elif chunk.kind == "done":
                    spoken_reply = chunk.text
                    new_keyterms = chunk.keyterms or []
                    if self._current_metrics.llm_ttft_ms is None and chunk.ttft_ms is not None:
                        self._current_metrics.llm_ttft_ms = chunk.ttft_ms

            if self.tts and self._running and sent_any_tts:
                await self.tts.flush()

            self._current_metrics.tts_chars = len(spoken_reply)
            if spoken_reply:
                self.history.append({"role": "assistant", "content": spoken_reply})

            await self.send_json(
                {
                    "type": "llm_done",
                    "turn_id": turn_id,
                    "text": spoken_reply,
                    "extracted_keyterms": new_keyterms,
                }
            )

            # Dynamic Keyterms + Agent Context Injection Loop (runs before learner repeats back)
            if new_keyterms:
                self.active_keyterms = list(dict.fromkeys(new_keyterms + self.active_keyterms))[:20]
            if self.stt and self._running:
                applied_terms = self.active_keyterms if self.keyterms_enabled else []
                await self.stt.update_configuration(
                    keyterms_prompt=applied_terms,
                    agent_context=spoken_reply,
                )
                await self.send_json(
                    {
                        "type": "keyterms_updated",
                        "enabled": self.keyterms_enabled,
                        "keyterms": applied_terms,
                        "stored_keyterms": self.active_keyterms,
                        "newly_injected": new_keyterms if self.keyterms_enabled else [],
                    }
                )

            if not sent_any_tts:
                self._finalize_turn_telemetry()

        except asyncio.CancelledError:
            self._is_agent_speaking = False
            raise
        except Exception as exc:
            self._is_agent_speaking = False
            await self.send_json({"type": "error", "message": f"Tutor turn error: {exc}"})

    async def _on_tts_event(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "Audio":
            now = time.perf_counter()
            if self._t_tts_first_audio is None:
                self._t_tts_first_audio = now
                if self._current_metrics:
                    if self._t_tts_first_send is not None:
                        self._current_metrics.tts_ttfa_ms = (now - self._t_tts_first_send) * 1000.0
                    if self._t_turn_final is not None:
                        self._current_metrics.voice_to_voice_ms = (now - self._t_turn_final) * 1000.0
            await self.send_json(
                {
                    "type": "tts_audio",
                    "turn_id": self._current_turn_id,
                    "flush_id": msg.get("flush_id"),
                    "audio": msg.get("audio"),
                }
            )
        elif mtype == "WordBoundaries":
            await self.send_json(
                {
                    "type": "tts_word_boundaries",
                    "turn_id": self._current_turn_id,
                    "flush_id": msg.get("flush_id"),
                    "audio_start_ms": msg.get("audio_start_ms", 0),
                    "words": msg.get("words", []),
                }
            )
        elif mtype == "FlushDone":
            self._is_agent_speaking = False
            await self.send_json(
                {
                    "type": "tts_done",
                    "turn_id": self._current_turn_id,
                    "flush_id": msg.get("flush_id"),
                    "audio_duration_ms": msg.get("audio_duration_ms"),
                }
            )
            self._finalize_turn_telemetry()
        elif mtype == "Error":
            self._is_agent_speaking = False
            await self.send_json({"type": "error", "message": f"TTS error: {msg.get('error', msg)}"})

    def _finalize_turn_telemetry(self) -> None:
        if self.telemetry and self._current_metrics is not None:
            self.telemetry.record_turn(self._current_metrics)
            self._current_metrics = None
            asyncio.create_task(self._emit_telemetry())

    async def _emit_telemetry(self) -> None:
        if self.telemetry:
            await self.send_json({"type": "telemetry", "data": self.telemetry.snapshot()})

    async def _telemetry_heartbeat(self) -> None:
        """Keep session duration and projected cost ticker live every 2 seconds."""
        try:
            while self._running:
                await asyncio.sleep(2.0)
                await self._emit_telemetry()
        except asyncio.CancelledError:
            raise

    async def _idle_watchdog(self) -> None:
        """Prevent leaked WebSockets from silently accruing session-duration charges."""
        try:
            while self._running:
                await asyncio.sleep(5.0)
                idle_s = time.monotonic() - self._last_activity
                if idle_s >= settings.idle_timeout_seconds:
                    await self.stop(reason=f"idle_timeout_{settings.idle_timeout_seconds}s")
                    return
        except asyncio.CancelledError:
            raise


@app.websocket("/ws/session")
async def ws_session(websocket: WebSocket) -> None:
    await websocket.accept()
    session = VoiceAgentSession(websocket)
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await session.handle_audio(message["bytes"])
            elif message.get("text") is not None:
                data = json.loads(message["text"])
                action = data.get("type")
                if action == "start_session":
                    await session.start(data)
                elif action == "stop_session":
                    await session.stop(reason="user")
                elif action == "toggle_keyterms":
                    await session.toggle_keyterms(bool(data.get("enabled", True)))
                elif action == "inject_keyterms":
                    await session.inject_keyterms(list(data.get("keyterms", [])))
                elif action == "stream_fixture":
                    await session.stream_fixture(str(data.get("fixture_id", "")))
                elif action == "send_text_turn":
                    await session.send_text_turn(str(data.get("text", "")))
    except WebSocketDisconnect:
        pass
    finally:
        # Guaranteed billing-safe teardown on client disconnect or crash
        await session.stop(reason="disconnect")
