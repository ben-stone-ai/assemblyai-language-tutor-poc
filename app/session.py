"""Real-time full-duplex tutoring session orchestrator across AssemblyAI STT, LLM, and TTS.

Pipeline per learner turn (single ASSEMBLYAI_API_KEY, unbiased STT for accurate grading):
  1. Browser 16kHz PCM -> AssemblyAI STT-3.7 Realtime Agent (WS v3, US/EU)
  2. Optional Repeat-Back Grading (`app/pronunciation.py`: lexical default or Azure Speech)
  3. AssemblyAI LLM Gateway (structured JSON: `is_attempt`, bilingual `segments`, phrase metadata)
  4. Dual prewarmed AssemblyAI-TTS-1 sockets (`language=english` + `language=<target>`,
     same `voice_id`, $0 extra concurrency fees) -> Browser WebAudio + Bilingual Captions
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import WebSocket

from app.config import Region, Settings
from app.fixtures import resolve_fixture_case, stream_wav_as_live_pcm
from app.llm_client import AssemblyAILLMClient
from app.pronunciation import (
    PronunciationAssessment,
    _normalize,
    looks_like_attempt,
    resolve_thresholds,
    score_pronunciation_async,
)
from app.stt_client import AssemblyAISTTClient
from app.telemetry import SessionTelemetry, TurnMetrics
from app.tts_client import AssemblyAITTSClient

logger = logging.getLogger("aai.session")


@dataclass
class SessionConfig:
    """Mutable per-session AssemblyAI levers (connect-time and live mid-stream)."""

    region: Region
    target_language: str
    stt_model: str
    llm_model: str
    tts_voice_id: str
    min_turn_silence: int
    max_turn_silence: int
    vad_threshold: float
    agent_context_enabled: bool = False  # Off by default so repeat-backs stay unbiased
    pronunciation_backend: str = "lexical"
    pronunciation_strictness: str = "balanced"
    pronunciation_pass_pct: int = 70

    @classmethod
    def from_settings(cls, settings: Settings) -> SessionConfig:
        return cls(
            region=settings.region,
            target_language="Spanish",
            stt_model=settings.stt_model,
            llm_model=settings.llm_model,
            tts_voice_id=settings.tts_voice_id,
            min_turn_silence=settings.min_turn_silence,
            max_turn_silence=settings.max_turn_silence,
            vad_threshold=settings.vad_threshold,
            pronunciation_backend=settings.pronunciation_backend,
            pronunciation_strictness=settings.pronunciation_strictness,
            pronunciation_pass_pct=settings.pronunciation_pass_pct,
        )

    def apply(self, data: dict[str, Any], *, connect_time: bool = False) -> dict[str, Any]:
        """Apply incoming lever updates with safe bounds; return live STT UpdateConfiguration diff."""
        stt_updates: dict[str, Any] = {}
        if connect_time:
            if data.get("region") is not None:
                self.region = "us" if str(data["region"]).lower() == "us" else "eu"
            if data.get("target_language"):
                self.target_language = str(data["target_language"])
            if data.get("stt_model"):
                self.stt_model = str(data["stt_model"])
            if data.get("tts_voice_id"):
                self.tts_voice_id = str(data["tts_voice_id"]).strip()
            if data.get("vad_threshold") is not None:
                self.vad_threshold = max(0.05, min(0.95, float(data["vad_threshold"])))

        if data.get("min_turn_silence") is not None:
            self.min_turn_silence = max(64, min(2000, int(data["min_turn_silence"])))
            stt_updates["min_turn_silence"] = self.min_turn_silence
        if data.get("max_turn_silence") is not None:
            self.max_turn_silence = max(self.min_turn_silence + 100, min(4000, int(data["max_turn_silence"])))
            stt_updates["max_turn_silence"] = self.max_turn_silence
        if data.get("agent_context_enabled") is not None:
            self.agent_context_enabled = bool(data["agent_context_enabled"])
            if not self.agent_context_enabled:
                stt_updates["agent_context"] = ""
        if data.get("llm_model"):
            self.llm_model = str(data["llm_model"]).strip()

        backend_val = data.get("pronunciation_backend") or data.get("backend")
        if backend_val is not None:
            b_norm = str(backend_val).strip().lower()
            self.pronunciation_backend = b_norm if b_norm in ("lexical", "azure") else "lexical"
        strict_val = data.get("pronunciation_strictness") or data.get("strictness")
        pass_val = data.get("pronunciation_pass_pct")
        if pass_val is None:
            pass_val = data.get("pass_pct")
        if strict_val is not None or pass_val is not None:
            label, resolved_pct = resolve_thresholds(
                str(strict_val or self.pronunciation_strictness),
                int(pass_val) if pass_val is not None else None,
            )
            self.pronunciation_strictness = label
            self.pronunciation_pass_pct = resolved_pct

        return stt_updates

    def levers_payload(self) -> dict[str, Any]:
        return {
            "min_turn_silence": self.min_turn_silence,
            "max_turn_silence": self.max_turn_silence,
            "agent_context_enabled": self.agent_context_enabled,
            "llm_model": self.llm_model,
            "pronunciation_backend": self.pronunciation_backend,
            "pronunciation_strictness": self.pronunciation_strictness,
            "pronunciation_pass_pct": self.pronunciation_pass_pct,
        }


class VoiceAgentSession:
    """Manages one live learner session across Browser WS, STT-3.7, LLM Gateway, and dual TTS-1."""

    def __init__(
        self,
        browser_ws: WebSocket,
        *,
        settings: Settings,
        llm_client: AssemblyAILLMClient,
    ) -> None:
        self.browser_ws = browser_ws
        self.settings = settings
        self.llm_client = llm_client
        self.cfg = SessionConfig.from_settings(settings)

        self.stt: AssemblyAISTTClient | None = None
        self._tts: dict[str, AssemblyAITTSClient] = {}
        self.telemetry: SessionTelemetry | None = None

        # Conversational & active phrase state (2-phrase guided arc + consecutive-miss counter)
        self.taught_phrases: list[str] = []
        self.expected_phrase: str | None = None
        self.expected_english: str | None = None
        self._phrases_in_arc: int = 0
        self._consecutive_misses: int = 0
        self.history: list[dict[str, str]] = []
        # Sample-locked 15s PCM ring buffer indexed by exact bytes sent to AssemblyAI STT.
        # Avoids SpeechStarted network/VAD arrival delay (~1.5s) ever clipping the first word.
        self._bytes_per_ms = (settings.stt_sample_rate * 2) // 1000  # 32 bytes/ms at 16kHz pcm_s16le
        self._audio_ring = bytearray()
        self._stream_bytes_sent = 0
        self._max_ring_bytes = self._bytes_per_ms * 15000  # 15s rolling window

        # Async task & per-turn timing state
        self._send_lock = asyncio.Lock()
        self._active_reply_task: asyncio.Task[None] | None = None
        self._fixture_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._telemetry_task: asyncio.Task[None] | None = None

        self._running = False
        self._is_agent_speaking = False
        self._last_activity = time.monotonic()
        self._processed_turn_orders: set[int] = set()
        self._last_partial_text = ""
        self._last_partial_change_at: float | None = None

        self._turn_counter = 0
        self._t_turn_final: float | None = None
        self._t_tts_first_send: float | None = None
        self._t_tts_first_audio: float | None = None
        self._current_metrics: TurnMetrics | None = None

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            try:
                await self.browser_ws.send_json(payload)
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # Lifecycle: Start, Audio Ingest, Live Levers, Fixtures & Billing-Safe Stop
    # -------------------------------------------------------------------------

    async def start(self, config: dict[str, Any]) -> None:
        """Open AssemblyAI STT-3.7 + dual prewarmed TTS-1 sockets (English + target language)."""
        if not self.settings.api_key:
            await self.send_json({"type": "error", "message": "ASSEMBLYAI_API_KEY is not set in poc/.env."})
            return

        await self.stop(reason="restart")
        self.cfg = SessionConfig.from_settings(self.settings)
        self.cfg.apply(config, connect_time=True)

        self.taught_phrases = []
        self.expected_phrase = self.expected_english = None
        self._phrases_in_arc = 0
        self._consecutive_misses = 0
        self.history = []
        self._audio_ring.clear()
        self._stream_bytes_sent = 0
        self._processed_turn_orders.clear()
        self._turn_counter = 0
        self._last_activity = time.monotonic()
        self.telemetry = SessionTelemetry(stt_model=self.cfg.stt_model)

        self.stt = AssemblyAISTTClient(
            self.settings,
            region=self.cfg.region,
            speech_model=self.cfg.stt_model,
            min_turn_silence=self.cfg.min_turn_silence,
            max_turn_silence=self.cfg.max_turn_silence,
            vad_threshold=self.cfg.vad_threshold,
            on_event=self._on_stt_event,
            on_wire=self._on_wire_event,
        )
        lang_short = self.cfg.target_language[:2].lower()
        self._tts = {
            "english": AssemblyAITTSClient(
                self.settings,
                region=self.cfg.region,
                voice_id=self.cfg.tts_voice_id,
                language="english",
                channel_label="tts:en",
                on_event=self._on_tts_event,
                on_wire=self._on_wire_event,
            ),
            "target": AssemblyAITTSClient(
                self.settings,
                region=self.cfg.region,
                voice_id=self.cfg.tts_voice_id,
                language=self.cfg.target_language,
                channel_label=f"tts:{lang_short}",
                on_event=self._on_tts_event,
                on_wire=self._on_wire_event,
            ),
        }

        stt_begin, tts_begin, _ = await asyncio.gather(
            self.stt.connect(), self._tts["english"].connect(), self._tts["target"].connect()
        )
        self._running = True
        self._idle_task = asyncio.create_task(self._idle_watchdog())
        self._telemetry_task = asyncio.create_task(self._telemetry_heartbeat())

        await self.send_json(
            {
                "type": "session_ready",
                "region": self.cfg.region,
                "target_language": self.cfg.target_language,
                "stt_model": self.cfg.stt_model,
                "tts_voice_id": self.cfg.tts_voice_id,
                "vad_threshold": self.cfg.vad_threshold,
                "stt_session_id": stt_begin.get("id"),
                "tts_session_id": tts_begin.get("id"),
                **self.cfg.levers_payload(),
            }
        )
        await self._emit_telemetry()

    async def handle_audio(self, pcm_bytes: bytes) -> None:
        """Forward live 16kHz PCM to AssemblyAI STT and keep a sample-locked 15s ring buffer."""
        self._last_activity = time.monotonic()
        if self.stt and self._running:
            self._audio_ring.extend(pcm_bytes)
            self._stream_bytes_sent += len(pcm_bytes)
            if len(self._audio_ring) > self._max_ring_bytes:
                del self._audio_ring[: len(self._audio_ring) - self._max_ring_bytes]
            await self.stt.send_audio(pcm_bytes)

    def _extract_turn_pcm(self, words: list[dict[str, Any]] | None) -> bytes | None:
        """Slice exact turn audio from the sample-locked ring buffer using AssemblyAI word timings.

        AssemblyAI's `words[0].start` and `words[-1].end` are measured directly in the exact audio
        byte timeline we streamed, eliminating SpeechStarted arrival-delay clipping on word 1.
        """
        if not self._audio_ring:
            return None
        ring_end_byte = self._stream_bytes_sent
        ring_start_byte = ring_end_byte - len(self._audio_ring)

        starts = [int(w["start"]) for w in (words or []) if isinstance(w, dict) and isinstance(w.get("start"), (int, float))]
        ends = [int(w["end"]) for w in (words or []) if isinstance(w, dict) and isinstance(w.get("end"), (int, float))]

        if starts and ends:
            # Generous 300ms padding on both ends preserves soft leading consonants ('s', 'f', 'h')
            want_start_byte = max(ring_start_byte, max(0, min(starts) - 300) * self._bytes_per_ms)
            want_end_byte = min(ring_end_byte, (max(ends) + 300) * self._bytes_per_ms)
            lo = max(0, want_start_byte - ring_start_byte) & ~1
            hi = min(len(self._audio_ring), max(lo, want_end_byte - ring_start_byte)) & ~1
            if hi - lo >= 1600:
                return bytes(self._audio_ring[lo:hi])

        # Fallback if words timings are absent: last 4 seconds of stream audio
        fallback_bytes = min(len(self._audio_ring), self._bytes_per_ms * 4000) & ~1
        return bytes(self._audio_ring[-fallback_bytes:]) if fallback_bytes >= 1600 else None

    async def send_text_turn(self, text: str) -> None:
        """Optional text fallback so reviewers without a mic can test LLM + bilingual TTS live."""
        cleaned = text.strip()
        if cleaned and self._running:
            self._last_activity = time.monotonic()
            self._launch_turn_pipeline(cleaned, stt_final_ms=0.0, confidence=1.0, turn_pcm=None, source="text")

    async def update_levers(self, data: dict[str, Any]) -> None:
        """Apply live mid-stream lever changes without reconnecting WebSockets."""
        self._last_activity = time.monotonic()
        stt_updates = self.cfg.apply(data, connect_time=False)
        if stt_updates and self.stt and self._running:
            await self.stt.update_configuration(**stt_updates)
        await self.send_json({"type": "levers_updated", **self.cfg.levers_payload()})

    async def stream_fixture(self, fixture_id: str) -> None:
        """Stream a committed 16kHz PCM sample clip through AssemblyAI STT."""
        self._last_activity = time.monotonic()
        resolved = resolve_fixture_case(fixture_id)
        if not resolved:
            await self.send_json({"type": "error", "message": f"Unknown or missing fixture: {fixture_id}"})
            return

        case, wav_path = resolved
        if self._fixture_task and not self._fixture_task.done():
            self._fixture_task.cancel()

        async def _run() -> None:
            await self.send_json({"type": "fixture_streaming", "fixture_id": fixture_id, "label": case["label"], "status": "started"})
            await stream_wav_as_live_pcm(
                wav_path,
                sample_rate=self.settings.stt_sample_rate,
                on_chunk=self.handle_audio,
                is_running=lambda: self._running,
            )
            await self.send_json({"type": "fixture_streaming", "fixture_id": fixture_id, "label": case["label"], "status": "finished"})

        self._fixture_task = asyncio.create_task(_run())

    async def stop(self, reason: str = "user") -> None:
        """Billing-safe teardown: cancel tasks and send Terminate to stop STT duration charges."""
        was_running = self._running
        self._running = False

        for task in (
            self._active_reply_task,
            self._fixture_task,
            self._idle_task,
            self._telemetry_task,
        ):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        stt_term = await self.stt.terminate() if self.stt else None
        tts_terms = [await client.terminate() for client in self._tts.values()]
        self.stt = None
        self._tts = {}

        non_null_tts = [t for t in tts_terms if t]
        tts_chars_total = (
            sum(int(t.get("total_input_char_length") or 0) for t in non_null_tts) if non_null_tts else None
        )

        if self.telemetry:
            self.telemetry.set_server_termination(
                stt_session_seconds=stt_term.get("session_duration_seconds") if stt_term else None,
                tts_chars=tts_chars_total,
            )

        if was_running:
            await self.send_json(
                {
                    "type": "session_terminated",
                    "reason": reason,
                    "stt_termination": stt_term,
                    "tts_termination": non_null_tts[0] if non_null_tts else None,
                    "telemetry": self.telemetry.snapshot() if self.telemetry else None,
                }
            )

    # -------------------------------------------------------------------------
    # Real-Time Voice Pipeline: STT -> Optional Grading -> LLM -> Dual TTS-1
    # -------------------------------------------------------------------------

    async def _on_wire_event(self, event: dict[str, Any]) -> None:
        await self.send_json({"type": "wire_event", **event})

    async def _on_stt_event(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")

        if mtype == "SpeechStarted":
            self._last_activity = time.monotonic()
            if self._is_agent_speaking:
                self._is_agent_speaking = False
                if self._active_reply_task and not self._active_reply_task.done():
                    self._active_reply_task.cancel()
                for client in self._tts.values():
                    await client.cancel()
            await self.send_json({"type": "speech_started", "confidence": msg.get("confidence")})
            return

        if mtype == "Turn":
            transcript = (msg.get("transcript") or "").strip()
            if not msg.get("end_of_turn"):
                if transcript and transcript != self._last_partial_text:
                    self._last_partial_text = transcript
                    self._last_partial_change_at = time.monotonic()
                await self.send_json({"type": "stt_partial", "transcript": transcript})
                return

            turn_order = msg.get("turn_order")
            if not transcript or (isinstance(turn_order, int) and turn_order in self._processed_turn_orders):
                return
            if isinstance(turn_order, int):
                self._processed_turn_orders.add(turn_order)

            stt_final_ms = (
                max(15.0, (time.monotonic() - self._last_partial_change_at) * 1000.0)
                if self._last_partial_change_at is not None
                else None
            )
            self._last_partial_text = ""
            self._last_partial_change_at = None

            turn_pcm = self._extract_turn_pcm(msg.get("words"))

            self._launch_turn_pipeline(
                transcript,
                stt_final_ms=stt_final_ms,
                confidence=msg.get("end_of_turn_confidence"),
                turn_pcm=turn_pcm,
                source="voice",
            )
            return

        if mtype == "ConnectionClosed" and self._running:
            await self.send_json(
                {
                    "type": "error",
                    "message": f"AssemblyAI STT connection closed ({msg.get('code')}). Click Start call to reconnect.",
                }
            )
            await self.stop(reason="stt_closed")
        elif mtype == "Error":
            await self.send_json({"type": "error", "message": f"STT error: {msg.get('error', msg)}"})

    def _launch_turn_pipeline(
        self,
        transcript: str,
        *,
        stt_final_ms: float | None,
        confidence: float | None,
        turn_pcm: bytes | None,
        source: str,
    ) -> None:
        """Dispatch grading + LLM + TTS off the STT receive loop so WS pings & barge-in never stall."""
        if self._active_reply_task and not self._active_reply_task.done():
            self._active_reply_task.cancel()
        self._active_reply_task = asyncio.create_task(
            self._run_turn_pipeline(
                transcript,
                stt_final_ms=stt_final_ms,
                confidence=confidence,
                turn_pcm=turn_pcm,
                source=source,
            )
        )

    async def _run_turn_pipeline(
        self,
        transcript: str,
        *,
        stt_final_ms: float | None,
        confidence: float | None,
        turn_pcm: bytes | None,
        source: str,
    ) -> None:
        await self.send_json(
            {
                "type": "stt_final",
                "transcript": transcript,
                "end_of_turn_confidence": confidence,
                "stt_final_ms": round(stt_final_ms, 1) if stt_final_ms is not None else None,
                "source": source,
            }
        )

        # 1. Only invoke pronunciation grading if a phrase is active AND the STT transcript
        #    resembles an attempt (skips Azure latency & cost when the learner asks a new question)
        candidate: PronunciationAssessment | None = None
        if self.expected_phrase and looks_like_attempt(self.expected_phrase, transcript):
            await self.send_json(
                {"type": "grading_started", "expected_phrase": self.expected_phrase, "heard_transcript": transcript}
            )
            try:
                candidate = await score_pronunciation_async(
                    expected_phrase=self.expected_phrase,
                    heard_transcript=transcript,
                    turn_pcm=turn_pcm,
                    sample_rate=self.settings.stt_sample_rate,
                    target_language=self.cfg.target_language,
                    backend=self.cfg.pronunciation_backend,
                    strictness=self.cfg.pronunciation_strictness,
                    custom_pass_threshold_pct=self.cfg.pronunciation_pass_pct,
                    azure_speech_key=self.settings.azure_speech_key,
                    azure_speech_region=self.settings.azure_speech_region,
                )
            except Exception as exc:
                logger.exception("Pronunciation assessment failed: %s", exc)

        # 2. Request structured JSON tutor reply from AssemblyAI LLM Gateway
        self._turn_counter += 1
        turn_id = self._turn_counter
        self._t_turn_final = time.perf_counter()
        self._t_tts_first_send = self._t_tts_first_audio = None
        self._is_agent_speaking = True
        self._current_metrics = TurnMetrics(
            turn_index=turn_id,
            transcript=transcript,
            end_of_turn_confidence=confidence,
            stt_final_ms=stt_final_ms,
        )

        self.history.append({"role": "user", "content": transcript})
        recent_history = [dict(m) for m in self.history[-10:]]
        if candidate and recent_history:
            note = candidate.to_llm_note(
                phrases_completed_in_arc=self._phrases_in_arc,
                consecutive_misses_on_retry=self._consecutive_misses + 1,
            )
            recent_history[-1]["content"] = f"{transcript}\n{note}"

        try:
            reply = await self.llm_client.complete_tutor_reply(
                history=recent_history,
                target_language=self.cfg.target_language,
                model=self.cfg.llm_model,
                already_taught=self.taught_phrases,
            )
            self._current_metrics.llm_ttft_ms = reply.latency_ms
            spoken_reply = reply.spoken_text
            self._current_metrics.tts_chars = len(spoken_reply)
            if spoken_reply:
                self.history.append({"role": "assistant", "content": spoken_reply})

            # 3. Apply pronunciation result & advance 2-phrase guided arc / consecutive-miss state
            arc_complete = False
            passed_phrase: str | None = None
            if candidate and reply.is_attempt:
                await self.send_json({"type": "pronunciation_result", "pronunciation": candidate.to_dict()})
                if candidate.verdict == "PASS":
                    passed_phrase = self.expected_phrase
                    self._consecutive_misses = 0
                    self._phrases_in_arc += 1
                    self.expected_phrase = self.expected_english = None
                    if self._phrases_in_arc >= 2:
                        arc_complete = True
                        self._phrases_in_arc = 0
                else:
                    self._consecutive_misses += 1
            elif candidate:
                await self.send_json({"type": "grading_cancelled"})

            # 4. Populate or update the active phrase card:
            #    - Phrase 1 PASS -> allow Kyla's new related Phrase 2 to open Card 2 immediately
            #    - Phrase 2 PASS (`arc_complete`) -> clear card and let learner pick the next topic
            phrase_card = None
            has_new_target = bool(
                reply.target_phrase
                and (
                    passed_phrase is None
                    or _normalize(reply.target_phrase) != _normalize(passed_phrase)
                )
            )
            if has_new_target and not arc_complete:
                assert reply.target_phrase is not None
                is_new_phrase = _normalize(reply.target_phrase) != _normalize(self.expected_phrase or "")
                english_label = (
                    reply.english_phrase or (transcript if is_new_phrase else self.expected_english) or transcript
                )
                self.expected_phrase = reply.target_phrase
                self.expected_english = english_label
                if is_new_phrase:
                    self._consecutive_misses = 0
                    if passed_phrase is None:
                        # Learner requested a fresh phrase (not a guided Phrase 2) -> start new arc at 0
                        self._phrases_in_arc = 0
                self.taught_phrases = list(dict.fromkeys([reply.target_phrase] + self.taught_phrases))[:50]
                phrase_card = {
                    "english": english_label,
                    "target": reply.target_phrase,
                    "language": self.cfg.target_language,
                }

            await self.send_json(
                {
                    "type": "llm_done",
                    "text": spoken_reply,
                    "segments": [{"lang": lang, "text": txt} for lang, txt in reply.segments],
                    "phrase_card": phrase_card,
                }
            )

            if self.cfg.agent_context_enabled and self.stt and self._running and spoken_reply:
                await self.stt.update_configuration(agent_context=spoken_reply)

            # 5. Synthesize bilingual segments across English + target-language TTS-1 sockets
            await self._speak_bilingual(reply.segments)
            self._is_agent_speaking = False
            self._finalize_turn_telemetry()

        except asyncio.CancelledError:
            self._is_agent_speaking = False
            raise
        except Exception as exc:
            self._is_agent_speaking = False
            await self.send_json({"type": "error", "message": f"Tutor turn error: {exc}"})

    async def _speak_bilingual(self, segments: list[tuple[str, str]]) -> None:
        if not self._tts or not self._running or not segments:
            return
        for seg_lang, seg_text in segments:
            if not self._running:
                break
            tts_client = self._tts.get(seg_lang) or self._tts.get("english")
            if not tts_client:
                continue
            if not tts_client.is_connected:
                try:
                    logger.info("Reconnecting %s WebSocket transparently...", tts_client.channel_label)
                    await tts_client.connect()
                except Exception as exc:
                    logger.warning("TTS (%s) reconnect failed: %s", tts_client.channel_label, exc)
                    continue
            if self._t_tts_first_send is None:
                self._t_tts_first_send = time.perf_counter()

            await tts_client.generate(seg_text)
            await tts_client.flush_and_wait()

    async def _on_tts_event(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "Audio":
            audio_b64 = msg.get("audio")
            now = time.perf_counter()
            if self._t_tts_first_audio is None:
                self._t_tts_first_audio = now
                if self._current_metrics:
                    if self._t_tts_first_send is not None:
                        self._current_metrics.tts_ttfa_ms = (now - self._t_tts_first_send) * 1000.0
                    if self._t_turn_final is not None:
                        stt_ms = self._current_metrics.stt_final_ms or 0.0
                        self._current_metrics.voice_to_voice_ms = stt_ms + (now - self._t_turn_final) * 1000.0
            await self.send_json({"type": "tts_audio", "audio": audio_b64})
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
        try:
            while self._running:
                await asyncio.sleep(2.0)
                await self._emit_telemetry()
        except asyncio.CancelledError:
            raise

    async def _idle_watchdog(self) -> None:
        """Auto-terminate idle sockets so open tabs never leak STT duration billing."""
        try:
            while self._running:
                await asyncio.sleep(5.0)
                if (time.monotonic() - self._last_activity) >= self.settings.idle_timeout_seconds:
                    await self.stop(reason=f"idle_timeout_{self.settings.idle_timeout_seconds}s")
                    return
        except asyncio.CancelledError:
            raise
