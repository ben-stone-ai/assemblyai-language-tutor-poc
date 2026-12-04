"""Pluggable provider adapter interface for apples-to-apples streaming STT benchmarking.

Customers evaluating a rip-and-replace drop their incumbent provider behind
StreamingSTTAdapter so both systems receive the exact same 16kHz PCM chunks,
timing clock, and normalized truth scoring.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import websockets

from app.config import STT_PRICING_USD_PER_HOUR, Region, Settings


@dataclass
class StreamEvalResult:
    """Standardized output returned by any streaming STT provider adapter."""

    provider: str
    model: str
    combined_transcript: str
    final_turns: list[str] = field(default_factory=list)
    end_of_turn_latencies_ms: list[float] = field(default_factory=list)
    session_duration_seconds: float = 0.0
    hourly_rate_usd: float = 0.45
    error: str | None = None

    @property
    def turn_count(self) -> int:
        return len(self.final_turns)


class StreamingSTTAdapter(ABC):
    """Contract implemented by AssemblyAI and any incumbent provider under test."""

    name: str
    model: str
    hourly_rate_usd: float

    @abstractmethod
    async def transcribe_stream(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        keyterms_prompt: list[str] | None = None,
        agent_context: str | None = None,
        min_turn_silence: int = 550,
        max_turn_silence: int = 1600,
    ) -> StreamEvalResult:
        """Stream raw pcm_s16le audio in real-time 100ms chunks and return turn & timing telemetry."""

    async def transcribe_batch(
        self,
        items: list[dict[str, Any]],
        *,
        sample_rate: int = 16000,
        min_turn_silence: int = 550,
        max_turn_silence: int = 1600,
    ) -> list[StreamEvalResult]:
        """Default batch runner; adapters may override to reuse a single persistent WebSocket."""
        results = []
        for item in items:
            res = await self.transcribe_stream(
                item["pcm_bytes"],
                sample_rate=sample_rate,
                keyterms_prompt=item.get("keyterms_prompt"),
                agent_context=item.get("agent_context"),
                min_turn_silence=min_turn_silence,
                max_turn_silence=max_turn_silence,
            )
            results.append(res)
        return results


class AssemblyAISTTAdapter(StreamingSTTAdapter):
    """Production AssemblyAI v3 streaming STT adapter (supports realtime-agent and realtime tiers)."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: str = "assemblyai-stt-3-7-realtime-agent",
        region: Region | None = None,
        label: str | None = None,
    ) -> None:
        self.settings = settings
        self.model = model
        self.region: Region = region or settings.region
        self.name = label or f"AssemblyAI ({model})"
        self.hourly_rate_usd = STT_PRICING_USD_PER_HOUR.get(model, 0.45)

    def _build_url(self, sample_rate: int, min_turn_silence: int, max_turn_silence: int) -> str:
        params: dict[str, Any] = {
            "speech_model": self.model,
            "sample_rate": sample_rate,
            "encoding": "pcm_s16le",
        }
        if "agent" in self.model:
            params["min_turn_silence"] = min_turn_silence
            params["max_turn_silence"] = max_turn_silence
        return f"{self.settings.stt_ws_base(self.region)}?{urllib.parse.urlencode(params)}"

    async def transcribe_stream(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        keyterms_prompt: list[str] | None = None,
        agent_context: str | None = None,
        min_turn_silence: int = 550,
        max_turn_silence: int = 1600,
    ) -> StreamEvalResult:
        results = await self.transcribe_batch(
            [
                {
                    "pcm_bytes": pcm_bytes,
                    "keyterms_prompt": keyterms_prompt,
                    "agent_context": agent_context,
                }
            ],
            sample_rate=sample_rate,
            min_turn_silence=min_turn_silence,
            max_turn_silence=max_turn_silence,
        )
        return results[0]

    async def transcribe_batch(
        self,
        items: list[dict[str, Any]],
        *,
        sample_rate: int = 16000,
        min_turn_silence: int = 550,
        max_turn_silence: int = 1600,
    ) -> list[StreamEvalResult]:
        """Reuse ONE persistent AssemblyAI v3 WebSocket across all cases in a run.

        Between clips, sends live UpdateConfiguration (keyterms_prompt + agent_context)
        exactly as the production tutor does between learner turns, avoiding unnecessary
        per-clip socket handshakes and staying well inside starter session-rate limits.
        """
        url = self._build_url(sample_rate, min_turn_silence, max_turn_silence)
        chunk_bytes = int(sample_rate * 2 * 0.1)  # 100ms chunks
        trailing_silence = b"\x00" * int(sample_rate * 2 * 2.0)  # 2.0s silence boundary per clip

        results: list[StreamEvalResult] = []
        current_turns: list[str] = []
        current_eot_ms: list[float] = []
        processed_orders: set[int] = set()
        audio_end_sent_at: float | None = None
        last_partial_change_at: float | None = None
        last_partial_text = ""
        turn_received = asyncio.Event()
        server_error: str | None = None
        billed_seconds = 0.0

        try:
            async with websockets.connect(
                url,
                additional_headers={"Authorization": self.settings.api_key},
                ping_interval=20,
                ping_timeout=20,
            ) as ws:
                first_msg = json.loads(await ws.recv())
                if first_msg.get("type") == "Error":
                    err_txt = str(first_msg.get("error", first_msg))
                    return [
                        StreamEvalResult(
                            provider=self.name,
                            model=self.model,
                            combined_transcript="",
                            hourly_rate_usd=self.hourly_rate_usd,
                            error=err_txt,
                        )
                        for _ in items
                    ]

                async def _receiver() -> None:
                    nonlocal last_partial_text, last_partial_change_at, server_error, billed_seconds
                    async for raw in ws:
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        if mtype == "Turn":
                            text = (msg.get("transcript") or "").strip()
                            end_of_turn = bool(msg.get("end_of_turn"))
                            turn_order = msg.get("turn_order")
                            if not end_of_turn:
                                if text and text != last_partial_text:
                                    last_partial_text = text
                                    last_partial_change_at = time.perf_counter()
                                continue
                            if text and (not isinstance(turn_order, int) or turn_order not in processed_orders):
                                if isinstance(turn_order, int):
                                    processed_orders.add(turn_order)
                                current_turns.append(text)
                                now = time.perf_counter()
                                if audio_end_sent_at is not None and now >= audio_end_sent_at:
                                    current_eot_ms.append(round((now - audio_end_sent_at) * 1000.0, 1))
                                elif last_partial_change_at is not None:
                                    current_eot_ms.append(round((now - last_partial_change_at) * 1000.0, 1))
                                last_partial_text = ""
                                last_partial_change_at = None
                                turn_received.set()
                        elif mtype == "Termination":
                            billed_seconds = float(msg.get("session_duration_seconds") or 0.0)
                            break
                        elif mtype == "Error":
                            server_error = str(msg.get("error", msg))
                            turn_received.set()
                            break

                recv_task = asyncio.create_task(_receiver())

                for item in items:
                    current_turns = []
                    current_eot_ms = []
                    audio_end_sent_at = None
                    last_partial_text = ""
                    last_partial_change_at = None
                    turn_received.clear()

                    # Live mid-stream UpdateConfiguration (keyterms_prompt + agent_context)
                    update_msg: dict[str, Any] = {
                        "type": "UpdateConfiguration",
                        "keyterms_prompt": list(item.get("keyterms_prompt") or []),
                    }
                    if "agent" in self.model and item.get("agent_context") is not None:
                        update_msg["agent_context"] = str(item["agent_context"])[:1750]
                    await ws.send(json.dumps(update_msg))
                    await asyncio.sleep(0.08)

                    pcm = item["pcm_bytes"]
                    for i in range(0, len(pcm), chunk_bytes):
                        if server_error:
                            break
                        await ws.send(pcm[i : i + chunk_bytes])
                        await asyncio.sleep(0.1)

                    audio_end_sent_at = time.perf_counter()
                    for i in range(0, len(trailing_silence), chunk_bytes):
                        if server_error:
                            break
                        await ws.send(trailing_silence[i : i + chunk_bytes])
                        await asyncio.sleep(0.1)
                        # Stop trailing silence early once final turn has landed + brief settle window
                        if turn_received.is_set() and (time.perf_counter() - audio_end_sent_at) >= 0.8:
                            break

                    if not turn_received.is_set() and not server_error:
                        try:
                            await asyncio.wait_for(turn_received.wait(), timeout=2.0)
                        except TimeoutError:
                            pass

                    results.append(
                        StreamEvalResult(
                            provider=self.name,
                            model=self.model,
                            combined_transcript=" ".join(current_turns).strip(),
                            final_turns=list(current_turns),
                            end_of_turn_latencies_ms=list(current_eot_ms),
                            hourly_rate_usd=self.hourly_rate_usd,
                            error=server_error,
                        )
                    )

                if not server_error:
                    await ws.send(json.dumps({"type": "Terminate"}))
                try:
                    await asyncio.wait_for(recv_task, timeout=4.0)
                except TimeoutError:
                    recv_task.cancel()

                if results and billed_seconds > 0:
                    per_clip = round(billed_seconds / len(results), 2)
                    for r in results:
                        r.session_duration_seconds = per_clip

            return results
        except Exception as exc:
            err = server_error or str(exc)
            while len(results) < len(items):
                results.append(
                    StreamEvalResult(
                        provider=self.name,
                        model=self.model,
                        combined_transcript="",
                        hourly_rate_usd=self.hourly_rate_usd,
                        error=err,
                    )
                )
            return results


class IncumbentAdapterTemplate(StreamingSTTAdapter):
    """Drop-in template for benchmarking the customer's existing provider during a 2-week POV.

    Example: wrap Deepgram Nova / ElevenLabs Scribe / Soniox WebSocket here so it receives the
    exact same 16kHz PCM 100ms chunks and scoring normalization as AssemblyAISTTAdapter.
    """

    def __init__(
        self,
        name: str = "Incumbent Provider",
        model: str = "incumbent-default",
        hourly_rate_usd: float = 0.60,
    ) -> None:
        self.name = name
        self.model = model
        self.hourly_rate_usd = hourly_rate_usd

    async def transcribe_stream(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        keyterms_prompt: list[str] | None = None,
        agent_context: str | None = None,
        min_turn_silence: int = 550,
        max_turn_silence: int = 1600,
    ) -> StreamEvalResult:
        raise NotImplementedError(
            "Wire your incumbent provider's streaming WebSocket client here to run side-by-side "
            "with AssemblyAISTTAdapter in eval/run_eval.py."
        )
