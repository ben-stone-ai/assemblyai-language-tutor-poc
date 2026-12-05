"""Direct AssemblyAI v3 Streaming STT WebSocket client (assemblyai-stt-3-7-realtime-agent).

Uses raw websockets directly so customer engineers can inspect every wire frame:
- Session Begin & configuration
- SpeechStarted (used for instant TTS barge-in)
- Live mid-stream UpdateConfiguration (semantic endpointing patience & optional agent_context)
- Turn events with semantic endpointing (end_of_turn, end_of_turn_confidence, per-word timings)
- Billing-safe Terminate -> Termination teardown
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

from app.config import Region, Settings

logger = logging.getLogger("aai.stt")
EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


class AssemblyAISTTClient:
    """Async client for AssemblyAI Streaming v3 WebSocket API."""

    def __init__(
        self,
        settings: Settings,
        *,
        region: Region | None = None,
        speech_model: str | None = None,
        min_turn_silence: int = 128,
        max_turn_silence: int = 1920,
        vad_threshold: float = 0.4,
        on_event: EventCallback | None = None,
        on_wire: EventCallback | None = None,
    ) -> None:
        self.settings = settings
        self.region = region or settings.region
        self.speech_model = speech_model or settings.stt_model
        self.min_turn_silence = min_turn_silence
        self.max_turn_silence = max_turn_silence
        self.vad_threshold = vad_threshold
        self.on_event = on_event
        self.on_wire = on_wire

        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._terminated_event = asyncio.Event()
        self.termination_payload: dict[str, Any] | None = None
        self.session_id: str | None = None
        self.is_connected: bool = False

    def build_url(self) -> str:
        """Build the AssemblyAI Streaming v3 WebSocket URL with connect-time developer levers.

        Connect-time levers (require a new session to change):
          - `speech_model`: `assemblyai-stt-3-7-realtime-agent` ($0.45/hr, semantic turn detection
            and Voice Focus for conversational voice agents)
          - `sample_rate` / `encoding`: fixed 16000 Hz `pcm_s16le` mono to avoid resampling drift
          - `vad_threshold`: speech loudness gate (0.0-1.0); lower catches softer voices, higher
            rejects background noise and speaker bleed

        Levers also updatable LIVE mid-stream via `update_configuration()` (zero reconnect):
          - `min_turn_silence` / `max_turn_silence`: semantic endpointing patience in ms
          - `agent_context`: optional conversational context (off by default for unbiased grading)
        """
        params: dict[str, Any] = {
            "speech_model": self.speech_model,
            "sample_rate": self.settings.stt_sample_rate,
            "encoding": self.settings.stt_encoding,
            "min_turn_silence": self.min_turn_silence,
            "max_turn_silence": self.max_turn_silence,
            "vad_threshold": self.vad_threshold,
        }
        return f"{self.settings.stt_ws_base(self.region)}?{urllib.parse.urlencode(params)}"

    async def connect(self) -> dict[str, Any]:
        """Open the v3 WebSocket, await Begin, and launch the receive loop."""
        url = self.build_url()
        self._ws = await websockets.connect(
            url,
            additional_headers={"Authorization": self.settings.api_key},
            ping_interval=20,
            ping_timeout=20,
        )
        self.is_connected = True
        raw_begin = await self._ws.recv()
        begin = json.loads(raw_begin)
        self.session_id = begin.get("id")
        await self._emit_wire("in", "stt", begin)
        if self.on_event:
            await self.on_event(begin)

        self._recv_task = asyncio.create_task(self._receive_loop())
        return begin

    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Stream raw 16kHz mono pcm_s16le bytes directly to AssemblyAI STT."""
        if not self._ws or not self.is_connected or not pcm_bytes:
            return
        try:
            await self._ws.send(pcm_bytes)
        except websockets.ConnectionClosed:
            self.is_connected = False
        except Exception as exc:
            logger.warning("STT send_audio error: %s", exc)

    async def update_configuration(
        self,
        *,
        agent_context: str | None = None,
        min_turn_silence: int | None = None,
        max_turn_silence: int | None = None,
    ) -> dict[str, Any]:
        """Send a live mid-stream UpdateConfiguration frame without reconnecting."""
        payload: dict[str, Any] = {"type": "UpdateConfiguration"}
        if agent_context is not None:
            # AssemblyAI caps agent_context at 1,750 characters
            payload["agent_context"] = agent_context[:1750]
        if min_turn_silence is not None:
            payload["min_turn_silence"] = min_turn_silence
        if max_turn_silence is not None:
            payload["max_turn_silence"] = max_turn_silence

        if self._ws and self.is_connected:
            try:
                await self._ws.send(json.dumps(payload))
                await self._emit_wire("out", "stt", payload)
            except websockets.ConnectionClosed:
                self.is_connected = False
            except Exception as exc:
                logger.warning("STT update_configuration error: %s", exc)
        return payload

    async def terminate(self) -> dict[str, Any] | None:
        """Gracefully close the STT session so open-socket duration billing stops immediately."""
        if not self._ws:
            return self.termination_payload
        try:
            if self.is_connected:
                term_msg = {"type": "Terminate"}
                await self._ws.send(json.dumps(term_msg))
                await self._emit_wire("out", "stt", term_msg)
                try:
                    await asyncio.wait_for(self._terminated_event.wait(), timeout=3.0)
                except TimeoutError:
                    pass
        except Exception:
            pass
        finally:
            self.is_connected = False
            if self._recv_task and not self._recv_task.done():
                self._recv_task.cancel()
                try:
                    await self._recv_task
                except asyncio.CancelledError:
                    pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        return self.termination_payload

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype in ("Turn", "SpeechStarted", "Termination", "Error"):
                    # Keep wire inspector crisp by logging final turns and control events
                    if mtype != "Turn" or msg.get("end_of_turn"):
                        await self._emit_wire("in", "stt", msg)
                if mtype == "Termination":
                    self.termination_payload = msg
                    self._terminated_event.set()
                if self.on_event:
                    try:
                        await self.on_event(msg)
                    except Exception as cb_exc:
                        logger.exception("STT on_event callback failed: %s", cb_exc)
                if mtype == "Termination":
                    break
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed as closed:
            logger.warning("STT WebSocket closed: code=%s reason=%s", closed.code, closed.reason)
            if self.on_event:
                await self.on_event({"type": "ConnectionClosed", "code": closed.code, "reason": str(closed.reason)})
        except Exception as exc:
            logger.exception("STT receive loop error: %s", exc)
            if self.on_event:
                await self.on_event({"type": "Error", "error": str(exc)})
        finally:
            self.is_connected = False
            self._terminated_event.set()

    async def _emit_wire(self, direction: str, channel: str, payload: dict[str, Any]) -> None:
        if self.on_wire:
            await self.on_wire({"direction": direction, "channel": channel, "payload": payload})
