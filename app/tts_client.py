"""Direct AssemblyAI-TTS-1 Streaming WebSocket client with WordBoundaries and Cancel barge-in."""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

from app.config import Region, Settings

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


class AssemblyAITTSClient:
    """Async client for AssemblyAI-TTS-1 streaming WebSocket API (US and EU endpoints)."""

    def __init__(
        self,
        settings: Settings,
        *,
        region: Region | None = None,
        voice_id: str | None = None,
        on_event: EventCallback | None = None,
        on_wire: EventCallback | None = None,
    ) -> None:
        self.settings = settings
        self.region = region or settings.region
        self.voice_id = voice_id or settings.tts_voice_id
        self.on_event = on_event
        self.on_wire = on_wire

        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._terminated_event = asyncio.Event()
        self.termination_payload: dict[str, Any] | None = None
        self.session_id: str | None = None
        self.is_connected: bool = False
        self._flush_counter: int = 0

    def build_url(self) -> str:
        params = {
            "voice_id": self.voice_id,
            "sample_rate": self.settings.tts_sample_rate,
            "encoding": self.settings.tts_encoding,
            "word_boundaries": "true",
        }
        return f"{self.settings.tts_ws_base(self.region)}?{urllib.parse.urlencode(params)}"

    async def connect(self) -> dict[str, Any]:
        """Connect to AssemblyAI-TTS-1 WebSocket and await Begin frame."""
        url = self.build_url()
        self._ws = await websockets.connect(
            url,
            additional_headers={"Authorization": self.settings.api_key},
            ping_interval=20,
            ping_timeout=20,
        )
        self.is_connected = True
        begin = json.loads(await self._ws.recv())
        self.session_id = begin.get("id")
        await self._emit_wire("in", "tts", begin)
        if self.on_event:
            await self.on_event(begin)

        self._recv_task = asyncio.create_task(self._receive_loop())
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        return begin

    async def generate(self, text: str) -> None:
        """Push a spoken text chunk into TTS generation."""
        if not self._ws or not self.is_connected or not text:
            return
        payload = {"type": "Generate", "text": text}
        await self._ws.send(json.dumps(payload))
        await self._emit_wire("out", "tts", payload)

    async def flush(self) -> int:
        """Finalize the current utterance buffer and trigger FlushDone + WordBoundaries."""
        flush_id = self._flush_counter
        self._flush_counter += 1
        if self._ws and self.is_connected:
            payload = {"type": "Flush", "flush_id": flush_id}
            await self._ws.send(json.dumps(payload))
            await self._emit_wire("out", "tts", payload)
        return flush_id

    async def cancel(self) -> None:
        """Cancel in-flight audio synthesis immediately (barge-in)."""
        if self._ws and self.is_connected:
            payload = {"type": "Cancel"}
            await self._ws.send(json.dumps(payload))
            await self._emit_wire("out", "tts", payload)

    async def terminate(self) -> dict[str, Any] | None:
        """Gracefully terminate the TTS WebSocket and collect final character billing metadata."""
        if not self._ws:
            return self.termination_payload
        try:
            if self.is_connected:
                term_msg = {"type": "Terminate"}
                await self._ws.send(json.dumps(term_msg))
                await self._emit_wire("out", "tts", term_msg)
                try:
                    await asyncio.wait_for(self._terminated_event.wait(), timeout=3.0)
                except TimeoutError:
                    pass
        except Exception:
            pass
        finally:
            self.is_connected = False
            for task in (self._keepalive_task, self._recv_task):
                if task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        return self.termination_payload

    async def _keepalive_loop(self) -> None:
        """Send periodic KeepAlive frames while the learner is listening or speaking."""
        try:
            while self.is_connected and self._ws:
                await asyncio.sleep(30)
                if self.is_connected and self._ws:
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype != "Audio":
                    await self._emit_wire("in", "tts", msg)
                if mtype == "Termination":
                    self.termination_payload = msg
                    self._terminated_event.set()
                if self.on_event:
                    await self.on_event(msg)
                if mtype == "Termination":
                    break
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed:
            pass
        except Exception as exc:
            if self.on_event:
                await self.on_event({"type": "Error", "error": str(exc)})
        finally:
            self.is_connected = False
            self._terminated_event.set()

    async def _emit_wire(self, direction: str, channel: str, payload: dict[str, Any]) -> None:
        if self.on_wire:
            await self.on_wire({"direction": direction, "channel": channel, "payload": payload})
