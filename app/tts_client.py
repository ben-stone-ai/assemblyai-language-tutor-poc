"""Direct AssemblyAI-TTS-1 Streaming WebSocket client with dual-language support and Cancel barge-in."""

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

logger = logging.getLogger("aai.tts")
EventCallback = Callable[[dict[str, Any]], Awaitable[None]]

# Verified AssemblyAI-TTS-1 session language parameter values (full lowercase English names)
TTS_LANGUAGE_NAMES: dict[str, str] = {
    "en": "english",
    "english": "english",
    "es": "spanish",
    "spanish": "spanish",
    "fr": "french",
    "french": "french",
    "de": "german",
    "german": "german",
    "it": "italian",
    "italian": "italian",
    "pt": "portuguese",
    "portuguese": "portuguese",
}


class AssemblyAITTSClient:
    """Async client for AssemblyAI-TTS-1 streaming WebSocket API (US and EU endpoints)."""

    def __init__(
        self,
        settings: Settings,
        *,
        region: Region | None = None,
        voice_id: str | None = None,
        language: str | None = None,
        channel_label: str = "tts",
        on_event: EventCallback | None = None,
        on_wire: EventCallback | None = None,
    ) -> None:
        self.settings = settings
        self.region = region or settings.region
        self.voice_id = voice_id or settings.tts_voice_id
        self.language = (
            TTS_LANGUAGE_NAMES.get(language.strip().lower(), language.strip().lower())
            if language
            else None
        )
        self.channel_label = channel_label
        self.on_event = on_event
        self.on_wire = on_wire

        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._terminated_event = asyncio.Event()
        self._flush_done_event = asyncio.Event()
        self.termination_payload: dict[str, Any] | None = None
        self.session_id: str | None = None
        self.is_connected: bool = False
        self._flush_counter: int = 0

    def build_url(self) -> str:
        """Build the AssemblyAI-TTS-1 streaming WebSocket URL with connect-time levers.

        Levers:
          - `voice_id`: Built-in multilingual voice (e.g. `aai-kyla`) OR an instant cloned voice ID
            at the same $15 / 1M characters rate across EN/ES/FR/DE/IT/PT.
          - `language`: Full lowercase language name (`english`, `spanish`, `french`, `german`,
            `italian`, `portuguese`). Fixed per TTS WebSocket session; because TTS-1 bills per
            character with zero per-socket fees, bilingual tutoring keeps two prewarmed sockets
            (English + target language) on the same `voice_id` for authentic native accents.
          - `region` (via host): `tts.eu.assemblyai.com` (EU GDPR) vs `tts.us.assemblyai.com`.
        """
        params: dict[str, Any] = {
            "voice_id": self.voice_id,
            "sample_rate": self.settings.tts_sample_rate,
            "encoding": self.settings.tts_encoding,
            "word_boundaries": "false",
        }
        if self.language:
            params["language"] = self.language
        return f"{self.settings.tts_ws_base(self.region)}?{urllib.parse.urlencode(params)}"

    async def connect(self) -> dict[str, Any]:
        """Connect to AssemblyAI-TTS-1 WebSocket and await Begin frame."""
        for task in (self._keepalive_task, self._recv_task):
            if task and not task.done():
                task.cancel()
        self._terminated_event.clear()
        self._flush_done_event.clear()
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
        await self._emit_wire("in", self.channel_label, begin)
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
        try:
            await self._ws.send(json.dumps(payload))
            await self._emit_wire("out", self.channel_label, payload)
        except websockets.ConnectionClosed:
            self.is_connected = False
            self._flush_done_event.set()
        except Exception as exc:
            logger.warning("TTS (%s) generate error: %s", self.channel_label, exc)

    async def flush(self) -> int:
        """Finalize the current utterance buffer and trigger FlushDone."""
        flush_id = self._flush_counter
        self._flush_counter += 1
        self._flush_done_event.clear()
        if self._ws and self.is_connected:
            payload = {"type": "Flush", "flush_id": flush_id}
            try:
                await self._ws.send(json.dumps(payload))
                await self._emit_wire("out", self.channel_label, payload)
            except websockets.ConnectionClosed:
                self.is_connected = False
                self._flush_done_event.set()
            except Exception as exc:
                logger.warning("TTS (%s) flush error: %s", self.channel_label, exc)
                self._flush_done_event.set()
        else:
            self._flush_done_event.set()
        return flush_id

    async def flush_and_wait(self, timeout: float = 8.0) -> int:
        """Send Flush and await FlushDone so cross-lingual segments play in exact order."""
        flush_id = await self.flush()
        if self._ws and self.is_connected:
            try:
                await asyncio.wait_for(self._flush_done_event.wait(), timeout=timeout)
            except TimeoutError:
                logger.warning("TTS (%s) flush_and_wait timed out after %.1fs", self.channel_label, timeout)
        return flush_id

    async def cancel(self) -> None:
        """Cancel in-flight audio synthesis immediately (barge-in)."""
        self._flush_done_event.set()
        if self._ws and self.is_connected:
            payload = {"type": "Cancel"}
            try:
                await self._ws.send(json.dumps(payload))
                await self._emit_wire("out", self.channel_label, payload)
            except websockets.ConnectionClosed:
                self.is_connected = False
            except Exception as exc:
                logger.warning("TTS (%s) cancel error: %s", self.channel_label, exc)

    async def terminate(self) -> dict[str, Any] | None:
        """Gracefully terminate the TTS WebSocket and collect final character billing metadata."""
        self._flush_done_event.set()
        if not self._ws:
            return self.termination_payload
        try:
            if self.is_connected:
                term_msg = {"type": "Terminate"}
                await self._ws.send(json.dumps(term_msg))
                await self._emit_wire("out", self.channel_label, term_msg)
                try:
                    await asyncio.wait_for(self._terminated_event.wait(), timeout=3.0)
                except TimeoutError:
                    pass
        except Exception:
            pass
        finally:
            self.is_connected = False
            self._flush_done_event.set()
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
                    await self._emit_wire("in", self.channel_label, msg)
                if mtype in ("FlushDone", "Error"):
                    self._flush_done_event.set()
                if mtype == "Termination":
                    self.termination_payload = msg
                    self._flush_done_event.set()
                    self._terminated_event.set()
                if self.on_event:
                    try:
                        await self.on_event(msg)
                    except Exception as cb_exc:
                        logger.exception("TTS (%s) on_event error: %s", self.channel_label, cb_exc)
                if mtype == "Termination":
                    break
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed as closed:
            logger.warning("TTS (%s) WebSocket closed: code=%s reason=%s", self.channel_label, closed.code, closed.reason)
        except Exception as exc:
            logger.exception("TTS (%s) receive loop error: %s", self.channel_label, exc)
            if self.on_event:
                await self.on_event({"type": "Error", "error": str(exc)})
        finally:
            self.is_connected = False
            self._flush_done_event.set()
            self._terminated_event.set()

    async def _emit_wire(self, direction: str, channel: str, payload: dict[str, Any]) -> None:
        if self.on_wire:
            await self.on_wire({"direction": direction, "channel": channel, "payload": payload})
