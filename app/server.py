"""FastAPI entrypoint for the AssemblyAI Language Tutor voice agent.

Clean customer-developer entrypoint:
  - Startup lifespan (shared AssemblyAI LLM Gateway client + clean HTTP teardown)
  - Static UI & config endpoints (`/`, `/api/health`, `/api/config`)
  - Real-time full-duplex WebSocket (`/ws/session`) -> `VoiceAgentSession` (`app/session.py`)
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    AVAILABLE_LLM_MODELS,
    AVAILABLE_TTS_VOICES,
    STT_PRICING_USD_PER_HOUR,
    SUPPORTED_LANGUAGES,
    load_settings,
)
from app.fixtures import load_fixture_list, load_latest_eval
from app.llm_client import AssemblyAILLMClient
from app.pronunciation import STRICTNESS_PRESETS, close_azure_http_client
from app.session import VoiceAgentSession

STATIC_DIR = Path(__file__).resolve().parent / "static"

settings = load_settings()
llm_client: AssemblyAILLMClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize shared LLM Gateway client and close HTTP pools cleanly on shutdown."""
    global llm_client
    llm_client = AssemblyAILLMClient(settings)
    try:
        yield
    finally:
        if llm_client:
            await llm_client.close()
        await close_azure_http_client()


app = FastAPI(title="AssemblyAI Language Tutor Voice Agent", version="0.1.0", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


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
    return JSONResponse(
        {
            "api_key_configured": bool(settings.api_key),
            "default_region": settings.region,
            "default_stt_model": settings.stt_model,
            "stt_models": list(STT_PRICING_USD_PER_HOUR.keys()),
            "stt_pricing_usd_per_hour": STT_PRICING_USD_PER_HOUR,
            "default_min_turn_silence": settings.min_turn_silence,
            "default_max_turn_silence": settings.max_turn_silence,
            "default_vad_threshold": settings.vad_threshold,
            "default_pronunciation_backend": settings.pronunciation_backend,
            "azure_configured": bool(settings.azure_speech_key),
            "azure_region": settings.azure_speech_region,
            "default_pronunciation_strictness": settings.pronunciation_strictness,
            "default_pronunciation_pass_pct": settings.pronunciation_pass_pct,
            "strictness_presets": STRICTNESS_PRESETS,
            "default_llm_model": settings.llm_model,
            "llm_models": AVAILABLE_LLM_MODELS,
            "languages": SUPPORTED_LANGUAGES,
            "tts_voice_id": settings.tts_voice_id,
            "tts_voices": AVAILABLE_TTS_VOICES,
            "tts_sample_rate": settings.tts_sample_rate,
            "stt_sample_rate": settings.stt_sample_rate,
            "idle_timeout_seconds": settings.idle_timeout_seconds,
            "fixtures": load_fixture_list(),
            "latest_eval": load_latest_eval(),
        }
    )


@app.websocket("/ws/session")
async def ws_session(websocket: WebSocket) -> None:
    """Full-duplex WebSocket bridging browser audio/controls to AssemblyAI STT, LLM, and TTS."""
    await websocket.accept()
    assert llm_client is not None
    session = VoiceAgentSession(websocket, settings=settings, llm_client=llm_client)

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
                elif action == "update_levers":
                    await session.update_levers(data)
                elif action == "stream_fixture":
                    await session.stream_fixture(str(data.get("fixture_id", "")))
                elif action == "send_text_turn":
                    await session.send_text_turn(str(data.get("text", "")))
    except WebSocketDisconnect:
        pass
    finally:
        await session.stop(reason="disconnect")
