"""Central configuration, verified 2026 AssemblyAI endpoints, and unit-economics constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load poc/.env if present (never committed to Git)
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)

Region = Literal["eu", "us"]

# Verified 2026 AssemblyAI pricing constants (USD)
STT_PRICING_USD_PER_HOUR: dict[str, float] = {
    "assemblyai-stt-3-7-realtime-agent": 0.45,  # $0.0075 / min
    "assemblyai-stt-3-7-realtime": 0.30,  # $0.0050 / min
}
TTS_PRICING_USD_PER_1M_CHARS: float = 15.0  # AssemblyAI-TTS-1 ($15 / 1M chars)

# Verified AssemblyAI-TTS-1 launch languages
SUPPORTED_LANGUAGES: list[str] = [
    "Spanish",
    "French",
    "German",
    "Italian",
    "Portuguese",
]

# Fast models verified on AssemblyAI LLM Gateway
AVAILABLE_LLM_MODELS: list[str] = [
    "qwen3.5-4b-32k-fast",
    "gemma-4-31b",
]


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the reference language-learning voice agent."""

    api_key: str
    region: Region = "eu"
    stt_model: str = "assemblyai-stt-3-7-realtime-agent"
    stt_sample_rate: int = 16000
    stt_encoding: str = "pcm_s16le"
    tts_voice_id: str = "aai-kyla"
    tts_sample_rate: int = 24000
    tts_encoding: str = "pcm_s16le"
    llm_model: str = "qwen3.5-4b-32k-fast"
    llm_base_url: str = "https://llm-gateway.assemblyai.com/v1"
    llm_api_key: str = ""
    idle_timeout_seconds: int = 90

    @property
    def effective_llm_api_key(self) -> str:
        """Defaults to the single ASSEMBLYAI_API_KEY unless BYO-LLM key is set."""
        return self.llm_api_key or self.api_key

    def stt_ws_base(self, region: Region | None = None) -> str:
        active = region or self.region
        host = "streaming.eu.assemblyai.com" if active == "eu" else "streaming.assemblyai.com"
        return f"wss://{host}/v3/ws"

    def tts_ws_base(self, region: Region | None = None) -> str:
        active = region or self.region
        host = "tts.eu.assemblyai.com" if active == "eu" else "tts.us.assemblyai.com"
        return f"wss://{host}/v1/ws"


def load_settings() -> Settings:
    """Load settings from environment variables."""
    api_key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    region_raw = os.environ.get("ASSEMBLYAI_REGION", "eu").strip().lower()
    region: Region = "us" if region_raw == "us" else "eu"
    return Settings(
        api_key=api_key,
        region=region,
        stt_model=os.environ.get("STT_MODEL", "assemblyai-stt-3-7-realtime-agent").strip(),
        tts_voice_id=os.environ.get("TTS_VOICE_ID", "aai-kyla").strip(),
        llm_model=os.environ.get("LLM_MODEL", "qwen3.5-4b-32k-fast").strip(),
        llm_base_url=os.environ.get(
            "LLM_BASE_URL", "https://llm-gateway.assemblyai.com/v1"
        ).strip(),
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
        idle_timeout_seconds=int(os.environ.get("IDLE_TIMEOUT_SECONDS", "90")),
    )
