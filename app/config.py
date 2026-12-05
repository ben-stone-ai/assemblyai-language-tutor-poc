"""Developer Levers, Verified 2026 AssemblyAI Endpoints, and Unit-Economics Constants.

This file is the single place to inspect and tune every AssemblyAI lever exposed by this
reference voice agent. Each lever below documents:
  - What it controls on the AssemblyAI API
  - Whether it applies at WebSocket connect time or LIVE mid-stream (via UpdateConfiguration)
  - The latency, accuracy, or unit-economics trade-off to evaluate with customers

Quick Lever Map (STT + LLM Gateway + TTS on one ASSEMBLYAI_API_KEY):
  1. STT Model Tier (`STT_MODEL`)          -> Connect-time | Accuracy/turn intelligence vs. $/hr
  2. Data Residency (`ASSEMBLYAI_REGION`)  -> Connect-time | EU GDPR (AWS EU) vs. US endpoints
  3. Turn Endpointing (`MIN/MAX_TURN_...`) -> LIVE + Connect | Hesitation tolerance vs. turn speed
  4. Speech Gate (`VAD_THRESHOLD`)         -> Connect-time | Noise rejection vs. quiet speech pickup
  5. Agent Context (`agent_context`)       -> LIVE mid-stream | Optional tutor context (OFF by default for unbiased grading)
  6. LLM Gateway Model (`LLM_MODEL`)       -> Per-turn | Pedagogical nuance vs. lowest TTFT
  7. TTS Voice (`TTS_VOICE_ID`)            -> Connect-time | Built-in or instant cloned voice ID
  8. Idle Guard (`IDLE_TIMEOUT_SECONDS`)   -> Runtime | Closes idle sockets to stop session billing
"""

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
PronunciationBackend = Literal["lexical", "azure"]

# =============================================================================
# 1. SPEECH-TO-TEXT LEVERS (AssemblyAI Streaming v3 WebSocket)
# =============================================================================

# STT Model (connect-time query param: `speech_model`)
# Fixed to `assemblyai-stt-3-7-realtime-agent` ($0.45/hr = $0.0075/min):
# Built for conversational voice agents where an LLM/TTS loop triggers on `end_of_turn`.
# Provides hybrid acoustic + semantic endpointing, entity-aware pause holding, configurable
# turn-silence thresholds, Voice Focus, and 32-language detection + code-switching.
# (`assemblyai-stt-3-7-realtime` is intentionally excluded: it targets human-read captions
# and notetakers and ignores voice-agent turn-detection parameters.)
DEFAULT_STT_MODEL: str = "assemblyai-stt-3-7-realtime-agent"
STT_PRICING_USD_PER_HOUR: dict[str, float] = {
    "assemblyai-stt-3-7-realtime-agent": 0.45,  # $0.0075 / min
}

# Lever: Semantic Endpointing (connect-time AND live mid-stream via `UpdateConfiguration`)
# Official AssemblyAI `assemblyai-stt-3-7-realtime-agent` turn-detection presets:
#   - `min_latency`  : min_turn_silence=128ms, max_turn_silence=640ms  (fast Q&A / confirmations)
#   - `balanced`     : min_turn_silence=128ms, max_turn_silence=1280ms (general voice agents)
#   - `max_accuracy` : min_turn_silence=512ms, max_turn_silence=2560ms (slow / complex dictation)
#
# Language-tutor tuning (128ms / 1920ms):
# - `min_turn_silence` (128ms): Matches AssemblyAI's `balanced` preset so semantically complete
#     questions and confident repeat-backs finalize with minimal latency.
# - `max_turn_silence` (1920ms): Raised halfway toward `max_accuracy` (2560ms) so when a learner
#     hesitates mid-phrase searching for a foreign word, semantic endpointing holds the turn open
#     instead of cutting them off prematurely.
DEFAULT_MIN_TURN_SILENCE_MS: int = 128
DEFAULT_MAX_TURN_SILENCE_MS: int = 1920

# Lever: VAD Speech Threshold (connect-time query param: `vad_threshold`, range 0.0 - 1.0)
# Controls how confident the audio gate must be to count sound as speech (also triggers
# `SpeechStarted` barge-in). AssemblyAI's native default is 0.30 (align external VAD such as
# LiveKit/Pipecat Silero to 0.30 when using STT-driven turn detection). Defaulting to 0.40 here
# adds light protection against browser laptop-speaker bleed and room noise.
DEFAULT_VAD_THRESHOLD: float = 0.40

# Audio wire contract (fixed to avoid resampling distortion across browsers & eval clips)
DEFAULT_STT_SAMPLE_RATE: int = 16000
DEFAULT_STT_ENCODING: str = "pcm_s16le"

# =============================================================================
# 2. TEXT-TO-SPEECH LEVERS (AssemblyAI-TTS-1 Streaming v1 WebSocket)
# =============================================================================

# Lever: TTS Voice (`voice_id`, connect-time query param)
# Works with built-in multilingual voices OR any instant-cloned voice ID at the exact same
# $15 / 1M characters rate (~$0.0018/min at typical 120 chars/min tutor speech).
DEFAULT_TTS_VOICE_ID: str = "aai-kyla"
AVAILABLE_TTS_VOICES: list[dict[str, str]] = [
    {"id": "aai-kyla", "label": "Kyla (Default Multilingual Tutor)"},
    {"id": "aai-audrey", "label": "Audrey (Warm Conversational)"},
    {"id": "aai-steven", "label": "Steven (Clear Instructional)"},
]
TTS_PRICING_USD_PER_1M_CHARS: float = 15.0  # AssemblyAI-TTS-1 ($15 / 1M chars)
DEFAULT_TTS_SAMPLE_RATE: int = 24000
DEFAULT_TTS_ENCODING: str = "pcm_s16le"

# Verified AssemblyAI-TTS-1 launch languages (all handled cross-lingually by one voice)
SUPPORTED_LANGUAGES: list[str] = [
    "Spanish",
    "French",
    "German",
    "Italian",
    "Portuguese",
]

# =============================================================================
# 3. LLM GATEWAY LEVERS (Single ASSEMBLYAI_API_KEY)
# =============================================================================

# Lever: Reasoning Model (`LLM_MODEL`, selectable per turn)
# - `gemma-4-31b`: Stronger bilingual coaching & mistake correction on repeat-backs.
# - `qwen3.5-4b-32k-fast`: Ultra-low TTFT for latency-first benchmarks.
DEFAULT_LLM_MODEL: str = "gemma-4-31b"
DEFAULT_LLM_BASE_URL: str = "https://llm-gateway.assemblyai.com/v1"
AVAILABLE_LLM_MODELS: list[str] = [
    "gemma-4-31b",
    "qwen3.5-4b-32k-fast",
]
# Verified AssemblyAI LLM Gateway pay-as-you-go rates (USD per 1M tokens, zero markup)
LLM_PRICING_USD_PER_1M_TOKENS: dict[str, dict[str, float]] = {
    "gemma-4-31b": {"input": 0.14, "output": 0.40},
    "qwen3.5-4b-32k-fast": {"input": 0.10, "output": 0.50},
}
# Optional Azure AI Speech Pronunciation Assessment Standard S0 PAYGO rate
# ($1.00/hr base Real-Time STT + $0.30/hr Pronunciation Assessment add-on, billed per second)
AZURE_PRONUNCIATION_USD_PER_HOUR: float = 1.30

# =============================================================================
# 4. DATA RESIDENCY & BILLING SAFETY LEVERS
# =============================================================================

# Lever: Region (`ASSEMBLYAI_REGION`: "eu" | "us")
# EU routes both STT and TTS to dedicated AWS EU endpoints (`streaming.eu.assemblyai.com`,
# `tts.eu.assemblyai.com`) with automatic no-training for GDPR compliance.
DEFAULT_REGION: Region = "eu"

# Lever: Optional Attempt Grading Backend (`PRONUNCIATION_BACKEND`, pluggable sidecar)
# - "lexical" (Quickstart default, zero extra installs/keys): word-by-word lexical match
#     against AssemblyAI's unbiased transcript (no noisy STT confidence gating).
# - "azure" (Production Gold Standard, requires AZURE_SPEECH_KEY + AZURE_SPEECH_REGION):
#     Direct REST call to Azure Speech Pronunciation Assessment (~250-400ms, 5 hrs/mo free)
#     returning deterministic per-word and per-phoneme IPA accuracy scores.
DEFAULT_PRONUNCIATION_BACKEND: PronunciationBackend = "lexical"
DEFAULT_PRONUNCIATION_STRICTNESS: str = "balanced"
DEFAULT_PRONUNCIATION_PASS_PCT: int = 70
DEFAULT_AZURE_SPEECH_REGION: str = "uksouth"

# Lever: Idle Socket Watchdog (`IDLE_TIMEOUT_SECONDS`)
# AssemblyAI streaming STT bills by open WebSocket session duration. Auto-sending
# `{"type": "Terminate"}` after inactivity stops idle browser tabs from burning margin.
DEFAULT_IDLE_TIMEOUT_SECONDS: int = 90


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the reference language-learning voice agent."""

    api_key: str
    region: Region = DEFAULT_REGION
    stt_model: str = DEFAULT_STT_MODEL
    stt_sample_rate: int = DEFAULT_STT_SAMPLE_RATE
    stt_encoding: str = DEFAULT_STT_ENCODING
    min_turn_silence: int = DEFAULT_MIN_TURN_SILENCE_MS
    max_turn_silence: int = DEFAULT_MAX_TURN_SILENCE_MS
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    tts_voice_id: str = DEFAULT_TTS_VOICE_ID
    tts_sample_rate: int = DEFAULT_TTS_SAMPLE_RATE
    tts_encoding: str = DEFAULT_TTS_ENCODING
    llm_model: str = DEFAULT_LLM_MODEL
    pronunciation_backend: PronunciationBackend = DEFAULT_PRONUNCIATION_BACKEND
    pronunciation_strictness: str = DEFAULT_PRONUNCIATION_STRICTNESS
    pronunciation_pass_pct: int = DEFAULT_PRONUNCIATION_PASS_PCT
    azure_speech_key: str = ""
    azure_speech_region: str = DEFAULT_AZURE_SPEECH_REGION
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS

    def stt_ws_base(self, region: Region | None = None) -> str:
        active = region or self.region
        host = "streaming.eu.assemblyai.com" if active == "eu" else "streaming.assemblyai.com"
        return f"wss://{host}/v3/ws"

    def tts_ws_base(self, region: Region | None = None) -> str:
        active = region or self.region
        host = "tts.eu.assemblyai.com" if active == "eu" else "tts.us.assemblyai.com"
        return f"wss://{host}/v1/ws"


def load_settings() -> Settings:
    """Load settings from environment variables with documented defaults."""
    api_key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    region_raw = os.environ.get("ASSEMBLYAI_REGION", DEFAULT_REGION).strip().lower()
    region: Region = "us" if region_raw == "us" else "eu"
    azure_key = os.environ.get("AZURE_SPEECH_KEY", "").strip()
    azure_region = os.environ.get("AZURE_SPEECH_REGION", DEFAULT_AZURE_SPEECH_REGION).strip().lower() or DEFAULT_AZURE_SPEECH_REGION
    backend_env = os.environ.get("PRONUNCIATION_BACKEND", "").strip().lower()
    if backend_env in ("lexical", "azure"):
        pron_backend: PronunciationBackend = backend_env  # type: ignore[assignment]
    elif azure_key:
        pron_backend = "azure"
    else:
        pron_backend = DEFAULT_PRONUNCIATION_BACKEND
    return Settings(
        api_key=api_key,
        region=region,
        stt_model=os.environ.get("STT_MODEL", DEFAULT_STT_MODEL).strip(),
        min_turn_silence=int(os.environ.get("MIN_TURN_SILENCE_MS", str(DEFAULT_MIN_TURN_SILENCE_MS))),
        max_turn_silence=int(os.environ.get("MAX_TURN_SILENCE_MS", str(DEFAULT_MAX_TURN_SILENCE_MS))),
        vad_threshold=float(os.environ.get("VAD_THRESHOLD", str(DEFAULT_VAD_THRESHOLD))),
        tts_voice_id=os.environ.get("TTS_VOICE_ID", DEFAULT_TTS_VOICE_ID).strip(),
        llm_model=os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL).strip(),
        pronunciation_backend=pron_backend,
        pronunciation_strictness=os.environ.get(
            "PRONUNCIATION_STRICTNESS", DEFAULT_PRONUNCIATION_STRICTNESS
        ).strip().lower(),
        pronunciation_pass_pct=int(
            os.environ.get("PRONUNCIATION_PASS_PCT", str(DEFAULT_PRONUNCIATION_PASS_PCT))
        ),
        azure_speech_key=azure_key,
        azure_speech_region=azure_region,
        idle_timeout_seconds=int(
            os.environ.get("IDLE_TIMEOUT_SECONDS", str(DEFAULT_IDLE_TIMEOUT_SECONDS))
        ),
    )
