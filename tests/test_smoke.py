"""Unit tests covering keyterm extraction, telemetry math, audio validation, and FastAPI endpoints."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from app.llm_client import parse_tutor_response
from app.server import app
from app.telemetry import SessionTelemetry, TurnMetrics, percentile
from eval.audio_validator import (
    compute_wer,
    normalize_text,
    target_phrase_captured,
    validate_wav_file,
)


def test_parse_tutor_response_strips_keyterms_tag():
    raw = (
        "To ask for the check in Spanish, say: la cuenta, por favor. "
        "Try repeating that back to me!\n"
        "[KEYTERMS: la cuenta, por favor | la cuenta]"
    )
    spoken, keyterms = parse_tutor_response(raw)
    assert "[KEYTERMS" not in spoken
    assert "la cuenta, por favor" in spoken
    assert keyterms == ["la cuenta, por favor", "la cuenta"]


def test_parse_tutor_response_pipe_separated_phrases():
    raw = (
        "You can say Quisiera una mesa para dos, por favor. Give it a try!\n"
        "[KEYTERMS: Quisiera | una mesa para dos]"
    )
    spoken, keyterms = parse_tutor_response(raw)
    assert spoken == "You can say Quisiera una mesa para dos, por favor. Give it a try!"
    assert keyterms == ["Quisiera", "una mesa para dos"]


def test_telemetry_percentiles_and_unit_economics():
    assert percentile([100.0, 200.0, 300.0], 50) == 200.0
    assert percentile([100.0, 200.0, 300.0, 400.0], 95) == 385.0

    tel = SessionTelemetry(stt_model="assemblyai-stt-3-7-realtime-agent")
    tel.set_server_termination(stt_session_seconds=60.0, tts_chars=120)
    tel.record_turn(
        TurnMetrics(
            turn_index=1,
            transcript="How do I say thank you in Spanish?",
            end_of_turn_confidence=0.96,
            stt_final_ms=72.0,
            llm_ttft_ms=260.0,
            tts_ttfa_ms=180.0,
            voice_to_voice_ms=520.0,
            tts_chars=120,
        )
    )
    snap = tel.snapshot()
    # 1 min of STT-Agent ($0.0075) + 120 chars of TTS-1 ($0.0018) = $0.0093/min -> $9.30 / 1k min
    assert snap["economics"]["projected_usd_per_1k_learner_min"] == 9.3
    assert snap["economics"]["projected_10min_session_usd"] == 0.093
    assert snap["latency_ms"]["voice_to_voice"]["p50"] == 520.0


def test_audio_validator_and_multilingual_wer(tmp_path: Path):
    wav_path = tmp_path / "tone_16k.wav"
    sr = 16000
    samples = [int(8000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr)]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    audit = validate_wav_file(wav_path)
    assert audit.valid is True
    assert audit.sample_rate == 16000
    assert audit.channels == 1

    assert normalize_text("¿Où est la gare?", strip_diacritics=True) == "ou est la gare"
    assert compute_wer("How do you say la cuenta, por favor?", "how do you say la cuenta por favor") == 0.0
    matched, total = target_phrase_captured("Wait how do I ask ou est la gare in French", ["où est la gare"])
    assert (matched, total) == (1, 1)


def test_fastapi_health_and_config_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        data = r_cfg.json()
        assert "Spanish" in data["languages"]
        assert "assemblyai-stt-3-7-realtime-agent" in data["stt_models"]
