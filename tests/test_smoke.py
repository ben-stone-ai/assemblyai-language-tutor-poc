"""Unit tests covering structured JSON tutor parsing, pronunciation math, telemetry, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from app.llm_client import build_tutor_system_prompt, parse_tutor_json
from app.pronunciation import (
    assess_pronunciation,
    build_azure_assessment_header,
    looks_like_attempt,
    parse_azure_pronunciation_response,
    pcm_to_wav_bytes,
    score_pronunciation_async,
)
from app.server import app
from app.telemetry import SessionTelemetry, TurnMetrics, percentile
from eval.audio_validator import (
    compute_wer,
    normalize_text,
    target_phrase_captured,
    trim_trailing_silence,
    validate_wav_file,
)


def test_parse_tutor_json_bilingual_segments_and_metadata():
    raw = json.dumps(
        {
            "is_attempt": False,
            "segments": [
                {"lang": "english", "text": "To ask for the check in Spanish, say:"},
                {"lang": "target", "text": "la cuenta, por favor."},
                {"lang": "english", "text": "Try repeating that back to me!"},
            ],
            "english_phrase": "The check, please",
            "target_phrase": "la cuenta, por favor",
        }
    )
    reply = parse_tutor_json(raw)
    assert reply.is_attempt is False
    assert reply.english_phrase == "The check, please"
    assert reply.target_phrase == "la cuenta, por favor"
    assert reply.segments == [
        ("english", "To ask for the check in Spanish, say:"),
        ("target", "la cuenta, por favor."),
        ("english", "Try repeating that back to me!"),
    ]
    assert "la cuenta, por favor" in reply.spoken_text


def test_parse_tutor_json_fenced_and_ipa_slash_sanitization():
    raw = (
        "```json\n"
        '{"is_attempt": true, "segments": ['
        '{"lang": "english", "text": "Soften the R sound /ʁ/ in"}, '
        '{"lang": "target", "text": "le réveil."}'
        '], "english_phrase": "Alarm clock", "target_phrase": "le réveil"}\n'
        "```"
    )
    reply = parse_tutor_json(raw)
    assert reply.is_attempt is True
    assert "/ʁ/" not in reply.spoken_text
    assert reply.segments == [
        ("english", "Soften the R sound in"),
        ("target", "le réveil."),
    ]
    assert reply.target_phrase == "le réveil"


def test_parse_tutor_json_pass_clears_target_and_no_repeat_prompt():
    raw = json.dumps(
        {
            "is_attempt": True,
            "segments": [
                {"lang": "english", "text": "Spot on! You nailed"},
                {"lang": "target", "text": "baja el volumen."},
                {"lang": "english", "text": "What phrase would you like to learn next?"},
            ],
            "english_phrase": None,
            "target_phrase": None,
        }
    )
    reply = parse_tutor_json(raw)
    assert reply.is_attempt is True
    assert reply.target_phrase is None
    assert reply.english_phrase is None

    prompt = build_tutor_system_prompt("Spanish", already_taught=["baja el volumen", "¿dónde está el baño?"])
    assert "Already practiced this session" in prompt
    assert "¿dónde está el baño?" in prompt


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

    # Trailing silence trimming leaves voiced audio + small pad so ForceEndpoint fires at end of speech
    voiced = struct.pack("<1600h", *([4000] * 1600))  # 100ms voiced
    silent = b"\x00" * (16000 * 2)  # 1.0s trailing silence
    trimmed = trim_trailing_silence(voiced + silent, sample_rate=16000, pad_ms=20)
    assert len(trimmed) == (100 + 20) * 32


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
        assert "assemblyai-stt-3-7-realtime" not in data["stt_models"]
        assert data["default_min_turn_silence"] == 128
        assert data["default_max_turn_silence"] == 1920
        assert data["default_vad_threshold"] == 0.4
        assert data["default_pronunciation_strictness"] == "balanced"
        assert data["default_pronunciation_pass_pct"] == 70
        assert len(data["tts_voices"]) >= 1


def test_pronunciation_lexical_and_wav_wrapping():
    # 1. Exact lexical match passes even on strict
    clean = assess_pronunciation(
        expected_phrase="sube el volumen",
        heard_transcript="Sube el volumen.",
        strictness="strict",
    )
    assert clean.verdict == "PASS"
    assert clean.closeness_pct == 100
    assert clean.stars == 3

    # 2. Wrong phrase must NEVER pass
    wrong = assess_pronunciation(
        expected_phrase="dépêche-toi",
        heard_transcript="bonjour",
        strictness="lenient",
    )
    assert wrong.verdict == "MISSED_RETRY"

    # 3. Long phrase missing even 1 word MUST NOT pass
    missing_one = assess_pronunciation(
        expected_phrase="Quisiera una mesa para dos, por favor",
        heard_transcript="Quisiera una mesa para por favor",
        strictness="balanced",
    )
    assert missing_one.verdict == "CLOSE_RETRY"
    assert "dos" in missing_one.missing_words

    # 4. Whole-turn WAV wrapping and lexical async scorer
    wav_bytes = pcm_to_wav_bytes(b"\x01\x00" * 16000, sample_rate=16000)
    assert wav_bytes[:4] == b"RIFF"

    res = asyncio.run(
        score_pronunciation_async(
            expected_phrase="la cuenta",
            heard_transcript="la cuenta",
            turn_pcm=None,
            backend="lexical",
            strictness="balanced",
        )
    )
    assert res.verdict == "PASS"
    assert res.backend == "lexical"


def test_azure_pronunciation_assessment_parsing_and_single_word_floor():
    import base64

    header_b64 = build_azure_assessment_header("¿dónde está el baño?")
    decoded = json.loads(base64.b64decode(header_b64).decode("utf-8"))
    assert decoded["ReferenceText"] == "¿dónde está el baño?"
    assert decoded["Granularity"] == "Phoneme"
    assert decoded["PhonemeAlphabet"] == "IPA"

    base = assess_pronunciation(
        expected_phrase="baja el volumen",
        heard_transcript="baja el volumen",
        strictness="balanced",
    )

    # 1. Clean native-like pronunciation passes
    clean_payload = {
        "RecognitionStatus": "Success",
        "NBest": [
            {
                "PronunciationAssessment": {
                    "AccuracyScore": 91.0,
                    "FluencyScore": 94.0,
                    "CompletenessScore": 100.0,
                    "PronScore": 92.0,
                },
                "Words": [
                    {"Word": "baja", "PronunciationAssessment": {"AccuracyScore": 89.0, "ErrorType": "None"}, "Phonemes": []},
                    {"Word": "el", "PronunciationAssessment": {"AccuracyScore": 95.0, "ErrorType": "None"}, "Phonemes": []},
                    {"Word": "volumen", "PronunciationAssessment": {"AccuracyScore": 90.0, "ErrorType": "None"}, "Phonemes": []},
                ],
            }
        ],
    }
    clean_res = parse_azure_pronunciation_response(clean_payload, base=base, latency_ms=280.0)
    assert clean_res is not None
    assert clean_res.backend == "azure"
    assert clean_res.verdict == "PASS"
    assert clean_res.stars == 3
    assert len(clean_res.word_scores) == 3

    # 2. Single mispronounced word (e.g. hard English J in "baja") blocks PASS even when other words are 95%+
    hard_j_payload = {
        "RecognitionStatus": "Success",
        "NBest": [
            {
                "PronunciationAssessment": {
                    "AccuracyScore": 77.0,
                    "FluencyScore": 90.0,
                    "CompletenessScore": 100.0,
                    "PronScore": 81.0,
                },
                "Words": [
                    {
                        "Word": "baja",
                        "PronunciationAssessment": {"AccuracyScore": 38.0, "ErrorType": "Mispronunciation"},
                        "Phonemes": [
                            {"Phoneme": "b", "PronunciationAssessment": {"AccuracyScore": 92.0}},
                            {"Phoneme": "a", "PronunciationAssessment": {"AccuracyScore": 88.0}},
                            {"Phoneme": "x", "PronunciationAssessment": {"AccuracyScore": 14.0}},
                            {"Phoneme": "a", "PronunciationAssessment": {"AccuracyScore": 85.0}},
                        ],
                    },
                    {"Word": "el", "PronunciationAssessment": {"AccuracyScore": 96.0, "ErrorType": "None"}, "Phonemes": []},
                    {"Word": "volumen", "PronunciationAssessment": {"AccuracyScore": 94.0, "ErrorType": "None"}, "Phonemes": []},
                ],
            }
        ],
    }
    hard_j_res = parse_azure_pronunciation_response(hard_j_payload, base=base, latency_ms=310.0)
    assert hard_j_res is not None
    assert hard_j_res.verdict == "CLOSE_RETRY"
    assert hard_j_res.closeness_pct <= 55
    note = hard_j_res.to_llm_note()
    assert 'backend="azure"' in note
    assert "baja:38%" in note
    assert "x=14%" in note

    # 3. Missing Azure key gracefully falls back to lexical without crashing
    fallback_res = asyncio.run(
        score_pronunciation_async(
            expected_phrase="baja el volumen",
            heard_transcript="baja el volumen",
            turn_pcm=b"\x01\x00" * 16000,
            backend="azure",
            azure_speech_key="",
        )
    )
    assert fallback_res.backend == "lexical"
    assert fallback_res.fallback_reason and "AZURE_SPEECH_KEY" in fallback_res.fallback_reason


def test_session_sample_locked_ring_buffer_never_clips_first_word():
    from app.config import Settings
    from app.session import VoiceAgentSession

    # Simulate 20 seconds of streamed 16kHz PCM where each 100ms chunk is tagged with its chunk index
    sess = VoiceAgentSession(browser_ws=None, settings=Settings(api_key="test"), llm_client=None)  # type: ignore[arg-type]
    for sec_tenth in range(200):  # 20.0s total (exceeds 15s ring buffer to test wraparound!)
        chunk = struct.pack("<1600h", *([sec_tenth] * 1600))
        sess._audio_ring.extend(chunk)
        sess._stream_bytes_sent += len(chunk)
        if len(sess._audio_ring) > sess._max_ring_bytes:
            del sess._audio_ring[: len(sess._audio_ring) - sess._max_ring_bytes]

    # Turn started at 17,000ms (chunk 170) and ended at 18,500ms (chunk 185)
    # With 300ms padding on each end -> exact slice [16,700ms, 18,800ms] = 2,100ms (67,200 bytes)
    pcm = sess._extract_turn_pcm([{"start": 17000, "end": 17600}, {"start": 17700, "end": 18500}])
    assert pcm is not None
    assert len(pcm) == 2100 * 32
    first_sample = struct.unpack("<h", pcm[:2])[0]
    last_sample = struct.unpack("<h", pcm[-2:])[0]
    assert first_sample == 167  # 300ms before word 1 start (zero clipping!)
    assert last_sample == 187  # 300ms after last word end


def test_looks_like_attempt_skips_unrelated_questions_without_wordlists():
    # Must be >= 50% overlap in BOTH directions (expected -> heard AND heard -> expected)
    # 1. Unrelated questions / topic switches / questions mentioning the phrase -> False (skip Azure)
    assert looks_like_attempt("sube el volumen", "How do I say turn down the volume?") is False
    assert looks_like_attempt("sube el volumen", "Actually, how do I ask for the check?") is False
    assert looks_like_attempt("sube el volumen", "What does sube mean?") is False
    assert looks_like_attempt("sube el volumen", "How do you pronounce sube el volumen in Spanish?") is False  # 3/8 < 50%
    assert looks_like_attempt("baja el volumen", "baha") is False  # 1/3 < 50% expected coverage
    assert looks_like_attempt("dépêche-toi", "Can we try a different phrase please?") is False

    # 2. Genuine attempts meeting >= 50% in both directions -> True (send to Azure)
    assert looks_like_attempt("sube el volumen", "Sube el volumen.") is True  # 3/3 & 3/3
    assert looks_like_attempt("baja el volumen", "badger el volumen") is True  # 2/3 & 2/3
    assert looks_like_attempt("sube el volumen", "el volumen") is True  # 2/3 & 2/2
    assert looks_like_attempt("dépêche-toi", "depesh twa") is True  # 1/2 & 1/2

    # 3. Verify explicit next_step directives (even when Phrase 1 passes AFTER a prior miss!)
    prompt = build_tutor_system_prompt("Spanish")
    assert "TEACH_ONE_RELATED_PHRASE" in prompt
    assert "ASK_WHAT_TO_TRANSLATE_NEXT" in prompt
    assert "COACH_AND_RETRY" in prompt
    assert "OFFER_RETRY_OR_MOVE_ON" in prompt

    passed = assess_pronunciation(expected_phrase="baja el volumen", heard_transcript="baja el volumen")
    # Phrase 1 passed AFTER 1 prior miss -> must STILL emit TEACH_ONE_RELATED_PHRASE (no conflicting miss flag!)
    note_p1 = passed.to_llm_note(phrases_completed_in_arc=0, consecutive_misses_on_retry=2)
    assert 'next_step="TEACH_ONE_RELATED_PHRASE"' in note_p1
    assert "OFFER_RETRY_OR_MOVE_ON" not in note_p1
    # Phrase 2 passed -> ASK_WHAT_TO_TRANSLATE_NEXT
    note_p2 = passed.to_llm_note(phrases_completed_in_arc=1, consecutive_misses_on_retry=1)
    assert 'next_step="ASK_WHAT_TO_TRANSLATE_NEXT"' in note_p2
    # 2nd consecutive miss -> OFFER_RETRY_OR_MOVE_ON
    missed = assess_pronunciation(expected_phrase="baja el volumen", heard_transcript="baja el")
    note_m2 = missed.to_llm_note(phrases_completed_in_arc=0, consecutive_misses_on_retry=2)
    assert 'next_step="OFFER_RETRY_OR_MOVE_ON"' in note_m2
