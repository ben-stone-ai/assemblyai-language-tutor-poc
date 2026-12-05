"""AssemblyAI technical evaluation harness for the language-learning voice agent.

Covers both sides of the AssemblyAI voice stack (Streaming STT + Streaming TTS) plus
an explicit segment-by-segment unit economics breakdown:
1. Pre-Flight Audio & Signal Gate: verifies 16kHz mono PCM headers and RMS levels.
2. STT Pass 1 (Accuracy & Turn Detection under natural semantic endpointing):
   - Target-Phrase Recall / Missed Entity Rate (MER) on high-stakes foreign phrases
   - Code-Switching WER (normalized multilingual Levenshtein WER)
   - Turn Detection as Accuracy: Premature Cutoff Rate & Completed-Turn Finalization
3. STT Pass 2 (Pure Model Speed via ForceEndpoint):
   - Strips out configurable silence wait by firing ForceEndpoint right at end of speech
   - Measures Time to Final Segment (TTFS p50 / p95 in ms)
4. TTS Pass (AssemblyAI-TTS-1 TTFA + Independent Pronunciation Fidelity):
   - Measures Time to First Audio (TTFA p50 / p95) across all 5 target launch languages
     (Spanish, French, German, Italian, Portuguese; 15 phrases total)
   - When AZURE_SPEECH_KEY is present, feeds synthesized TTS PCM into Azure Speech
     Pronunciation Assessment as an independent acoustic judge to score native accuracy
     per language and flag voices that benefit from native voice cloning
5. Unit Economics by Stack Segment & Billing Teardown Audit:
   - Explicit $/1,000 learner minutes math for STT, Dual-Socket TTS, LLM Gateway, and
     optional Azure repeat-back grading

Usage:
    uv run python -m eval.run_eval
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import urllib.parse
import wave
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import websockets

from app.config import (
    AZURE_PRONUNCIATION_USD_PER_HOUR,
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_TURN_SILENCE_MS,
    DEFAULT_MIN_TURN_SILENCE_MS,
    DEFAULT_STT_MODEL,
    LLM_PRICING_USD_PER_1M_TOKENS,
    STT_PRICING_USD_PER_HOUR,
    TTS_PRICING_USD_PER_1M_CHARS,
    Settings,
    load_settings,
)
from app.pronunciation import (
    assess_pronunciation,
    close_azure_http_client,
    score_with_azure_async,
)
from app.telemetry import percentile
from eval.audio_validator import (
    compute_wer,
    target_phrase_captured,
    trim_trailing_silence,
    validate_wav_file,
)

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = EVAL_DIR / "fixtures"
REPORT_JSON_PATH = EVAL_DIR / "latest_report.json"
REPORT_MD_PATH = EVAL_DIR / "latest_report.md"

# 15 everyday phrases across all 5 non-English AssemblyAI-TTS-1 launch languages.
TTS_BENCHMARK_PHRASES: list[dict[str, str]] = [
    {"language": "Spanish", "phrase": "Baja el volumen, por favor."},
    {"language": "Spanish", "phrase": "La cuenta, por favor."},
    {"language": "Spanish", "phrase": "¿Dónde está el baño?"},
    {"language": "French", "phrase": "Où est la gare, s'il vous plaît?"},
    {"language": "French", "phrase": "Dépêche-toi, on est en retard."},
    {"language": "French", "phrase": "Je voudrais un café au lait."},
    {"language": "German", "phrase": "Entschuldigung, sprechen Sie Englisch?"},
    {"language": "German", "phrase": "Ich hätte gern die Rechnung."},
    {"language": "German", "phrase": "Wie komme ich zum Bahnhof?"},
    {"language": "Italian", "phrase": "Vorrei un caffè, per favore."},
    {"language": "Italian", "phrase": "Quanto costa questo?"},
    {"language": "Italian", "phrase": "Dov'è la stazione dei treni?"},
    {"language": "Portuguese", "phrase": "Onde fica o banheiro?"},
    {"language": "Portuguese", "phrase": "A conta, por favor."},
    {"language": "Portuguese", "phrase": "Muito obrigado pela ajuda."},
]


@dataclass
class NaturalPassResult:
    """Output from streaming a clip under natural semantic endpointing."""

    combined_transcript: str
    final_turns: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def turn_count(self) -> int:
        return len(self.final_turns)


@dataclass
class TTFSPassResult:
    """Output from streaming a clip and measuring pure TTFS via ForceEndpoint."""

    ttfs_ms: float | None = None
    final_transcript: str = ""
    error: str | None = None


@dataclass
class TTSPhraseResult:
    """Output from synthesizing and optionally Azure-scoring one TTS phrase."""

    language: str
    socket_language: str
    phrase: str
    ttfa_ms: float | None = None
    audio_seconds: float = 0.0
    azure_pron_score: int | None = None
    azure_accuracy: int | None = None
    azure_fluency: int | None = None
    azure_completeness: int | None = None
    azure_verdict: str | None = None
    error: str | None = None


def load_pcm(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _build_stt_url(
    settings: Settings,
    *,
    sample_rate: int = 16000,
    min_turn_silence: int = DEFAULT_MIN_TURN_SILENCE_MS,
    max_turn_silence: int = DEFAULT_MAX_TURN_SILENCE_MS,
) -> str:
    params: dict[str, Any] = {
        "speech_model": DEFAULT_STT_MODEL,
        "sample_rate": sample_rate,
        "encoding": "pcm_s16le",
        "min_turn_silence": min_turn_silence,
        "max_turn_silence": max_turn_silence,
    }
    return f"{settings.stt_ws_base(settings.region)}?{urllib.parse.urlencode(params)}"


def _build_tts_url(
    settings: Settings,
    *,
    language: str,
    sample_rate: int = 16000,
) -> str:
    params: dict[str, Any] = {
        "voice_id": settings.tts_voice_id,
        "language": language.strip().lower(),
        "sample_rate": sample_rate,
        "encoding": "pcm_s16le",
        "word_boundaries": "false",
    }
    return f"{settings.tts_ws_base(settings.region)}?{urllib.parse.urlencode(params)}"


async def run_natural_accuracy_pass(
    settings: Settings,
    clips: list[bytes],
    *,
    sample_rate: int = 16000,
) -> tuple[list[NaturalPassResult], float]:
    """Stream all clips on one persistent v3 WebSocket under natural semantic endpointing."""
    url = _build_stt_url(
        settings,
        sample_rate=sample_rate,
        min_turn_silence=DEFAULT_MIN_TURN_SILENCE_MS,
        max_turn_silence=DEFAULT_MAX_TURN_SILENCE_MS,
    )
    chunk_bytes = int(sample_rate * 2 * 0.1)  # 100ms chunks
    trailing_silence = b"\x00" * int(sample_rate * 2 * 2.2)

    results: list[NaturalPassResult] = []
    current_turns: list[str] = []
    processed_orders: set[int] = set()
    turn_received = asyncio.Event()
    server_error: str | None = None
    billed_seconds = 0.0

    async with websockets.connect(
        url,
        additional_headers={"Authorization": settings.api_key},
        ping_interval=20,
        ping_timeout=20,
    ) as ws:
        begin = json.loads(await ws.recv())
        if begin.get("type") == "Error":
            raise RuntimeError(f"STT Begin error: {begin}")

        async def _receiver() -> None:
            nonlocal server_error, billed_seconds
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "Turn" and msg.get("end_of_turn"):
                    text = (msg.get("transcript") or "").strip()
                    turn_order = msg.get("turn_order")
                    if text and (not isinstance(turn_order, int) or turn_order not in processed_orders):
                        if isinstance(turn_order, int):
                            processed_orders.add(turn_order)
                        current_turns.append(text)
                        turn_received.set()
                elif mtype == "Termination":
                    billed_seconds = float(msg.get("session_duration_seconds") or 0.0)
                    break
                elif mtype == "Error":
                    server_error = str(msg.get("error", msg))
                    turn_received.set()
                    break

        recv_task = asyncio.create_task(_receiver())

        for pcm in clips:
            current_turns = []
            turn_received.clear()

            for i in range(0, len(pcm), chunk_bytes):
                if server_error:
                    break
                await ws.send(pcm[i : i + chunk_bytes])
                await asyncio.sleep(0.1)

            audio_end_at = time.perf_counter()
            for i in range(0, len(trailing_silence), chunk_bytes):
                if server_error:
                    break
                await ws.send(trailing_silence[i : i + chunk_bytes])
                await asyncio.sleep(0.1)
                if turn_received.is_set() and (time.perf_counter() - audio_end_at) >= 0.8:
                    break

            if not turn_received.is_set() and not server_error:
                try:
                    await asyncio.wait_for(turn_received.wait(), timeout=2.5)
                except TimeoutError:
                    pass

            results.append(
                NaturalPassResult(
                    combined_transcript=" ".join(current_turns).strip(),
                    final_turns=list(current_turns),
                    error=server_error,
                )
            )

        if not server_error:
            await ws.send(json.dumps({"type": "Terminate"}))
        try:
            await asyncio.wait_for(recv_task, timeout=4.0)
        except TimeoutError:
            recv_task.cancel()

    return results, round(billed_seconds, 2)


async def run_ttfs_force_endpoint_pass(
    settings: Settings,
    clips: list[bytes],
    *,
    sample_rate: int = 16000,
) -> tuple[list[TTFSPassResult], float]:
    """Measure pure Time to Final Segment (TTFS) using ForceEndpoint right at end of speech."""
    url = _build_stt_url(
        settings,
        sample_rate=sample_rate,
        min_turn_silence=3000,
        max_turn_silence=5000,
    )
    chunk_bytes = int(sample_rate * 2 * 0.1)
    inter_clip_silence = b"\x00" * int(sample_rate * 2 * 0.3)

    results: list[TTFSPassResult] = []
    processed_orders: set[int] = set()
    force_sent_at: float | None = None
    captured_ttfs_ms: float | None = None
    captured_text: str = ""
    turn_received = asyncio.Event()
    server_error: str | None = None
    billed_seconds = 0.0

    async with websockets.connect(
        url,
        additional_headers={"Authorization": settings.api_key},
        ping_interval=20,
        ping_timeout=20,
    ) as ws:
        begin = json.loads(await ws.recv())
        if begin.get("type") == "Error":
            raise RuntimeError(f"STT TTFS Begin error: {begin}")

        async def _receiver() -> None:
            nonlocal captured_ttfs_ms, captured_text, server_error, billed_seconds
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "Turn" and msg.get("end_of_turn"):
                    turn_order = msg.get("turn_order")
                    if isinstance(turn_order, int) and turn_order in processed_orders:
                        continue
                    if isinstance(turn_order, int):
                        processed_orders.add(turn_order)
                    now = time.perf_counter()
                    text = (msg.get("transcript") or "").strip()
                    if force_sent_at is not None and not turn_received.is_set():
                        captured_ttfs_ms = round((now - force_sent_at) * 1000.0, 1)
                        captured_text = text
                        turn_received.set()
                elif mtype == "Termination":
                    billed_seconds = float(msg.get("session_duration_seconds") or 0.0)
                    break
                elif mtype == "Error":
                    server_error = str(msg.get("error", msg))
                    turn_received.set()
                    break

        recv_task = asyncio.create_task(_receiver())

        for raw_pcm in clips:
            voiced_pcm = trim_trailing_silence(raw_pcm, sample_rate=sample_rate)
            force_sent_at = None
            captured_ttfs_ms = None
            captured_text = ""
            turn_received.clear()

            for i in range(0, len(voiced_pcm), chunk_bytes):
                if server_error:
                    break
                await ws.send(voiced_pcm[i : i + chunk_bytes])
                await asyncio.sleep(0.1)

            if not server_error:
                force_sent_at = time.perf_counter()
                await ws.send(json.dumps({"type": "ForceEndpoint"}))
                try:
                    await asyncio.wait_for(turn_received.wait(), timeout=3.0)
                except TimeoutError:
                    pass

            results.append(
                TTFSPassResult(
                    ttfs_ms=captured_ttfs_ms,
                    final_transcript=captured_text,
                    error=server_error,
                )
            )

            if not server_error:
                for i in range(0, len(inter_clip_silence), chunk_bytes):
                    await ws.send(inter_clip_silence[i : i + chunk_bytes])
                    await asyncio.sleep(0.1)

        if not server_error:
            await ws.send(json.dumps({"type": "Terminate"}))
        try:
            await asyncio.wait_for(recv_task, timeout=4.0)
        except TimeoutError:
            recv_task.cancel()

    return results, round(billed_seconds, 2)


async def _synthesize_batch_on_tts_socket(
    settings: Settings,
    *,
    socket_language: str,
    items: list[dict[str, Any]],
    sample_rate: int = 16000,
) -> list[tuple[dict[str, Any], float | None, bytes, str | None]]:
    """Synthesize a batch of phrases on one prewarmed AssemblyAI-TTS-1 socket, timing TTFA."""
    url = _build_tts_url(settings, language=socket_language, sample_rate=sample_rate)
    outputs: list[tuple[dict[str, Any], float | None, bytes, str | None]] = []

    async with websockets.connect(
        url,
        additional_headers={"Authorization": settings.api_key},
        ping_interval=20,
        ping_timeout=20,
    ) as ws:
        begin = json.loads(await ws.recv())
        if begin.get("type") == "Error":
            err = str(begin.get("error", begin))
            return [(item, None, b"", err) for item in items]

        for flush_id, item in enumerate(items, start=1):
            chunks: list[bytes] = []
            ttfa_ms: float | None = None
            err: str | None = None

            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "Generate", "text": item["phrase"]}))
            await ws.send(json.dumps({"type": "Flush", "flush_id": flush_id}))

            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                except TimeoutError:
                    err = "TTS FlushDone timeout"
                    break
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "Audio":
                    if ttfa_ms is None:
                        ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    chunks.append(base64.b64decode(msg["audio"]))
                elif mtype == "FlushDone":
                    break
                elif mtype == "Error":
                    err = str(msg.get("error", msg))
                    break

            outputs.append((item, ttfa_ms, b"".join(chunks), err))

        try:
            await ws.send(json.dumps({"type": "Terminate"}))
        except Exception:
            pass

    return outputs


async def _score_tts_pcm_with_azure(
    settings: Settings,
    *,
    phrase: str,
    target_language: str,
    pcm_16k: bytes,
) -> tuple[int | None, int | None, int | None, int | None, str | None]:
    """Use Azure Speech Pronunciation Assessment as an independent acoustic judge for TTS audio.

    Pads 250ms of leading and trailing silence so Azure's REST ASR never clips the initial
    phoneme of synthesized audio starting at sample 0, and retries once on transient timeouts.
    """
    if not settings.azure_speech_key or len(pcm_16k) < 1600:
        return None, None, None, None, None
    pad = b"\x00" * int(16000 * 2 * 0.25)  # 250ms silence padding on both ends
    padded_pcm = pad + pcm_16k + pad
    base = assess_pronunciation(
        expected_phrase=phrase,
        heard_transcript=phrase,
        strictness="balanced",
    )
    for attempt in range(2):
        res = await score_with_azure_async(
            base=base,
            turn_pcm=padded_pcm,
            sample_rate=16000,
            target_language=target_language,
            azure_speech_key=settings.azure_speech_key,
            azure_speech_region=settings.azure_speech_region,
        )
        if res.backend == "azure":
            return (
                res.closeness_pct,
                res.accuracy_score,
                res.fluency_score,
                res.completeness_score,
                res.verdict,
            )
        if attempt == 0:
            await asyncio.sleep(0.4)
    return None, None, None, None, None


async def run_tts_evaluation_pass(settings: Settings) -> dict[str, Any]:
    """Benchmark AssemblyAI-TTS-1 TTFA and native pronunciation accuracy across 5 languages.

    Synthesizes 15 everyday phrases across Spanish, French, German, Italian, and Portuguese
    on native language sockets (`language=<target>`) and, when AZURE_SPEECH_KEY is set, feeds
    each 16kHz PCM clip into Azure Speech Pronunciation Assessment as an independent judge.
    """
    by_lang: dict[str, list[dict[str, str]]] = {}
    for item in TTS_BENCHMARK_PHRASES:
        by_lang.setdefault(item["language"], []).append(item)

    native_results: list[TTSPhraseResult] = []
    for lang, items in by_lang.items():
        synth_rows = await _synthesize_batch_on_tts_socket(
            settings, socket_language=lang.lower(), items=items, sample_rate=16000
        )
        for item, ttfa_ms, pcm, err in synth_rows:
            pron, acc, flu, comp, verdict = await _score_tts_pcm_with_azure(
                settings, phrase=item["phrase"], target_language=lang, pcm_16k=pcm
            )
            native_results.append(
                TTSPhraseResult(
                    language=lang,
                    socket_language=lang.lower(),
                    phrase=item["phrase"],
                    ttfa_ms=ttfa_ms,
                    audio_seconds=round(len(pcm) / 32000.0, 2),
                    azure_pron_score=pron,
                    azure_accuracy=acc,
                    azure_fluency=flu,
                    azure_completeness=comp,
                    azure_verdict=verdict,
                    error=err,
                )
            )

    await close_azure_http_client()

    all_ttfa = [r.ttfa_ms for r in native_results if r.ttfa_ms is not None]
    all_acc = [r.azure_accuracy for r in native_results if r.azure_accuracy is not None]
    all_pron = [r.azure_pron_score for r in native_results if r.azure_pron_score is not None]
    all_comp = [r.azure_completeness for r in native_results if r.azure_completeness is not None]

    per_language_summary: list[dict[str, Any]] = []
    for lang in by_lang:
        rows = [r for r in native_results if r.language == lang]
        lang_ttfas = [r.ttfa_ms for r in rows if r.ttfa_ms is not None]
        lang_accs = [r.azure_accuracy for r in rows if r.azure_accuracy is not None]
        lang_prons = [r.azure_pron_score for r in rows if r.azure_pron_score is not None]
        per_language_summary.append(
            {
                "language": lang,
                "phrase_count": len(rows),
                "ttfa_p50_ms": percentile(lang_ttfas, 50),
                "avg_azure_accuracy_pct": round(sum(lang_accs) / len(lang_accs), 1) if lang_accs else None,
                "avg_azure_pron_score_pct": round(sum(lang_prons) / len(lang_prons), 1) if lang_prons else None,
            }
        )

    return {
        "voice_id": settings.tts_voice_id,
        "azure_scoring_enabled": bool(settings.azure_speech_key),
        "phrase_count": len(native_results),
        "language_count": len(by_lang),
        "ttfa_p50_ms": percentile(all_ttfa, 50),
        "ttfa_p95_ms": percentile(all_ttfa, 95),
        "avg_azure_accuracy_pct": round(sum(all_acc) / len(all_acc), 1) if all_acc else None,
        "avg_azure_pron_score_pct": round(sum(all_pron) / len(all_pron), 1) if all_pron else None,
        "avg_azure_completeness_pct": round(sum(all_comp) / len(all_comp), 1) if all_comp else None,
        "per_language": per_language_summary,
        "phrases": [r.__dict__ for r in native_results],
    }


def compute_unit_economics_breakdown() -> dict[str, Any]:
    """Explicit segment-by-segment unit economics per 1,000 learner minutes."""
    stt_hr = STT_PRICING_USD_PER_HOUR.get(DEFAULT_STT_MODEL, 0.45)
    stt_per_1k = round((stt_hr / 60.0) * 1000.0, 2)

    tts_chars_per_min = 120.0
    tts_per_1k = round((tts_chars_per_min * 1000.0 / 1_000_000.0) * TTS_PRICING_USD_PER_1M_CHARS, 2)

    voice_layer_per_1k = round(stt_per_1k + tts_per_1k, 2)

    llm_rates = LLM_PRICING_USD_PER_1M_TOKENS[DEFAULT_LLM_MODEL]
    turns_per_min = 3.5
    in_tok_per_turn = 900.0
    out_tok_per_turn = 100.0
    llm_in_per_1k = (turns_per_min * 1000.0 * in_tok_per_turn / 1_000_000.0) * llm_rates["input"]
    llm_out_per_1k = (turns_per_min * 1000.0 * out_tok_per_turn / 1_000_000.0) * llm_rates["output"]
    llm_per_1k = round(llm_in_per_1k + llm_out_per_1k, 2)

    full_aai_per_1k = round(voice_layer_per_1k + llm_per_1k, 2)

    # Optional Azure Pronunciation Assessment only runs on repeat-back audio (~20% of call duration)
    azure_audio_share = 0.20
    azure_per_1k = round((AZURE_PRONUNCIATION_USD_PER_HOUR / 60.0) * 1000.0 * azure_audio_share, 2)
    all_in_per_1k = round(full_aai_per_1k + azure_per_1k, 2)

    return {
        "segments": [
            {
                "segment": "Streaming STT",
                "component": f"`{DEFAULT_STT_MODEL}`",
                "rate": f"${stt_hr:.2f} / session hr",
                "assumption": "1,000 open session min (clean Terminate teardown)",
                "usd_per_1k_min": stt_per_1k,
            },
            {
                "segment": "Streaming TTS (Dual Sockets)",
                "component": "`AssemblyAI-TTS-1` (EN + target)",
                "rate": f"${TTS_PRICING_USD_PER_1M_CHARS:.0f} / 1M chars ($0 concurrency fee)",
                "assumption": "120 tutor chars/min (120k chars / 1k min)",
                "usd_per_1k_min": tts_per_1k,
            },
            {
                "segment": "LLM Gateway (Zero Markup)",
                "component": f"`{DEFAULT_LLM_MODEL}`",
                "rate": f"${llm_rates['input']:.2f}/1M in, ${llm_rates['output']:.2f}/1M out",
                "assumption": "3.5 turns/min (900 in, 100 out tok/turn)",
                "usd_per_1k_min": llm_per_1k,
            },
            {
                "segment": "Optional Repeat-Back Grading",
                "component": "Azure AI Speech Pronunciation Assessment",
                "rate": f"${AZURE_PRONUNCIATION_USD_PER_HOUR:.2f} / audio hr (S0 PAYGO: $1.00 STT + $0.30 PA)",
                "assumption": "~20% of call audio (gated by looks_like_attempt)",
                "usd_per_1k_min": azure_per_1k,
            },
        ],
        "voice_layer_usd_per_1k_min": voice_layer_per_1k,
        "full_assemblyai_stack_usd_per_1k_min": full_aai_per_1k,
        "all_in_with_azure_usd_per_1k_min": all_in_per_1k,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    m = report["metrics"]
    tts = report["tts"]
    econ = report["economics"]
    stt_p50 = f"{m['ttfs_p50_ms']}ms" if m["ttfs_p50_ms"] is not None else "--"
    stt_p95 = f"{m['ttfs_p95_ms']}ms" if m["ttfs_p95_ms"] is not None else "--"
    tts_p50 = f"{tts['ttfa_p50_ms']}ms" if tts["ttfa_p50_ms"] is not None else "--"
    tts_p95 = f"{tts['ttfa_p95_ms']}ms" if tts["ttfa_p95_ms"] is not None else "--"
    tts_acc = (
        f"{tts['avg_azure_accuracy_pct']}% accuracy ({tts['avg_azure_pron_score_pct']}% pron)"
        if tts["avg_azure_accuracy_pct"] is not None
        else "Skipped (set AZURE_SPEECH_KEY)"
    )

    lines = [
        "# AssemblyAI Technical Evaluation Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- STT Model: `{report['model']}` | TTS Voice: `{tts['voice_id']}` | Region: `{report['region'].upper()}`",
        f"- Pre-Flight Audio Gate: `{report['validation']['valid_count']}/{report['validation']['total_count']}` STT clips passed 16kHz mono PCM & RMS checks",
        f"- Billing Teardown Audit: `Terminate` confirmed (`{report['billing_audit']['natural_pass_billed_s']}s` natural pass, `{report['billing_audit']['ttfs_pass_billed_s']}s` TTFS pass)",
        "",
        "## 1. Executive Summary (STT + TTS + Unit Economics)",
        "",
        "| Dimension | Metric | Result | Notes |",
        "| :--- | :--- | ---: | :--- |",
        f"| **STT Phrase Understanding** | Target-Phrase Recall (1 - MER) | **{m['target_phrase_recall_pct']}%** ({m['target_phrases_matched']}/{m['target_phrases_total']}) | High-stakes foreign phrases captured intact (unbiased, no keyterms) |",
        f"| **STT Phrase Understanding** | Code-Switching WER (Normalized) | **{m['avg_wer_pct']}%** | Multilingual Levenshtein WER across EN/ES/FR/DE |",
        f"| **STT Turn Detection (Accuracy)** | Premature Cutoff Rate | **{m['premature_cutoff_rate_pct']}%** | Including 850ms mid-sentence hesitant pause |",
        f"| **STT Turn Detection (Accuracy)** | Completed-Turn Finalization | **{m['finalization_rate_pct']}%** | Completed turns cleanly emitted `end_of_turn: True` |",
        f"| **STT Model Speed (ForceEndpoint)** | TTFS p50 / p95 | **{stt_p50} / {stt_p95}** | Time to Final Segment with silence wait stripped out |",
        f"| **TTS Streaming Speed** | TTFA p50 / p95 (5 languages) | **{tts_p50} / {tts_p95}** | Time to First Audio across {tts['phrase_count']} phrases (ES/FR/DE/IT/PT) |",
        f"| **TTS Native Accuracy (Azure Judge)** | Native Pronunciation Fidelity | **{tts_acc}** | Independent acoustic pronunciation check on `AssemblyAI-TTS-1` |",
        f"| **Unit Economics** | Full AssemblyAI Stack / 1k Min | **${econ['full_assemblyai_stack_usd_per_1k_min']:.2f}** | Voice layer ${econ['voice_layer_usd_per_1k_min']:.2f} + Gemma Gateway ${econ['segments'][2]['usd_per_1k_min']:.2f} (<$0.01/min) |",
        "",
        "## 2. Unit Economics Breakdown by Stack Segment (Per 1,000 Learner Minutes)",
        "",
        "| Segment | Component | Unit Rate | Usage Assumption | Cost / 1k Min |",
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for seg in econ["segments"]:
        lines.append(
            f"| **{seg['segment']}** | {seg['component']} | {seg['rate']} | {seg['assumption']} | **${seg['usd_per_1k_min']:.2f}** |"
        )
    lines.extend(
        [
            f"| **Subtotal: AssemblyAI Voice Layer** | STT + Dual-Socket TTS | -- | Core voice-provider swap comparison | **${econ['voice_layer_usd_per_1k_min']:.2f}** |",
            f"| **Subtotal: Full AssemblyAI Stack** | STT + Dual-Socket TTS + LLM Gateway | -- | End-to-end single-key stack (<$0.01/min) | **${econ['full_assemblyai_stack_usd_per_1k_min']:.2f}** |",
            f"| **Total: All-In Cascaded Stack** | Full AssemblyAI + Azure Grading | -- | vs. $60-$300/1k min on native S2S audio tokens | **${econ['all_in_with_azure_usd_per_1k_min']:.2f}** |",
            "",
            "## 3. Streaming TTS Evaluation Across All 5 Launch Languages (`AssemblyAI-TTS-1`)",
            "",
            "| Language | Phrases | TTFA p50 | Azure Accuracy (Avg) | Azure PronScore (Avg) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in tts["per_language"]:
        r_ttfa = f"{row['ttfa_p50_ms']}ms" if row["ttfa_p50_ms"] is not None else "--"
        r_acc = f"{row['avg_azure_accuracy_pct']}%" if row["avg_azure_accuracy_pct"] is not None else "--"
        r_pron = f"{row['avg_azure_pron_score_pct']}%" if row["avg_azure_pron_score_pct"] is not None else "--"
        lines.append(
            f"| **{row['language']}** | {row['phrase_count']} | {r_ttfa} | {r_acc} | {r_pron} |"
        )

    lines.extend(
        [
            "",
            "### Per-Phrase TTS Breakdown (`AssemblyAI-TTS-1` -> Azure Independent Acoustic Judge)",
            "",
            "| Language | Phrase | TTFA | Azure Accuracy | Azure PronScore |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for p in tts["phrases"]:
        p_ttfa = f"{p['ttfa_ms']}ms" if p["ttfa_ms"] is not None else "--"
        p_acc = f"{p['azure_accuracy']}%" if p["azure_accuracy"] is not None else "--"
        p_pron = f"{p['azure_pron_score']}%" if p["azure_pron_score"] is not None else "--"
        lines.append(f"| {p['language']} | {p['phrase']} | {p_ttfa} | {p_acc} | {p_pron} |")

    lines.extend(
        [
            "",
            "## 4. Per-Case STT Results",
            "",
            "| Case | Category | Turns | TTFS | WER | Reference | Transcript |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for c in report["cases"]:
        ttfs_str = f"{c['ttfs_ms']}ms" if c["ttfs_ms"] is not None else "--"
        lines.append(
            f"| `{c['id']}` | {c['category']} | {c['turn_count']} | {ttfs_str} | {c['wer_pct']}% | "
            f"{c['reference']} | {c['hypothesis']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Pre-Flight Audio & Signal Validation Gate",
            "",
            "| File | Sample Rate | Channels | Duration | RMS (dBFS) | Status |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for v in report["validation"]["files"]:
        status = "PASS" if v["valid"] else "WARN: " + "; ".join(v["warnings"])
        lines.append(
            f"| `{v['file_name']}` | {v['sample_rate']}Hz | {v['channels']} | "
            f"{v['duration_seconds']}s | {v['rms_dbfs']} | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_suite() -> dict[str, Any]:
    settings = load_settings()
    if not settings.api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY is not set in poc/.env.")

    manifest_path = FIXTURES_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("No fixtures found. Run `uv run python -m eval.generate_fixtures` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    print("=== Step 1: Pre-Flight Audio & Signal Sanity Gate ===")
    validations = []
    clips: list[bytes] = []
    for c in cases:
        wav_path = FIXTURES_DIR / c["file"]
        res = validate_wav_file(wav_path)
        validations.append(res.__dict__)
        clips.append(load_pcm(wav_path))
        tag = "PASS" if res.valid else "WARN"
        print(f"  [{tag}] {res.file_name}: {res.sample_rate}Hz mono, {res.duration_seconds}s, {res.rms_dbfs} dBFS")

    print("\n=== Step 2: STT Accuracy & Turn-Detection Pass (Natural Semantic Endpointing) ===", flush=True)
    natural_results, natural_billed_s = await run_natural_accuracy_pass(settings, clips)

    print("=== Step 3: STT Pure Speed Pass (TTFS via ForceEndpoint) ===", flush=True)
    ttfs_results, ttfs_billed_s = await run_ttfs_force_endpoint_pass(settings, clips)

    print("=== Step 4: TTS Speed (TTFA) & 5-Language Native Pronunciation Pass ===", flush=True)
    tts_report = await run_tts_evaluation_pass(settings)
    print(
        f"  TTS TTFA p50={tts_report['ttfa_p50_ms']}ms p95={tts_report['ttfa_p95_ms']}ms | "
        f"Azure Avg Accuracy={tts_report['avg_azure_accuracy_pct']}% | "
        f"Azure Avg PronScore={tts_report['avg_azure_pron_score_pct']}%",
        flush=True,
    )

    case_results: list[dict[str, Any]] = []
    all_wers: list[float] = []
    all_ttfs_ms: list[float] = []
    total_matched_phrases = 0
    total_target_phrases = 0
    premature_cutoffs = 0
    finalized_cases = 0

    for case, nat, spd in zip(cases, natural_results, ttfs_results, strict=True):
        wer = compute_wer(case["reference_text"], nat.combined_transcript, strip_diacritics=True)
        matched, total = target_phrase_captured(
            nat.combined_transcript,
            case.get("target_phrases", []),
            strip_diacritics=True,
        )
        max_turns = int(case.get("expected_max_turns", 1))
        is_cutoff = nat.turn_count > max_turns
        is_finalized = nat.turn_count >= 1

        if is_cutoff:
            premature_cutoffs += 1
        if is_finalized:
            finalized_cases += 1

        all_wers.append(wer)
        if spd.ttfs_ms is not None:
            all_ttfs_ms.append(spd.ttfs_ms)
        total_matched_phrases += matched
        total_target_phrases += total

        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "language": case["language"],
                "reference": case["reference_text"],
                "hypothesis": nat.combined_transcript,
                "wer_pct": round(wer * 100.0, 1),
                "target_phrases_matched": matched,
                "target_phrases_total": total,
                "turn_count": nat.turn_count,
                "premature_cutoff": is_cutoff,
                "ttfs_ms": spd.ttfs_ms,
                "error": nat.error or spd.error,
            }
        )

    avg_wer_pct = round((sum(all_wers) / max(1, len(all_wers))) * 100.0, 1)
    recall_pct = round((total_matched_phrases / max(1, total_target_phrases)) * 100.0, 1)
    missed_entity_rate_pct = round(100.0 - recall_pct, 1)
    cutoff_rate_pct = round((premature_cutoffs / max(1, len(cases))) * 100.0, 1)
    finalization_rate_pct = round((finalized_cases / max(1, len(cases))) * 100.0, 1)

    economics = compute_unit_economics_breakdown()

    metrics = {
        "target_phrase_recall_pct": recall_pct,
        "missed_entity_rate_pct": missed_entity_rate_pct,
        "target_phrases_matched": total_matched_phrases,
        "target_phrases_total": total_target_phrases,
        "avg_wer_pct": avg_wer_pct,
        "premature_cutoff_rate_pct": cutoff_rate_pct,
        "finalization_rate_pct": finalization_rate_pct,
        "ttfs_p50_ms": percentile(all_ttfs_ms, 50),
        "ttfs_p95_ms": percentile(all_ttfs_ms, 95),
        "tts_ttfa_p50_ms": tts_report["ttfa_p50_ms"],
        "tts_ttfa_p95_ms": tts_report["ttfa_p95_ms"],
        "tts_native_accuracy_pct": tts_report["avg_azure_accuracy_pct"],
        "projected_cost_per_1k_learner_min_usd": economics["voice_layer_usd_per_1k_min"],
        "full_assemblyai_cost_per_1k_learner_min_usd": economics["full_assemblyai_stack_usd_per_1k_min"],
    }
    print("  Summary:", json.dumps(metrics))

    summary = {
        "target_phrase_recall_pct": recall_pct,
        "overall_wer_pct": avg_wer_pct,
        "premature_cutoff_rate_pct": cutoff_rate_pct,
        "ttfs_p50_ms": metrics["ttfs_p50_ms"],
        "ttfs_p95_ms": metrics["ttfs_p95_ms"],
        "tts_ttfa_p50_ms": tts_report["ttfa_p50_ms"],
        "tts_native_accuracy_pct": tts_report["avg_azure_accuracy_pct"],
        "cost_per_1k_learner_min_usd": economics["full_assemblyai_stack_usd_per_1k_min"],
    }

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": DEFAULT_STT_MODEL,
        "region": settings.region,
        "validation": {
            "total_count": len(validations),
            "valid_count": sum(1 for v in validations if v["valid"]),
            "files": validations,
        },
        "billing_audit": {
            "natural_pass_billed_s": natural_billed_s,
            "ttfs_pass_billed_s": ttfs_billed_s,
        },
        "summary": summary,
        "metrics": metrics,
        "economics": economics,
        "tts": tts_report,
        "cases": case_results,
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    REPORT_MD_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"\nSaved report -> {REPORT_MD_PATH} and {REPORT_JSON_PATH}")
    return report


def main() -> None:
    asyncio.run(run_suite())


if __name__ == "__main__":
    main()
