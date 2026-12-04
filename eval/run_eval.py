"""Apples-to-apples technical evaluation harness for the language-learning voice agent.

Measures the exact business-anchored metrics defined for the rip-and-replace evaluation:
1. Audio & Truth-File Sanity Validation (catches bad formats / normalization traps first).
2. Code-Switching WER (normalized multilingual Levenshtein WER).
3. Target-Phrase Recall (Keyterms OFF vs. Dynamic Keyterms + agent_context ON).
4. Premature Cutoff Rate & End-of-Turn Latency (p50/p95) on hesitant learner pauses.
5. Projected Consumer Unit Economics ($ per 1,000 learner minutes).

Usage:
    uv run python -m eval.run_eval
    uv run python -m eval.run_eval --compare-tiers
"""

from __future__ import annotations

import argparse
import asyncio
import json
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import TTS_PRICING_USD_PER_1M_CHARS, load_settings
from app.telemetry import percentile
from eval.adapters import AssemblyAISTTAdapter, StreamingSTTAdapter
from eval.audio_validator import compute_wer, target_phrase_captured, validate_wav_file

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = EVAL_DIR / "fixtures"
REPORT_JSON_PATH = EVAL_DIR / "latest_report.json"
REPORT_MD_PATH = EVAL_DIR / "latest_report.md"


def load_pcm(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.readframes(wf.getnframes())


async def evaluate_adapter(
    adapter: StreamingSTTAdapter,
    cases: list[dict[str, Any]],
    *,
    use_keyterms: bool,
    run_label: str,
) -> dict[str, Any]:
    """Run all audio fixtures through a single adapter configuration."""
    case_results: list[dict[str, Any]] = []
    all_wers: list[float] = []
    all_eot_ms: list[float] = []
    total_matched_phrases = 0
    total_target_phrases = 0
    hesitation_cases = 0
    premature_cutoffs = 0

    batch_items = [
        {
            "pcm_bytes": load_pcm(FIXTURES_DIR / case["file"]),
            "keyterms_prompt": case.get("keyterms", []) if use_keyterms else [],
            "agent_context": case.get("agent_context") if use_keyterms else "",
        }
        for case in cases
    ]
    batch_results = await adapter.transcribe_batch(batch_items, sample_rate=16000)

    for case, res in zip(cases, batch_results, strict=True):
        wer = compute_wer(case["reference_text"], res.combined_transcript, strip_diacritics=True)
        matched, total = target_phrase_captured(
            res.combined_transcript,
            case.get("target_phrases", []),
            strip_diacritics=True,
        )
        max_turns = int(case.get("expected_max_turns", 1))
        is_cutoff = res.turn_count > max_turns
        if case["category"] == "hesitation_endpointing":
            hesitation_cases += 1
        if is_cutoff:
            premature_cutoffs += 1

        all_wers.append(wer)
        all_eot_ms.extend(res.end_of_turn_latencies_ms)
        total_matched_phrases += matched
        total_target_phrases += total

        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "language": case["language"],
                "reference": case["reference_text"],
                "hypothesis": res.combined_transcript,
                "wer_pct": round(wer * 100.0, 1),
                "target_phrases_matched": matched,
                "target_phrases_total": total,
                "turn_count": res.turn_count,
                "premature_cutoff": is_cutoff,
                "eot_latencies_ms": res.end_of_turn_latencies_ms,
                "billed_session_seconds": res.session_duration_seconds,
                "error": res.error,
            }
        )

    avg_wer_pct = round((sum(all_wers) / max(1, len(all_wers))) * 100.0, 1)
    recall_pct = round((total_matched_phrases / max(1, total_target_phrases)) * 100.0, 1)
    cutoff_rate_pct = round((premature_cutoffs / max(1, len(cases))) * 100.0, 1)

    # Consumer unit economics: STT + estimated 120 chars/min AssemblyAI-TTS-1 tutor speech
    stt_per_min = adapter.hourly_rate_usd / 60.0
    tts_per_min = (120.0 / 1_000_000.0) * TTS_PRICING_USD_PER_1M_CHARS
    cost_per_1k_min = round((stt_per_min + tts_per_min) * 1000.0, 2)

    return {
        "run_label": run_label,
        "provider": adapter.name,
        "model": adapter.model,
        "keyterms_enabled": use_keyterms,
        "metrics": {
            "avg_wer_pct": avg_wer_pct,
            "target_phrase_recall_pct": recall_pct,
            "target_phrases_matched": total_matched_phrases,
            "target_phrases_total": total_target_phrases,
            "premature_cutoff_rate_pct": cutoff_rate_pct,
            "eot_latency_p50_ms": percentile(all_eot_ms, 50),
            "eot_latency_p95_ms": percentile(all_eot_ms, 95),
            "stt_hourly_rate_usd": adapter.hourly_rate_usd,
            "projected_cost_per_1k_learner_min_usd": cost_per_1k_min,
        },
        "cases": case_results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# AssemblyAI Technical Evaluation Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Region: `{report['region'].upper()}` | Audio Format: `16kHz mono pcm_s16le`",
        f"- Fixtures Validated: `{report['validation']['valid_count']}/{report['validation']['total_count']}` passed header & signal checks",
        "",
        "## 1. Run Comparison Summary",
        "",
        "| Run | Model | Keyterms | Avg WER | Target-Phrase Recall | Premature Cutoff Rate | EoT p50 | EoT p95 | Est. $/1k Learner Min |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        m = run["metrics"]
        kt = "ON + Context" if run["keyterms_enabled"] else "OFF"
        p50 = f"{m['eot_latency_p50_ms']}ms" if m["eot_latency_p50_ms"] is not None else "--"
        p95 = f"{m['eot_latency_p95_ms']}ms" if m["eot_latency_p95_ms"] is not None else "--"
        lines.append(
            f"| {run['run_label']} | `{run['model']}` | {kt} | {m['avg_wer_pct']}% | "
            f"{m['target_phrase_recall_pct']}% ({m['target_phrases_matched']}/{m['target_phrases_total']}) | "
            f"{m['premature_cutoff_rate_pct']}% | {p50} | {p95} | ${m['projected_cost_per_1k_learner_min_usd']:.2f} |"
        )

    lines.extend(["", "## 2. Per-Case Transcripts (Keyterms ON Run)", ""])
    primary = next((r for r in report["runs"] if r["keyterms_enabled"]), report["runs"][0])
    lines.extend(
        [
            "| Case | Category | Turns | WER | Reference | Transcript |",
            "| :--- | :--- | ---: | ---: | :--- | :--- |",
        ]
    )
    for c in primary["cases"]:
        lines.append(
            f"| `{c['id']}` | {c['category']} | {c['turn_count']} | {c['wer_pct']}% | "
            f"{c['reference']} | {c['hypothesis']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Audio & Truth-File Validation Gate",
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


async def run_suite(*, compare_tiers: bool = False) -> dict[str, Any]:
    settings = load_settings()
    if not settings.api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY is not set in poc/.env.")

    manifest_path = FIXTURES_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("No fixtures found. Run `uv run python -m eval.generate_fixtures` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    print("=== Step 1: Audio Format & Signal Sanity Gate ===")
    validations = []
    for c in cases:
        res = validate_wav_file(FIXTURES_DIR / c["file"])
        validations.append(res.__dict__)
        tag = "PASS" if res.valid else "WARN"
        print(f"  [{tag}] {res.file_name}: {res.sample_rate}Hz mono, {res.duration_seconds}s, {res.rms_dbfs} dBFS")

    runs = []
    agent_adapter = AssemblyAISTTAdapter(
        settings,
        model="assemblyai-stt-3-7-realtime-agent",
        region=settings.region,
    )

    print("\n=== Step 2: AssemblyAI STT-3.7 Agent (Keyterms OFF baseline) ===")
    run_off = await evaluate_adapter(
        agent_adapter, cases, use_keyterms=False, run_label="STT-3.7 Agent (Keyterms OFF)"
    )
    runs.append(run_off)
    print("  Summary:", json.dumps(run_off["metrics"]))

    print("\n=== Step 3: AssemblyAI STT-3.7 Agent (Dynamic Keyterms + Context ON) ===")
    run_on = await evaluate_adapter(
        agent_adapter, cases, use_keyterms=True, run_label="STT-3.7 Agent (Keyterms ON)"
    )
    runs.append(run_on)
    print("  Summary:", json.dumps(run_on["metrics"]))

    if compare_tiers:
        print("\n=== Step 4: Cost-Tier Comparison (STT-3.7 Realtime @ $0.30/hr) ===")
        realtime_adapter = AssemblyAISTTAdapter(
            settings,
            model="assemblyai-stt-3-7-realtime",
            region=settings.region,
        )
        run_tier = await evaluate_adapter(
            realtime_adapter, cases, use_keyterms=True, run_label="STT-3.7 Realtime ($0.30/hr tier)"
        )
        runs.append(run_tier)
        print("  Summary:", json.dumps(run_tier["metrics"]))

    summary = {
        "keyterms_off_recall_pct": run_off["metrics"]["target_phrase_recall_pct"],
        "keyterms_on_recall_pct": run_on["metrics"]["target_phrase_recall_pct"],
        "overall_wer_pct": run_on["metrics"]["avg_wer_pct"],
        "premature_cutoff_rate_pct": run_on["metrics"]["premature_cutoff_rate_pct"],
        "eot_latency_p50_ms": run_on["metrics"]["eot_latency_p50_ms"],
        "cost_per_1k_learner_min_usd": run_on["metrics"]["projected_cost_per_1k_learner_min_usd"],
    }

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "region": settings.region,
        "validation": {
            "total_count": len(validations),
            "valid_count": sum(1 for v in validations if v["valid"]),
            "files": validations,
        },
        "summary": summary,
        "runs": runs,
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    REPORT_MD_PATH.write_text(md_text, encoding="utf-8")
    print(f"\nSaved report -> {REPORT_MD_PATH} and {REPORT_JSON_PATH}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AssemblyAI language-learning STT evaluation suite.")
    parser.add_argument(
        "--compare-tiers",
        action="store_true",
        help="Also benchmark assemblyai-stt-3-7-realtime ($0.30/hr) against realtime-agent ($0.45/hr).",
    )
    args = parser.parse_args()
    asyncio.run(run_suite(compare_tiers=args.compare_tiers))


if __name__ == "__main__":
    main()
