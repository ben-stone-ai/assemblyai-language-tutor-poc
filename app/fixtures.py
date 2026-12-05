"""Optional sample-clip and benchmark report loaders (kept outside server.py for clarity)."""

from __future__ import annotations

import asyncio
import json
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "eval" / "fixtures"
EVAL_REPORT_PATH = Path(__file__).resolve().parent.parent / "eval" / "latest_report.json"


def load_fixture_list() -> list[dict[str, Any]]:
    """Return committed 16kHz PCM sample clips available for one-click streaming in the UI."""
    manifest_path = FIXTURES_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [
            {
                "id": item["id"],
                "label": item["label"],
                "category": item["category"],
                "language": item["language"],
                "reference_text": item["reference_text"],
            }
            for item in manifest.get("cases", [])
            if (FIXTURES_DIR / item["file"]).exists()
        ]
    except Exception:
        return []


def load_latest_eval() -> dict[str, Any] | None:
    """Return the most recent benchmark JSON snapshot if `eval/run_eval.py` has been run."""
    if not EVAL_REPORT_PATH.exists():
        return None
    try:
        return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_fixture_case(fixture_id: str) -> tuple[dict[str, Any], Path] | None:
    """Look up a fixture entry and verify its WAV file exists on disk."""
    manifest_path = FIXTURES_DIR / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case = next((c for c in manifest.get("cases", []) if c["id"] == fixture_id), None)
    if not case:
        return None
    wav_path = FIXTURES_DIR / case["file"]
    if not wav_path.exists():
        return None
    return case, wav_path


async def stream_wav_as_live_pcm(
    wav_path: Path,
    *,
    sample_rate: int,
    on_chunk: Callable[[bytes], Awaitable[None]],
    is_running: Callable[[], bool],
) -> None:
    """Stream a 16kHz mono PCM WAV file in real-time 100ms chunks with 1.6s trailing silence."""
    with wave.open(str(wav_path), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    padded = raw_pcm + (b"\x00" * int(sample_rate * 2 * 1.6))
    chunk_bytes = int(sample_rate * 2 * 0.1)  # 100ms chunks
    for i in range(0, len(padded), chunk_bytes):
        if not is_running():
            break
        await on_chunk(padded[i : i + chunk_bytes])
        await asyncio.sleep(0.1)
