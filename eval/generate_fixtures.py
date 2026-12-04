"""Generate reproducible 16kHz mono PCM WAV evaluation fixtures via AssemblyAI-TTS-1.

Note for customer POVs:
These synthetic clips let any reviewer run the full evaluation harness and UI sample-clip
buttons out of the box in under 60 seconds. During an actual customer POV, swap in real
learner recordings (including non-native accents and background noise) and run
eval/audio_validator.py before benchmarking.
"""

from __future__ import annotations

import asyncio
import base64
import json
import urllib.parse
import wave
from pathlib import Path

import websockets

from app.config import load_settings

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_RATE = 16000

FIXTURE_SPECS = [
    {
        "id": "cs_spanish_check",
        "label": "EN->ES Code-Switch",
        "category": "code_switching",
        "language": "Spanish",
        "file": "cs_spanish_check.wav",
        "segments": [
            {"text": "How do you say la cuenta, por favor when asking for the bill in Spanish?"},
        ],
        "reference_text": "How do you say la cuenta por favor when asking for the bill in Spanish?",
        "target_phrases": ["la cuenta por favor"],
        "keyterms": ["la cuenta por favor"],
        "agent_context": "I am your Spanish tutor. Ask me how to say any phrase.",
        "expected_max_turns": 1,
    },
    {
        "id": "cs_french_station",
        "label": "EN->FR Code-Switch",
        "category": "code_switching",
        "language": "French",
        "file": "cs_french_station.wav",
        "segments": [
            {"text": "Wait, how do I ask où est la gare in French?"},
        ],
        "reference_text": "Wait how do I ask où est la gare in French?",
        "target_phrases": ["où est la gare"],
        "keyterms": ["où est la gare"],
        "agent_context": "I am your French tutor. Ask me how to say any phrase.",
        "expected_max_turns": 1,
    },
    {
        "id": "repeat_spanish_table",
        "label": "ES Repeat-Back",
        "category": "target_phrase_repeat",
        "language": "Spanish",
        "file": "repeat_spanish_table.wav",
        "segments": [
            {"text": "Quisiera una mesa para dos, por favor."},
        ],
        "reference_text": "Quisiera una mesa para dos por favor.",
        "target_phrases": ["Quisiera", "una mesa para dos por favor"],
        "keyterms": ["Quisiera", "una mesa para dos, por favor"],
        "agent_context": "Repeat after me: Quisiera una mesa para dos, por favor.",
        "expected_max_turns": 1,
    },
    {
        "id": "repeat_german_excuse",
        "label": "DE Repeat-Back",
        "category": "target_phrase_repeat",
        "language": "German",
        "file": "repeat_german_excuse.wav",
        "segments": [
            {"text": "Entschuldigung, sprechen Sie Englisch?"},
        ],
        "reference_text": "Entschuldigung sprechen Sie Englisch?",
        "target_phrases": ["Entschuldigung", "sprechen Sie Englisch"],
        "keyterms": ["Entschuldigung", "sprechen Sie Englisch"],
        "agent_context": "Repeat after me: Entschuldigung, sprechen Sie Englisch?",
        "expected_max_turns": 1,
    },
    {
        "id": "hesitant_pause_es",
        "label": "Hesitant Pause (850ms)",
        "category": "hesitation_endpointing",
        "language": "Spanish",
        "file": "hesitant_pause_es.wav",
        "segments": [
            {"text": "Um, how do you say"},
            {"pause_ms": 850},
            {"text": "I would like a coffee with oat milk in Spanish?"},
        ],
        "reference_text": "Um how do you say I would like a coffee with oat milk in Spanish?",
        "target_phrases": ["coffee with oat milk"],
        "keyterms": ["café con leche de avena"],
        "agent_context": "Take your time and ask me how to say any phrase in Spanish.",
        "expected_max_turns": 1,
    },
    {
        "id": "short_utterance_slower",
        "label": "Short Utterance",
        "category": "short_utterance",
        "language": "Spanish",
        "file": "short_utterance_slower.wav",
        "segments": [
            {"text": "Again, slower please."},
        ],
        "reference_text": "Again slower please.",
        "target_phrases": ["slower please"],
        "keyterms": ["más despacio"],
        "agent_context": "Say: Quisiera una mesa para dos, por favor.",
        "expected_max_turns": 1,
    },
]


async def synthesize_segments_on_ws(
    ws: websockets.ClientConnection,
    text: str,
    flush_id: int,
) -> bytes:
    """Synthesize a single text segment on a shared persistent TTS WebSocket."""
    chunks: list[bytes] = []
    await ws.send(json.dumps({"type": "Generate", "text": text}))
    await ws.send(json.dumps({"type": "Flush", "flush_id": flush_id}))
    async for raw in ws:
        msg = json.loads(raw)
        mtype = msg.get("type")
        if mtype == "Audio":
            chunks.append(base64.b64decode(msg["audio"]))
        elif mtype == "FlushDone" and msg.get("flush_id") == flush_id:
            break
        elif mtype == "Error":
            raise RuntimeError(f"TTS fixture error: {msg}")
    return b"".join(chunks)


def write_wav(path: Path, pcm_bytes: bytes) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)


async def generate_all() -> None:
    settings = load_settings()
    if not settings.api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY is required in poc/.env to generate fixtures.")

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    ws_base = settings.tts_ws_base(settings.region)
    params = {
        "voice_id": settings.tts_voice_id,
        "sample_rate": SAMPLE_RATE,
        "encoding": "pcm_s16le",
        "word_boundaries": "false",
    }
    url = f"{ws_base}?{urllib.parse.urlencode(params)}"

    flush_id = 0
    async with websockets.connect(url, additional_headers={"Authorization": settings.api_key}) as ws:
        first_msg = json.loads(await ws.recv())
        if first_msg.get("type") == "Error":
            raise RuntimeError(f"TTS Begin error: {first_msg}")
        for spec in FIXTURE_SPECS:
            out_path = FIXTURES_DIR / spec["file"]
            if out_path.exists() and out_path.stat().st_size > 1000:
                print(f"Skipping existing {out_path.name}")
                continue
            pcm_parts: list[bytes] = []
            for seg in spec["segments"]:
                if "pause_ms" in seg:
                    pause_bytes = int(SAMPLE_RATE * 2 * (seg["pause_ms"] / 1000.0))
                    pcm_parts.append(b"\x00" * pause_bytes)
                else:
                    part = await synthesize_segments_on_ws(ws, seg["text"], flush_id)
                    flush_id += 1
                    pcm_parts.append(part)
            combined = b"".join(pcm_parts)
            write_wav(out_path, combined)
            dur = len(combined) / (SAMPLE_RATE * 2)
            print(f"Generated {out_path.name} ({dur:.2f}s)")
        await ws.send(json.dumps({"type": "Terminate"}))
        try:
            await asyncio.wait_for(ws.recv(), timeout=2.0)
        except Exception:
            pass

    manifest = {
        "sample_rate": SAMPLE_RATE,
        "encoding": "pcm_s16le",
        "channels": 1,
        "note": "Synthetic baseline fixtures generated with AssemblyAI-TTS-1 for instant reproducibility. Replace with real customer learner recordings during POV.",
        "cases": [
            {k: v for k, v in spec.items() if k != "segments"}
            for spec in FIXTURE_SPECS
        ],
    }
    (FIXTURES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest with {len(FIXTURE_SPECS)} cases to {FIXTURES_DIR / 'manifest.json'}")


if __name__ == "__main__":
    asyncio.run(generate_all())
