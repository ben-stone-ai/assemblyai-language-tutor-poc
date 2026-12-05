"""Audio format validator, multilingual truth-file normalizer, and WER/recall metrics.

Catches common benchmark traps BEFORE running an apples-to-apples evaluation:
1. Sample-rate / channel / bit-depth mismatches (expects 16kHz mono pcm_s16le).
2. Near-silent or clipped audio fixtures.
3. Unnormalized punctuation / Unicode diacritics causing false WER inflation.
"""

from __future__ import annotations

import math
import re
import struct
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class AudioValidationResult:
    """Header and signal-health audit for a single WAV benchmark clip."""

    file_name: str
    valid: bool
    sample_rate: int
    channels: int
    sample_width_bytes: int
    duration_seconds: float
    rms_dbfs: float
    warnings: list[str]


def validate_wav_file(path: Path, expected_sample_rate: int = 16000) -> AudioValidationResult:
    """Validate WAV header parameters and RMS energy for fair streaming STT benchmarking."""
    warnings: list[str] = []
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    duration = n_frames / float(sample_rate) if sample_rate > 0 else 0.0

    if sample_rate != expected_sample_rate:
        warnings.append(f"Sample rate is {sample_rate}Hz (expected {expected_sample_rate}Hz).")
    if channels != 1:
        warnings.append(f"Audio has {channels} channels (expected mono=1).")
    if sample_width != 2:
        warnings.append(f"Sample width is {sample_width} bytes (expected 2-byte pcm_s16le).")
    if duration < 0.3:
        warnings.append(f"Clip is very short ({duration:.2f}s).")

    # Compute RMS energy in dBFS for 16-bit PCM
    rms_dbfs = -96.0
    if sample_width == 2 and len(raw) >= 2:
        sample_count = len(raw) // 2
        samples = struct.unpack(f"<{sample_count}h", raw[: sample_count * 2])
        mean_sq = sum(s * s for s in samples) / max(1, sample_count)
        rms = math.sqrt(mean_sq)
        if rms > 0:
            rms_dbfs = 20.0 * math.log10(rms / 32768.0)
    if rms_dbfs < -45.0:
        warnings.append(f"Signal level is very quiet ({rms_dbfs:.1f} dBFS).")

    is_valid = sample_rate == expected_sample_rate and channels == 1 and sample_width == 2 and duration >= 0.3
    return AudioValidationResult(
        file_name=path.name,
        valid=is_valid,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        duration_seconds=round(duration, 2),
        rms_dbfs=round(rms_dbfs, 1),
        warnings=warnings,
    )


def normalize_text(text: str, *, strip_diacritics: bool = False) -> str:
    """Normalize multilingual text consistently across providers for fair WER comparison."""
    normalized = unicodedata.normalize("NFC", text).lower()
    if strip_diacritics:
        decomposed = unicodedata.normalize("NFD", normalized)
        normalized = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    normalized = PUNCT_RE.sub(" ", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def compute_wer(reference: str, hypothesis: str, *, strip_diacritics: bool = True) -> float:
    """Compute Word Error Rate (Levenshtein edit distance / reference word count)."""
    ref_words = normalize_text(reference, strip_diacritics=strip_diacritics).split()
    hyp_words = normalize_text(hypothesis, strip_diacritics=strip_diacritics).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    rows = len(ref_words) + 1
    cols = len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    return round(dp[-1][-1] / len(ref_words), 4)


def trim_trailing_silence(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    rms_threshold: float = 180.0,
    pad_ms: int = 20,
) -> bytes:
    """Trim trailing near-silent frames so ForceEndpoint fires right at end of speech."""
    frame_samples = max(1, int(sample_rate * 0.01))  # 10ms frames
    frame_bytes = frame_samples * 2
    total_frames = len(pcm_bytes) // frame_bytes
    if total_frames == 0:
        return pcm_bytes

    last_voiced = total_frames - 1
    while last_voiced > 0:
        start = last_voiced * frame_bytes
        chunk = pcm_bytes[start : start + frame_bytes]
        samples = struct.unpack(f"<{frame_samples}h", chunk)
        rms = math.sqrt(sum(s * s for s in samples) / frame_samples)
        if rms >= rms_threshold:
            break
        last_voiced -= 1

    pad_frames = max(0, pad_ms // 10)
    keep_frames = min(total_frames, last_voiced + 1 + pad_frames)
    return pcm_bytes[: keep_frames * frame_bytes]


def target_phrase_captured(
    hypothesis: str,
    target_phrases: list[str],
    *,
    strip_diacritics: bool = True,
) -> tuple[int, int]:
    """Return (matched_count, total_count) for required foreign phrases inside the transcript."""
    if not target_phrases:
        return 0, 0
    hyp_norm = normalize_text(hypothesis, strip_diacritics=strip_diacritics)
    matched = 0
    for phrase in target_phrases:
        phrase_norm = normalize_text(phrase, strip_diacritics=strip_diacritics)
        if phrase_norm and phrase_norm in hyp_norm:
            matched += 1
    return matched, len(target_phrases)
