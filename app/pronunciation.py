"""Optional, modular repeat-back pronunciation module (Lexical or Azure Speech).

Keeps core AssemblyAI streaming STT/LLM/TTS completely clean while letting customers plug
in their preferred pronunciation grading engine behind one unified interface:
  - Mode 1 (`lexical`, Quickstart default, 0 extra installs/keys):
      Simple word-by-word lexical coverage against AssemblyAI's unbiased STT transcript.
  - Mode 2 (`azure`, Production Gold Standard, requires AZURE_SPEECH_KEY + AZURE_SPEECH_REGION):
      Single keep-alive REST POST of the learner's 16kHz turn WAV to Azure Speech
      Pronunciation Assessment (~250-400ms, 5 hrs/mo free F0 tier). Returns deterministic
      per-word and per-phoneme IPA accuracy scores and catches single-word accent errors
      even when semantic STT transcribes the word correctly.
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import logging
import re
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger("aai.pronunciation")

STRICTNESS_PRESETS: dict[str, dict[str, int]] = {
    "lenient": {"pass_threshold_pct": 60},
    "balanced": {"pass_threshold_pct": 70},
    "strict": {"pass_threshold_pct": 82},
}

AZURE_LANGUAGE_LOCALES: dict[str, str] = {
    "spanish": "es-ES",
    "french": "fr-FR",
    "german": "de-DE",
    "italian": "it-IT",
    "portuguese": "pt-BR",
    "english": "en-US",
}

_AZURE_HTTP_CLIENT: httpx.AsyncClient | None = None


def _get_azure_http_client() -> httpx.AsyncClient:
    """Persistent keep-alive HTTP client so Azure REST calls skip repeat TLS handshakes."""
    global _AZURE_HTTP_CLIENT
    if _AZURE_HTTP_CLIENT is None or _AZURE_HTTP_CLIENT.is_closed:
        # Azure normally responds in 250-650ms; cap at 4.5s so a stalled socket falls back cleanly
        _AZURE_HTTP_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(4.5, connect=2.5))
    return _AZURE_HTTP_CLIENT


async def close_azure_http_client() -> None:
    """Close shared Azure HTTP client cleanly on server shutdown."""
    global _AZURE_HTTP_CLIENT
    if _AZURE_HTTP_CLIENT is not None and not _AZURE_HTTP_CLIENT.is_closed:
        await _AZURE_HTTP_CLIENT.aclose()
    _AZURE_HTTP_CLIENT = None


def _normalize(text: str) -> str:
    """Lowercase, strip diacritics and punctuation for fair token comparison."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", no_marks)
    return re.sub(r"\s+", " ", cleaned).strip()


def looks_like_attempt(expected_phrase: str, heard_transcript: str) -> bool:
    """Return True if and only if spoken words overlap >= 50% with expected phrase in BOTH directions.

    Uses fuzzy per-word matching (ratio >= 0.65) so slight STT spelling/accent variance still
    counts, while skipping unrelated questions (even ones mentioning a word from the phrase, like
    'How do you pronounce sube el volumen in Spanish?') before calling Azure.
    """
    exp_tokens = _normalize(expected_phrase).split()
    heard_tokens = _normalize(heard_transcript).split()
    if not exp_tokens or not heard_tokens:
        return False

    matched_exp = sum(
        1
        for e in exp_tokens
        if any(difflib.SequenceMatcher(None, e, h).ratio() >= 0.65 for h in heard_tokens)
    )
    matched_heard = sum(
        1
        for h in heard_tokens
        if any(difflib.SequenceMatcher(None, h, e).ratio() >= 0.65 for e in exp_tokens)
    )
    return (matched_exp / len(exp_tokens)) >= 0.5 and (matched_heard / len(heard_tokens)) >= 0.5


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw mono 16-bit PCM bytes in a standard 44-byte RIFF/WAV header in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass
class PronunciationAssessment:
    """Unified pronunciation result surfaced in the UI and sent to Gemma for coaching."""

    expected_phrase: str
    heard_transcript: str
    closeness_pct: int
    text_match_pct: int
    pass_threshold_pct: int
    strictness: str
    verdict: str  # "PASS" | "CLOSE_RETRY" | "MISSED_RETRY"
    stars: int = 0
    backend: str = "lexical"  # "lexical" | "azure"
    accuracy_score: int | None = None
    fluency_score: int | None = None
    completeness_score: int | None = None
    latency_ms: float | None = None
    word_scores: list[dict[str, Any]] = field(default_factory=list)
    missing_words: list[str] = field(default_factory=list)
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_phrase": self.expected_phrase,
            "heard_transcript": self.heard_transcript,
            "closeness_pct": self.closeness_pct,
            "text_match_pct": self.text_match_pct,
            "pass_threshold_pct": self.pass_threshold_pct,
            "strictness": self.strictness,
            "verdict": self.verdict,
            "stars": self.stars,
            "backend": self.backend,
            "accuracy_score": self.accuracy_score,
            "fluency_score": self.fluency_score,
            "completeness_score": self.completeness_score,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms is not None else None,
            "word_scores": self.word_scores,
            "missing_words": self.missing_words,
            "fallback_reason": self.fallback_reason,
        }

    def to_llm_note(
        self,
        *,
        phrases_completed_in_arc: int = 0,
        consecutive_misses_on_retry: int = 1,
    ) -> str:
        """Structured pronunciation evidence injected into Gemma's current user turn."""
        missing = ", ".join(self.missing_words) if self.missing_words else "none"
        on_pass = (
            "TEACH_ONE_RELATED_PHRASE" if phrases_completed_in_arc == 0 else "ASK_WHAT_TO_TRANSLATE_NEXT"
        )
        on_retry = (
            "OFFER_RETRY_OR_MOVE_ON" if consecutive_misses_on_retry >= 2 else "COACH_AND_RETRY"
        )
        if self.backend == "azure":
            next_step = on_pass if self.verdict == "PASS" else on_retry
            word_bits: list[str] = []
            for item in self.word_scores:
                w = item.get("word", "")
                sc = item.get("score_pct")
                err = item.get("error_type", "None")
                weak_ph = item.get("weak_phonemes") or []
                weak_syl = item.get("weak_syllables") or []
                detail = f"{w}:{sc}%"
                tags: list[str] = []
                if err and err != "None":
                    tags.append(str(err))
                if weak_syl:
                    syl_str = ", ".join(f"{s['syllable']}={s['score_pct']}%" for s in weak_syl[:3])
                    tags.append(f"weak syllables: {syl_str}")
                if weak_ph:
                    ph_str = ", ".join(f"{p['phoneme']}={p['score_pct']}%" for p in weak_ph[:3])
                    tags.append(f"weak phonemes: {ph_str}")
                if tags:
                    detail += f" ({'; '.join(tags)})"
                word_bits.append(detail)
            words_summary = "; ".join(word_bits) if word_bits else "none"
            return (
                f'<pronunciation_comparison backend="azure" verdict="{self.verdict}" '
                f'next_step="{next_step}" '
                f'pron_score="{self.closeness_pct}%" accuracy="{self.accuracy_score}%" '
                f'fluency="{self.fluency_score}%" completeness="{self.completeness_score}%" '
                f'pass_threshold="{self.pass_threshold_pct}%" expected_phrase="{self.expected_phrase}" '
                f'stt_heard="{self.heard_transcript}" missing_words="{missing}" '
                f'word_scores="{words_summary}" />'
            )
        next_step = on_pass if self.verdict == "PASS" else on_retry
        return (
            f'<pronunciation_comparison backend="lexical" verdict="{self.verdict}" '
            f'next_step="{next_step}" '
            f'score="{self.closeness_pct}%" pass_threshold="{self.pass_threshold_pct}%" '
            f'expected_phrase="{self.expected_phrase}" stt_heard="{self.heard_transcript}" '
            f'missing_words="{missing}" />'
        )


def resolve_thresholds(
    strictness: str = "balanced",
    custom_pass_threshold_pct: int | None = None,
) -> tuple[str, int]:
    """Resolve (strictness_label, pass_threshold_pct)."""
    key = strictness.strip().lower()
    preset = STRICTNESS_PRESETS.get(key, STRICTNESS_PRESETS["balanced"])
    pass_pct = (
        max(50, min(95, int(custom_pass_threshold_pct)))
        if custom_pass_threshold_pct is not None
        else preset["pass_threshold_pct"]
    )
    label = key if key in STRICTNESS_PRESETS else "custom"
    return label, pass_pct


def compute_stars(verdict: str, score_pct: int, pass_threshold_pct: int) -> int:
    """Map verdict and 0-100 score to a 0-3 star rating."""
    if verdict == "PASS":
        return 3 if score_pct >= min(85, pass_threshold_pct + 8) else 2
    if verdict == "CLOSE_RETRY":
        return 2 if score_pct >= pass_threshold_pct - 12 else 1
    return 1 if score_pct >= 45 else 0


def assess_pronunciation(
    *,
    expected_phrase: str,
    heard_transcript: str,
    strictness: str = "balanced",
    custom_pass_threshold_pct: int | None = None,
) -> PronunciationAssessment:
    """Mode 1 (Quickstart): simple normalized word coverage + character ratio."""
    label, pass_pct = resolve_thresholds(strictness, custom_pass_threshold_pct)
    norm_expected = _normalize(expected_phrase)
    norm_heard = _normalize(heard_transcript)
    exp_tokens = norm_expected.split()
    heard_tokens = norm_heard.split()

    remaining = list(heard_tokens)
    matched = 0
    missing_words: list[str] = []
    for tok in exp_tokens:
        if tok in remaining:
            matched += 1
            remaining.remove(tok)
        else:
            missing_words.append(tok)

    word_coverage = (matched / len(exp_tokens)) if exp_tokens else 0.0
    char_ratio = difflib.SequenceMatcher(None, norm_expected, norm_heard).ratio()
    text_match_pct = max(0, min(100, round((0.55 * word_coverage + 0.45 * char_ratio) * 100)))

    if not missing_words and text_match_pct >= pass_pct:
        verdict = "PASS"
    elif text_match_pct >= max(45, pass_pct - 18):
        verdict = "CLOSE_RETRY"
    else:
        verdict = "MISSED_RETRY"

    return PronunciationAssessment(
        expected_phrase=expected_phrase,
        heard_transcript=heard_transcript,
        closeness_pct=text_match_pct,
        text_match_pct=text_match_pct,
        pass_threshold_pct=pass_pct,
        strictness=label,
        verdict=verdict,
        stars=compute_stars(verdict, text_match_pct, pass_pct),
        backend="lexical",
        missing_words=missing_words,
    )


def build_azure_assessment_header(expected_phrase: str) -> str:
    """Build Base64-encoded JSON header required by Azure Pronunciation Assessment REST v1."""
    cfg = {
        "ReferenceText": expected_phrase,
        "GradingSystem": "HundredMark",
        "Granularity": "Phoneme",
        "Dimension": "Comprehensive",
        "PhonemeAlphabet": "IPA",
        "EnableMiscue": True,
    }
    return base64.b64encode(json.dumps(cfg, ensure_ascii=False).encode("utf-8")).decode("ascii")


def parse_azure_pronunciation_response(
    payload: dict[str, Any],
    *,
    base: PronunciationAssessment,
    latency_ms: float | None = None,
) -> PronunciationAssessment | None:
    """Parse Azure REST v1 JSON into PronunciationAssessment with per-word floor enforcement."""
    if payload.get("RecognitionStatus") != "Success":
        return None
    nbest = payload.get("NBest") or []
    if not nbest or not isinstance(nbest[0], dict):
        return None

    best = nbest[0]
    pa = best.get("PronunciationAssessment") if isinstance(best.get("PronunciationAssessment"), dict) else best

    accuracy = round(float(pa.get("AccuracyScore", 0.0)))
    fluency = round(float(pa.get("FluencyScore", 0.0)))
    completeness = round(float(pa.get("CompletenessScore", 0.0)))
    pron_score = round(float(pa.get("PronScore", accuracy)))

    pass_pct = base.pass_threshold_pct
    word_floor_pct = max(45, pass_pct - 10)
    word_scores: list[dict[str, Any]] = []
    missing_words: list[str] = []
    has_bad_word = False
    min_word_score = 100

    for w in best.get("Words") or []:
        if not isinstance(w, dict):
            continue
        word_text = str(w.get("Word") or "").strip()
        if not word_text:
            continue
        wpa = w.get("PronunciationAssessment") if isinstance(w.get("PronunciationAssessment"), dict) else w
        err_type = str(wpa.get("ErrorType") or "None")
        if err_type == "Insertion":
            continue
        w_score = round(float(wpa.get("AccuracyScore", 0.0)))
        if err_type == "Omission":
            missing_words.append(word_text)
            has_bad_word = True
            w_score = 0
        else:
            min_word_score = min(min_word_score, w_score)
            if err_type == "Mispronunciation" or w_score < word_floor_pct:
                has_bad_word = True

        weak_syllables: list[dict[str, Any]] = []
        for s in w.get("Syllables") or []:
            if not isinstance(s, dict):
                continue
            spa = s.get("PronunciationAssessment") if isinstance(s.get("PronunciationAssessment"), dict) else s
            s_score = round(float(spa.get("AccuracyScore", 100.0)))
            syl = str(s.get("Grapheme") or s.get("Syllable") or "").strip()
            if syl and s_score < pass_pct:
                weak_syllables.append({"syllable": syl, "score_pct": s_score})
        weak_syllables.sort(key=lambda item: item["score_pct"])

        weak_phonemes: list[dict[str, Any]] = []
        for p in w.get("Phonemes") or []:
            if not isinstance(p, dict):
                continue
            ppa = p.get("PronunciationAssessment") if isinstance(p.get("PronunciationAssessment"), dict) else p
            p_score = round(float(ppa.get("AccuracyScore", 100.0)))
            ph = str(p.get("Phoneme") or "").strip()
            if ph and p_score < pass_pct:
                weak_phonemes.append({"phoneme": ph, "score_pct": p_score})
        weak_phonemes.sort(key=lambda item: item["score_pct"])

        word_scores.append(
            {
                "word": word_text,
                "norm": _normalize(word_text),
                "score_pct": w_score,
                "error_type": err_type,
                "weak_syllables": weak_syllables[:3],
                "weak_phonemes": weak_phonemes[:3],
            }
        )

    # Enforce single-word floor: even in a long phrase, one badly mispronounced or omitted word blocks PASS
    if not has_bad_word and not missing_words and pron_score >= pass_pct and completeness >= 80:
        verdict = "PASS"
    elif pron_score >= max(45, pass_pct - 20) and completeness >= 50:
        verdict = "CLOSE_RETRY"
    else:
        verdict = "MISSED_RETRY"

    effective_score = min(pron_score, min_word_score + 15) if has_bad_word else pron_score
    return PronunciationAssessment(
        expected_phrase=base.expected_phrase,
        heard_transcript=base.heard_transcript,
        closeness_pct=max(0, min(100, effective_score)),
        text_match_pct=base.text_match_pct,
        pass_threshold_pct=pass_pct,
        strictness=base.strictness,
        verdict=verdict,
        stars=compute_stars(verdict, effective_score, pass_pct),
        backend="azure",
        accuracy_score=accuracy,
        fluency_score=fluency,
        completeness_score=completeness,
        latency_ms=latency_ms,
        word_scores=word_scores,
        missing_words=missing_words,
    )


async def score_with_azure_async(
    *,
    base: PronunciationAssessment,
    turn_pcm: bytes,
    sample_rate: int,
    target_language: str,
    azure_speech_key: str,
    azure_speech_region: str,
) -> PronunciationAssessment:
    """POST the learner's 16kHz turn WAV to Azure Speech Pronunciation Assessment REST v1."""
    locale = AZURE_LANGUAGE_LOCALES.get(target_language.strip().lower(), "es-ES")
    region = azure_speech_region.strip().lower() or "uksouth"
    url = (
        f"https://{region}.stt.speech.microsoft.com/speech/recognition/conversation/"
        f"cognitiveservices/v1?language={locale}&format=detailed"
    )
    wav_bytes = pcm_to_wav_bytes(turn_pcm, sample_rate=sample_rate)
    headers = {
        "Ocp-Apim-Subscription-Key": azure_speech_key,
        "Content-Type": f"audio/wav; codecs=audio/pcm; samplerate={sample_rate}",
        "Accept": "application/json",
        "Pronunciation-Assessment": build_azure_assessment_header(base.expected_phrase),
    }

    t0 = time.perf_counter()
    try:
        client = _get_azure_http_client()
        resp = await client.post(url, headers=headers, content=wav_bytes)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        logger.warning("Azure Pronunciation Assessment request failed: %s", exc)
        base.fallback_reason = f"azure request error: {exc}"
        return base

    if resp.status_code != 200:
        logger.warning("Azure Pronunciation Assessment HTTP %s: %s", resp.status_code, resp.text[:200])
        base.fallback_reason = f"azure HTTP {resp.status_code}"
        return base

    try:
        payload = resp.json()
    except Exception as exc:
        base.fallback_reason = f"azure invalid JSON: {exc}"
        return base

    parsed = parse_azure_pronunciation_response(payload, base=base, latency_ms=latency_ms)
    if parsed is None:
        status = payload.get("RecognitionStatus", "unknown")
        logger.info("Azure Pronunciation Assessment status=%s (%.0fms)", status, latency_ms)
        base.fallback_reason = f"azure status: {status}"
        return base

    logger.info(
        "Azure Pronunciation Assessment (%s, %.0fms): pron=%s%% acc=%s%% flu=%s%% comp=%s%% verdict=%s",
        locale,
        latency_ms,
        parsed.closeness_pct,
        parsed.accuracy_score,
        parsed.fluency_score,
        parsed.completeness_score,
        parsed.verdict,
    )
    return parsed


async def score_pronunciation_async(
    *,
    expected_phrase: str,
    heard_transcript: str,
    turn_pcm: bytes | None = None,
    sample_rate: int = 16000,
    target_language: str = "Spanish",
    backend: str = "lexical",
    strictness: str = "balanced",
    custom_pass_threshold_pct: int | None = None,
    azure_speech_key: str = "",
    azure_speech_region: str = "uksouth",
) -> PronunciationAssessment:
    """Score a learner's repeat-back using `lexical` or `azure`."""
    base = assess_pronunciation(
        expected_phrase=expected_phrase,
        heard_transcript=heard_transcript,
        strictness=strictness,
        custom_pass_threshold_pct=custom_pass_threshold_pct,
    )

    if backend == "azure":
        if not azure_speech_key:
            base.fallback_reason = "AZURE_SPEECH_KEY not configured in poc/.env"
            return base
        if not turn_pcm or len(turn_pcm) < 1600:
            base.fallback_reason = "no turn audio captured for Azure Pronunciation Assessment"
            return base
        return await score_with_azure_async(
            base=base,
            turn_pcm=turn_pcm,
            sample_rate=sample_rate,
            target_language=target_language,
            azure_speech_key=azure_speech_key,
            azure_speech_region=azure_speech_region,
        )

    return base
