"""Structured JSON LLM tutor client using AssemblyAI's LLM Gateway.

Runs on the exact same ASSEMBLYAI_API_KEY as STT and TTS (zero extra vendor keys).
Returns one compact JSON object containing:
  - `is_attempt`: semantic decision of whether the learner was practicing the active phrase
  - `segments`: ordered English vs. target-language speech segments for dual TTS-1 routing
  - `english_phrase`, `target_phrase`: phrase card metadata
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import DEFAULT_LLM_BASE_URL, Settings

IPA_SLASH_RE = re.compile(r"/[^/\s]{1,24}/")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def build_tutor_system_prompt(
    target_language: str,
    already_taught: list[str] | None = None,
) -> str:
    """Concise, learner-driven system prompt returning structured JSON for TTS and UI."""
    taught = list(dict.fromkeys(p.strip() for p in (already_taught or []) if p and p.strip()))
    taught_line = (
        f"Already practiced this session (do not suggest again if asked for a new one): {', '.join(taught[:40])}.\n"
        if taught
        else ""
    )
    return (
        f"You are Kyla, a warm, sharp real-time voice language tutor teaching everyday {target_language} "
        "to an English-speaking learner.\n"
        "Respond ONLY with a single valid JSON object matching this exact schema:\n"
        "{\n"
        '  "is_attempt": boolean,\n'
        '  "segments": [{"lang": "english" | "target", "text": "spoken text"}],\n'
        '  "english_phrase": string or null,\n'
        '  "target_phrase": string or null\n'
        "}\n\n"
        "Rules:\n"
        "1. BILINGUAL SEGMENTS: Put ALL English framing, explanations, and pronunciation tips in "
        '{"lang": "english", ...} segments. Put EVERY '
        f"{target_language} phrase (keeping native punctuation like ¿...? or ¡...! inside) in "
        '{"lang": "target", ...} segments. When coaching pronunciation, keep target words inside '
        "the full short phrase (e.g., 'sube el volumen.' instead of isolating a bare single word "
        "'sube') so Text-to-Speech keeps natural native prosody and vowel endings. "
        "Keep replies conversational and short (1 to 3 sentences). Never use markdown, emojis, or /ipa/ slashes in segments.\n"
        "2. GUIDED 2-PHRASE MINI-ARC & RETRY FLOW:\n"
        "   - When the learner asks how to say a phrase (or asks to move on to a new phrase), teach the "
        "natural everyday phrase, set is_attempt=false, and fill english_phrase and target_phrase.\n"
        "   - When the user message includes <pronunciation_comparison ... />, FIRST decide semantically "
        "whether the learner was actually attempting the expected_phrase (is_attempt=true) OR asking "
        "a new question / talking to you in English (is_attempt=false). If is_attempt=false, ignore "
        "<pronunciation_comparison> completely and answer naturally.\n"
        "   - If is_attempt=true:\n"
        "     * When backend='azure': obey the provided deterministic verdict and pron_score directly. "
        "Note that stt_heard often looks correct even when Azure flags a Mispronunciation or low "
        "word/syllable/phoneme score (like saying Spanish 'baja' with an English hard J). Use word_scores "
        "and weak syllables/phonemes to give one specific, plain-English coaching cue for the mispronounced "
        "word (never speak raw IPA symbols).\n"
        "     * When backend='lexical': obey the provided verdict and score directly.\n"
        "     * ALWAYS follow the exact `next_step` directive in <pronunciation_comparison>:\n"
        "       - `TEACH_ONE_RELATED_PHRASE` (1st phrase passed, even if it took retries): Briefly "
        "celebrate, then IMMEDIATELY guide the learner to ONE natural related phrase they have not "
        "practiced yet (e.g. after 'sube el volumen', teach 'baja el volumen') and invite them to try "
        "it. Set english_phrase and target_phrase to that new related phrase. Do NOT ask what they want "
        "translated yet.\n"
        "       - `ASK_WHAT_TO_TRANSLATE_NEXT` (2nd phrase passed): Briefly celebrate and ask what phrase "
        "they would like translated next. Set english_phrase=null and target_phrase=null.\n"
        "       - `COACH_AND_RETRY` (1st miss on this phrase): Give one concise plain-English "
        "pronunciation cue for the biggest audible difference (never speak raw IPA symbols) and ask "
        "them to repeat the full phrase. Keep english_phrase and target_phrase set to that same phrase.\n"
        "       - `OFFER_RETRY_OR_MOVE_ON` (2+ misses in a row on this phrase): Give one brief "
        "encouraging tip, then explicitly ask whether they would like to retry this phrase or move on "
        "to a new phrase. Keep english_phrase and target_phrase set to that same phrase.\n"
        f"{taught_line}\n"
        "Example 1 (Learner asks):\n"
        '{"is_attempt": false, '
        '"segments": [{"lang": "english", "text": "To say turn the volume up in Spanish, you say:"}, '
        '{"lang": "target", "text": "sube el volumen."}, {"lang": "english", "text": "Try repeating that back to me!"}], '
        '"english_phrase": "Turn the volume up", "target_phrase": "sube el volumen"}\n\n'
        "Example 2 (1st phrase passed -> guide to 1 related phrase):\n"
        '{"is_attempt": true, '
        '"segments": [{"lang": "english", "text": "Spot on! Now for a related one, to say turn the volume down, say:"}, '
        '{"lang": "target", "text": "baja el volumen."}, {"lang": "english", "text": "Give that a try!"}], '
        '"english_phrase": "Turn the volume down", "target_phrase": "baja el volumen"}\n\n'
        "Example 3 (2nd phrase passed -> ask what to translate next):\n"
        '{"is_attempt": true, '
        '"segments": [{"lang": "english", "text": "Awesome, you nailed"}, '
        '{"lang": "target", "text": "baja el volumen."}, {"lang": "english", "text": "What would you like translated next?"}], '
        '"english_phrase": null, "target_phrase": null}\n\n'
        "Example 4 (2nd miss in a row -> offer retry or move on):\n"
        '{"is_attempt": true, '
        '"segments": [{"lang": "english", "text": "Close! Soften the J in the first word to a gentle breathy H in"}, '
        '{"lang": "target", "text": "baja el volumen."}, {"lang": "english", "text": "Would you like to retry this phrase or move on to a new one?"}], '
        '"english_phrase": "Turn the volume down", "target_phrase": "baja el volumen"}'
    )


@dataclass
class TutorReply:
    """Structured tutor response ready for UI rendering, grading state, and bilingual TTS."""

    is_attempt: bool = False
    segments: list[tuple[str, str]] = field(default_factory=list)
    english_phrase: str | None = None
    target_phrase: str | None = None
    latency_ms: float | None = None

    @property
    def spoken_text(self) -> str:
        return " ".join(txt for _, txt in self.segments if txt).strip()


def _clean_spoken(text: str) -> str:
    cleaned = IPA_SLASH_RE.sub("", text)
    cleaned = cleaned.replace("**", "").replace("*", "").replace("`", "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    """Parse raw LLM JSON output, tolerating optional markdown code fences or leading text."""
    stripped = raw_text.strip()
    if not stripped:
        return None
    fence = JSON_FENCE_RE.search(stripped)
    candidate = fence.group(1) if fence else stripped
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(candidate[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def parse_tutor_json(raw_text: str) -> TutorReply:
    """Parse structured JSON tutor response with graceful plain-text fallback."""
    data = _extract_json_dict(raw_text)
    if not data:
        fallback = _clean_spoken(raw_text)
        return TutorReply(segments=[("english", fallback)] if fallback else [])

    segments: list[tuple[str, str]] = []
    for item in data.get("segments") or []:
        if not isinstance(item, dict):
            continue
        lang_raw = str(item.get("lang") or "english").strip().lower()
        lang = "target" if lang_raw == "target" else "english"
        txt = _clean_spoken(str(item.get("text") or ""))
        if not txt:
            continue
        if segments and segments[-1][0] == lang:
            segments[-1] = (lang, f"{segments[-1][1]} {txt}".strip())
        else:
            segments.append((lang, txt))

    def _opt_str(key: str) -> str | None:
        val = data.get(key)
        if val is None:
            return None
        cleaned = str(val).strip().strip("/[]\"'`")
        return cleaned or None

    return TutorReply(
        is_attempt=bool(data.get("is_attempt", False)),
        segments=segments,
        english_phrase=_opt_str("english_phrase"),
        target_phrase=_opt_str("target_phrase"),
    )


class AssemblyAILLMClient:
    """JSON chat client targeting AssemblyAI LLM Gateway on the single ASSEMBLYAI_API_KEY."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # Fast 3s stall cutoff on first try + automatic retry so live turns never hang
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=2.0))

    async def close(self) -> None:
        await self._http.aclose()

    async def complete_tutor_reply(
        self,
        *,
        history: list[dict[str, str]],
        target_language: str,
        model: str | None = None,
        already_taught: list[str] | None = None,
    ) -> TutorReply:
        """Request one structured JSON tutor turn from AssemblyAI LLM Gateway."""
        chosen_model = model or self.settings.llm_model
        url = f"{DEFAULT_LLM_BASE_URL.rstrip('/')}/chat/completions"
        messages = [
            {
                "role": "system",
                "content": build_tutor_system_prompt(target_language, already_taught=already_taught),
            }
        ] + history

        payload: dict[str, Any] = {
            "model": chosen_model,
            "temperature": 0.3,
            "max_tokens": 280,
            "messages": messages,
        }
        # Gemma supports native JSON mode; qwen3.5 rejects response_format
        if not chosen_model.lower().startswith("qwen"):
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": self.settings.api_key,
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        resp: httpx.Response | None = None
        for attempt in range(2):
            req_timeout = httpx.Timeout(3.0 if attempt == 0 else 6.0, connect=2.0)
            try:
                resp = await self._http.post(url, headers=headers, json=payload, timeout=req_timeout)
                break
            except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                raise
        if resp is None:
            raise RuntimeError(f"LLM Gateway request failed: {last_exc}")
        if resp.status_code != 200:
            raise RuntimeError(f"LLM Gateway HTTP {resp.status_code}: {resp.text[:300]}")

        body = resp.json()
        raw_content = str((body.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        reply = parse_tutor_json(raw_content)
        reply.latency_ms = (time.perf_counter() - t0) * 1000.0
        return reply
