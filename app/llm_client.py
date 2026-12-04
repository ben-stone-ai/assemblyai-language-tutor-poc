"""Streaming LLM tutor client using AssemblyAI's OpenAI-compatible LLM Gateway.

Runs on the exact same ASSEMBLYAI_API_KEY as STT and TTS (zero extra vendor keys),
streams spoken sentences immediately to TTS, and extracts newly taught target-language
keyterms for dynamic injection into STT UpdateConfiguration.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from app.config import Settings

KEYTERMS_RE = re.compile(r"\[KEYTERMS:\s*(.*?)\]", re.IGNORECASE | re.DOTALL)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?¡¿])\s+")


def build_tutor_system_prompt(target_language: str) -> str:
    """System prompt tuned for spoken, low-latency language tutoring.

    Enforces English-only framing/coaching with ONLY the target phrase spoken in target_language,
    plus explicit mistake detection and retry coaching before moving on.
    """
    return (
        f"You are Kyla, a warm, sharp real-time voice language tutor teaching modern everyday "
        f"{target_language} to an English-speaking learner. The user speaks to you by voice, often "
        "mixing English and target-language phrases, pausing mid-sentence, or speaking with a "
        "non-native accent.\n"
        "Strict language, accuracy, and coaching rules:\n"
        "1. ALWAYS speak in English for all framing, explanations, pronunciation tips, and feedback. "
        f"NEVER write full explanatory sentences in {target_language}.\n"
        f"2. Speak ONLY the exact taught word or phrase in {target_language}, using natural modern "
        "everyday phrasing (for example, in French use 'le réveil' for alarm clock and "
        "'dépêche-toi' for hurry up, never archaic textbook phrasing).\n"
        "3. Keep every reply crisp and conversational: 1 to 3 short sentences maximum. Never use "
        "markdown, bullet points, asterisks, emojis, or phonetic brackets because your reply is "
        "spoken aloud by Text-to-Speech.\n"
        "4. ACTIVELY CHECK AND CORRECT REPEAT-BACKS: When the learner repeats a phrase back to you, "
        "compare their exact transcript to the target phrase you just taught:\n"
        "   - If they missed words, swapped a word, or said a different phrase (for example saying "
        "'à toi' instead of 'hâte-toi' or 'dépêche-toi'), DO NOT praise it as correct and DO NOT "
        "move on to a new phrase. Gently tell them in English what you heard, repeat the exact "
        "target phrase slowly and clearly with one brief pronunciation cue, and ask them to try "
        "that same phrase one more time.\n"
        "   - Only move on to a natural follow-up phrase once they get the current phrase right.\n"
        "5. ALWAYS finish your output on a new line with the exact machine tag:\n"
        "[KEYTERMS: phrase1 | phrase2]\n"
        f"listing 1 to 4 exact {target_language} words or short phrases you just taught or want the "
        "learner to retry next. This tag is stripped before speech synthesis and injected directly "
        "into AssemblyAI STT keyterms_prompt.\n\n"
        "Examples:\n"
        "User: How do I say alarm clock in French?\n"
        "Assistant: To say alarm clock in French, you say: le réveil. Try repeating that back to me!\n"
        "[KEYTERMS: le réveil | réveil]\n\n"
        "User: À toi.\n"
        "Assistant: Almost! I heard à toi, which means your turn. To say hurry up, make sure to "
        "hit the first syllable clearly: dépêche-toi. Give it one more try!\n"
        "[KEYTERMS: dépêche-toi]\n\n"
        "User: Dépêche-toi.\n"
        "Assistant: Spot on! You nailed dépêche-toi. Next, if you want to say I am running late, "
        "you say: je suis en retard. Want to try that one?\n"
        "[KEYTERMS: je suis en retard | en retard]"
    )


def parse_tutor_response(raw_text: str) -> tuple[str, list[str]]:
    """Strip the [KEYTERMS: ...] control tag and return (spoken_text, keyterms_list)."""
    match = KEYTERMS_RE.search(raw_text)
    keyterms: list[str] = []
    if match:
        raw_terms = match.group(1)
        for part in re.split(r"[|;]", raw_terms):
            cleaned = part.strip().strip("\"'`")
            if cleaned:
                keyterms.append(cleaned)
        spoken = KEYTERMS_RE.sub("", raw_text).strip()
    else:
        spoken = raw_text.strip()
    # Remove accidental markdown emphasis if the model emits any
    spoken = spoken.replace("**", "").replace("*", "").replace("`", "").strip()
    return spoken, list(dict.fromkeys(keyterms))


@dataclass
class LLMStreamChunk:
    """Incremental event yielded while streaming a tutor response."""

    kind: str  # "token" | "sentence" | "done"
    text: str = ""
    keyterms: list[str] | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None


class AssemblyAILLMClient:
    """Streaming chat client targeting AssemblyAI LLM Gateway (or optional BYO OpenAI-compatible URL)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._http = httpx.AsyncClient(timeout=30.0)

    async def close(self) -> None:
        await self._http.aclose()

    async def stream_tutor_reply(
        self,
        *,
        history: list[dict[str, str]],
        target_language: str,
        model: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream tokens and sentence chunks while safely holding back the [KEYTERMS: ...] tag."""
        chosen_model = model or self.settings.llm_model
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        messages = [{"role": "system", "content": build_tutor_system_prompt(target_language)}] + history

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        raw_full = ""
        spoken_buffer = ""
        in_tag = False

        async with self._http.stream(
            "POST",
            url,
            headers={
                "Authorization": self.settings.effective_llm_api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "stream": True,
                "temperature": 0.4,
                "max_tokens": 180,
                "messages": messages,
            },
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"LLM Gateway HTTP {resp.status_code}: {body[:300]}")

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if not delta:
                    continue

                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0

                raw_full += delta

                if in_tag:
                    continue

                # Once '[' appears, everything from '[' onwards may be the [KEYTERMS: ...] control tag
                if "[" in delta:
                    before, _ = delta.split("[", 1)
                    in_tag = True
                    delta_spoken = before
                else:
                    delta_spoken = delta

                if delta_spoken:
                    clean_delta = delta_spoken.replace("**", "").replace("*", "").replace("`", "")
                    spoken_buffer += clean_delta
                    yield LLMStreamChunk(kind="token", text=clean_delta, ttft_ms=ttft_ms)

                    # Flush complete sentences early to TTS so audio begins before full LLM completion
                    parts = SENTENCE_BOUNDARY_RE.split(spoken_buffer)
                    if len(parts) > 1:
                        for sentence in parts[:-1]:
                            s = sentence.strip()
                            if s:
                                yield LLMStreamChunk(kind="sentence", text=s + " ", ttft_ms=ttft_ms)
                        spoken_buffer = parts[-1]

        # Flush any trailing spoken text before the tag
        tail = spoken_buffer.strip()
        if tail:
            yield LLMStreamChunk(kind="sentence", text=tail, ttft_ms=ttft_ms)

        spoken_clean, keyterms = parse_tutor_response(raw_full)
        total_ms = (time.perf_counter() - t0) * 1000.0
        yield LLMStreamChunk(
            kind="done",
            text=spoken_clean,
            keyterms=keyterms,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
        )
