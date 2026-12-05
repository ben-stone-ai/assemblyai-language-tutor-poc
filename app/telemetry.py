"""Per-hop latency telemetry (p50/p95) and consumer unit-economics calculator."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from app.config import STT_PRICING_USD_PER_HOUR, TTS_PRICING_USD_PER_1M_CHARS


def percentile(values: list[float], pct: float) -> float | None:
    """Compute a linear-interpolated percentile (e.g., 50 or 95) in milliseconds."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 1)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 1)


@dataclass
class TurnMetrics:
    """Timing and usage telemetry for a single conversational turn."""

    turn_index: int
    transcript: str
    end_of_turn_confidence: float | None = None
    stt_final_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfa_ms: float | None = None
    voice_to_voice_ms: float | None = None
    tts_chars: int = 0


class SessionTelemetry:
    """Tracks real-time latency percentiles and AssemblyAI unit economics for a live session."""

    def __init__(self, stt_model: str = "assemblyai-stt-3-7-realtime-agent") -> None:
        self.stt_model = stt_model
        self.started_at = time.monotonic()
        self.turns: list[TurnMetrics] = []
        self.total_tts_chars: int = 0
        self.server_stt_session_seconds: float | None = None
        self.server_tts_chars: int | None = None

    @property
    def elapsed_seconds(self) -> float:
        if self.server_stt_session_seconds is not None:
            return self.server_stt_session_seconds
        return max(0.0, time.monotonic() - self.started_at)

    def record_turn(self, metrics: TurnMetrics) -> None:
        self.turns.append(metrics)
        self.total_tts_chars += metrics.tts_chars

    def set_server_termination(
        self,
        *,
        stt_session_seconds: float | None = None,
        tts_chars: int | None = None,
    ) -> None:
        if stt_session_seconds is not None:
            self.server_stt_session_seconds = stt_session_seconds
        if tts_chars is not None:
            self.server_tts_chars = tts_chars

    def snapshot(self) -> dict:
        """Return a JSON-serializable telemetry and unit-economics summary."""
        stt_vals = [t.stt_final_ms for t in self.turns if t.stt_final_ms is not None]
        llm_vals = [t.llm_ttft_ms for t in self.turns if t.llm_ttft_ms is not None]
        tts_vals = [t.tts_ttfa_ms for t in self.turns if t.tts_ttfa_ms is not None]
        v2v_vals = [t.voice_to_voice_ms for t in self.turns if t.voice_to_voice_ms is not None]

        stt_rate_hr = STT_PRICING_USD_PER_HOUR.get(self.stt_model, 0.45)
        stt_rate_min = stt_rate_hr / 60.0

        session_min = self.elapsed_seconds / 60.0
        billed_chars = self.server_tts_chars if self.server_tts_chars is not None else self.total_tts_chars

        stt_cost_usd = session_min * stt_rate_min
        tts_cost_usd = (billed_chars / 1_000_000.0) * TTS_PRICING_USD_PER_1M_CHARS
        total_cost_usd = stt_cost_usd + tts_cost_usd

        # Project cost per 1,000 learner minutes using observed chars/min once >=30s elapsed
        # (before 30s, use the typical 120 chars/min conversational tutor baseline to avoid early-turn spikes)
        chars_per_min = (billed_chars / session_min) if session_min >= 0.5 and billed_chars > 0 else 120.0
        tts_per_min = (chars_per_min / 1_000_000.0) * TTS_PRICING_USD_PER_1M_CHARS
        voice_per_min = stt_rate_min + tts_per_min
        cost_per_1k_min = voice_per_min * 1000.0

        last_turn = self.turns[-1] if self.turns else None

        return {
            "stt_model": self.stt_model,
            "turn_count": len(self.turns),
            "session_seconds": round(self.elapsed_seconds, 1),
            "tts_chars": billed_chars,
            "last_turn": {
                "stt_final_ms": round(last_turn.stt_final_ms, 1)
                if last_turn and last_turn.stt_final_ms is not None
                else None,
                "llm_ttft_ms": round(last_turn.llm_ttft_ms, 1)
                if last_turn and last_turn.llm_ttft_ms is not None
                else None,
                "tts_ttfa_ms": round(last_turn.tts_ttfa_ms, 1)
                if last_turn and last_turn.tts_ttfa_ms is not None
                else None,
                "voice_to_voice_ms": round(last_turn.voice_to_voice_ms, 1)
                if last_turn and last_turn.voice_to_voice_ms is not None
                else None,
                "end_of_turn_confidence": round(last_turn.end_of_turn_confidence, 3)
                if last_turn and last_turn.end_of_turn_confidence is not None
                else None,
            },
            "latency_ms": {
                "stt_final": {"p50": percentile(stt_vals, 50), "p95": percentile(stt_vals, 95)},
                "llm_ttft": {"p50": percentile(llm_vals, 50), "p95": percentile(llm_vals, 95)},
                "tts_ttfa": {"p50": percentile(tts_vals, 50), "p95": percentile(tts_vals, 95)},
                "voice_to_voice": {"p50": percentile(v2v_vals, 50), "p95": percentile(v2v_vals, 95)},
            },
            "economics": {
                "stt_usd_per_hour": stt_rate_hr,
                "tts_usd_per_1m_chars": TTS_PRICING_USD_PER_1M_CHARS,
                "stt_session_cost_usd": round(stt_cost_usd, 5),
                "tts_session_cost_usd": round(tts_cost_usd, 5),
                "session_cost_usd": round(total_cost_usd, 5),
                "projected_stt_per_1k_learner_min": round(stt_rate_min * 1000.0, 2),
                "projected_tts_per_1k_learner_min": round(tts_per_min * 1000.0, 2),
                "projected_usd_per_learner_min": round(voice_per_min, 5),
                "projected_usd_per_1k_learner_min": round(cost_per_1k_min, 2),
                "projected_10min_session_usd": round(voice_per_min * 10.0, 4),
            },
        }
