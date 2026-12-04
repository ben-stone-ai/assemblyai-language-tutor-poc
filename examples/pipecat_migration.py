"""Production Migration Reference: Drop-In Pipecat Integration with AssemblyAI.

Why the main POC uses direct FastAPI + WebSockets vs. why production uses Pipecat/LiveKit:
- The reference POC in `app/` uses raw WebSockets so developers and technical managers can
  inspect every AssemblyAI wire frame (live UpdateConfiguration keyterms_prompt, semantic
  Turn endpointing, WordBoundaries, and Terminate billing teardown) with a single API key.
- In production over mobile/lossy networks at scale, you do not hand-roll raw WebSockets:
  you run WebRTC media transport via Pipecat (`pipecat-ai[assemblyai]`) or LiveKit
  (`livekit-agents[assemblyai]`) with zero pipeline rewrite.

Install for Pipecat migration:
    pip install "pipecat-ai[assemblyai,daily,openai]"
"""

from __future__ import annotations

import os


def build_pipecat_assemblyai_pipeline():
    """Illustrative ~25-line drop-in swap replacing an incumbent STT/TTS with AssemblyAI."""
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.services.assemblyai.stt import AssemblyAIConnectionParams, AssemblyAISTTService
    from pipecat.services.assemblyai.tts import AssemblyAITTSService
    from pipecat.services.openai.llm import OpenAILLMService

    api_key = os.environ["ASSEMBLYAI_API_KEY"]

    # 1. Drop-in AssemblyAI STT-3.7 Realtime Agent (EU endpoint + semantic endpointing + keyterms)
    stt = AssemblyAISTTService(
        api_key=api_key,
        api_endpoint_base_url="wss://streaming.eu.assemblyai.com/v3/ws",
        connection_params=AssemblyAIConnectionParams(
            speech_model="assemblyai-stt-3-7-realtime-agent",
            sample_rate=16000,
            min_turn_silence=550,
            max_turn_silence=1600,
            keyterms_prompt=["la cuenta, por favor", "Quisiera una mesa para dos"],
        ),
    )

    # 2. Same single ASSEMBLYAI_API_KEY via AssemblyAI LLM Gateway (or keep customer's existing LLM)
    llm = OpenAILLMService(
        api_key=api_key,
        base_url="https://llm-gateway.assemblyai.com/v1",
        model="gemma-4-31b",
    )

    # 3. Drop-in AssemblyAI-TTS-1 (EU endpoint, cross-lingual voice, ~90ms TTFA, word timings)
    tts = AssemblyAITTSService(
        api_key=api_key,
        voice_id="aai-kyla",
        model="assemblyai-tts-1",
    )

    # Swap into your existing Pipecat WebRTC transport pipeline:
    # Pipeline([transport.input(), stt, context_aggregator.user(), llm, tts, transport.output(), context_aggregator.assistant()])
    return {"stt": stt, "llm": llm, "tts": tts, "pipeline_cls": Pipeline}
