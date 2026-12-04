# AssemblyAI Language-Learning Voice Agent: Reference POC & Technical Evaluation Suite

A production-oriented reference voice agent and apples-to-apples technical evaluation harness built for a **rip-and-replace evaluation** of a language-learning voice tutor on **AssemblyAI**.

The entire end-to-end voice stack runs on a **single `ASSEMBLYAI_API_KEY`**:
- **Streaming STT**: `assemblyai-stt-3-7-realtime-agent` (single-stream 32-language detection, code-switching, semantic endpointing, live mid-stream `UpdateConfiguration` with `keyterms_prompt` and `agent_context`)
- **LLM Reasoning**: AssemblyAI LLM Gateway (`gemma-4-31b` / `qwen3.5-4b-32k-fast`, OpenAI-compatible; optional BYO-LLM via `LLM_BASE_URL`)
- **Streaming TTS**: `AssemblyAI-TTS-1` (cross-lingual voice across English, Spanish, French, German, Italian, Portuguese; ~90-190ms TTFA; `WordBoundaries` karaoke sync; instant `Cancel` barge-in)

---

## 1. Business Framing & Working Assumptions

For this rip-and-replace evaluation, the POC and benchmark harness are anchored around three commercial hypotheses typical of a consumer language-learning app:

1. **Primary Trigger (Learner Retention & Conversion)**: Learners churn when the voice agent mishears mid-sentence language switching (*"How do you say la cuenta, por favor?"*), rejects non-native accented repeat-backs, or interrupts hesitant mid-thought pauses.
2. **Commercial Constraint (Consumer Unit Economics & Latency)**: Consumer subscriptions have tight margins. Consolidating STT + TTS onto AssemblyAI keeps voice COGS under **$0.01 per learner minute** (<$0.10 per 10-minute session) while maintaining snappy voice-to-voice responsiveness.
3. **Migration & Privacy (Low-Friction Swap & EU GDPR)**: Engineering needs a drop-in migration path without rewriting their transport stack, plus clean EU data residency (`streaming.eu.assemblyai.com` and `tts.eu.assemblyai.com`), Zero Data Retention, and PII controls for European learners.

---

## 2. Architecture: Full-Duplex Pipeline & Dynamic Keyterms Feedback Loop

The standout product differentiator for language learning sits inside the cascade loop: when the tutor teaches a new foreign word or phrase, the app extracts the target phrase and pushes a live mid-stream **`UpdateConfiguration`** frame (`keyterms_prompt` + `agent_context`) to AssemblyAI STT **before the learner repeats it back**.

```mermaid
flowchart LR
    Mic["Browser Mic / Sample 16kHz PCM<br/>(AudioWorklet 100ms chunks)"] --> WS["FastAPI Orchestrator<br/>(app/server.py)"]
    WS -->|"Binary pcm_s16le"| STT["AssemblyAI STT-3.7 Agent<br/>wss://streaming.eu.assemblyai.com/v3/ws"]
    STT -->|"SpeechStarted (Barge-In)"| WS
    STT -->|"Turn (end_of_turn: true)"| LLM["AssemblyAI LLM Gateway<br/>/v1/chat/completions (SSE)"]
    LLM -->|"Extracted [KEYTERMS] + agent_context"| Update["Live UpdateConfiguration<br/>(keyterms_prompt + agent_context)"]
    Update -->|"No reconnect"| STT
    LLM -->|"Sentence-streamed text"| TTS["AssemblyAI-TTS-1<br/>wss://tts.eu.assemblyai.com/v1/ws"]
    TTS -->|"24kHz PCM Audio + WordBoundaries"| UI["WebAudio Player + Karaoke Sync<br/>+ Live Latency / Cost HUD"]
```

---

## 3. Quickstart (Under 60 Seconds, Single API Key)

### Prerequisites
- Python 3.11+ (managed automatically by [`uv`](https://docs.astral.sh/uv/), matching AssemblyAI's official reference voice-agent repositories)
- One `ASSEMBLYAI_API_KEY`

### Option A: Using `uv` (Recommended)
```bash
git clone <your-repo-url>
cd poc
cp .env.example .env
# Add your ASSEMBLYAI_API_KEY inside .env

uv sync
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

### Option B: Standard `venv` + `pip`
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your ASSEMBLYAI_API_KEY inside .env

uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in Chrome/Edge:
1. Click **Start Voice Session** and ask *"How do I ask for the check in Spanish?"* (or click any **Stream Sample 16kHz Clip** button to run real audio through AssemblyAI without a microphone).
2. Watch the **Dynamic Keyterms** bar update live via `UpdateConfiguration`, toggle **Keyterms ON / OFF** to compare recognition live, and inspect every AssemblyAI frame in the **Wire Protocol Inspector**.

---

## 4. Running the Apples-to-Apples Technical Evaluation Harness

The `eval/` suite is designed to be handed directly to a prospect's engineering team for a fair Proof of Value (POV):

```bash
# Run Keyterms OFF vs. Dynamic Keyterms + Context ON on committed 16kHz PCM fixtures
uv run python -m eval.run_eval

# Also compare STT-3.7 Realtime Agent ($0.45/hr) vs. STT-3.7 Realtime ($0.30/hr cost tier)
uv run python -m eval.run_eval --compare-tiers

# Run unit tests & lint checks
uv run pytest -v
uv run ruff check app eval examples tests
```

Outputs are written to `eval/latest_report.md` and `eval/latest_report.json` (automatically surfaced in the web UI's Benchmark Snapshot card).

### What the Evaluation Harness Validates
1. **Pre-Flight Audio & Truth-File Sanity Gate (`eval/audio_validator.py`)**: Catches the three most common causes of distorted customer benchmarks before running a single model: mismatched sample rates/channels, silent/clipped audio, and inconsistent Unicode/punctuation normalization across providers.
2. **Pluggable Provider Contract (`eval/adapters.py`)**: Implements `StreamingSTTAdapter` so the customer can wrap their incumbent provider (`IncumbentAdapterTemplate`) and feed both providers identical 100ms 16kHz PCM chunks, identical normalization, and identical timing clocks.
3. **Business-Anchored Metrics (`eval/run_eval.py`)**:
   - **Code-Switching WER** (multilingual Levenshtein WER on mixed English + Spanish/French/German utterances)
   - **Target-Phrase Recall (Keyterms OFF vs. ON)** (% capture of taught foreign words/phrases)
   - **Premature Cutoff Rate & End-of-Turn Latency (p50/p95)** (tested with an explicit 850ms mid-sentence learner pause)
   - **Projected Cost per 1,000 Learner Minutes** (combined STT session billing + TTS character billing)

> **Note on Fixtures**: The 6 committed WAV clips in `eval/fixtures/` were synthesized at `16000 Hz` mono `pcm_s16le` via `AssemblyAI-TTS-1` (including an 850ms mid-sentence silence pause) so any reviewer can reproduce the full harness out of the box. In a live customer POV, swap in 50-100 real learner recordings (including non-native accents and background noise) and run `eval/audio_validator.py` first.

### Live Baseline Results (`eval/latest_report.md`, EU Region)

| Run | Model | Keyterms | Avg WER | Target-Phrase Recall | Premature Cutoff Rate | Est. $/1k Learner Min |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| STT-3.7 Agent (Keyterms OFF) | `assemblyai-stt-3-7-realtime-agent` | OFF | 0.0% | 100.0% (8/8) | 0.0% | $9.30 |
| STT-3.7 Agent (Keyterms ON) | `assemblyai-stt-3-7-realtime-agent` | ON + Context | 0.0% | 100.0% (8/8) | 0.0% | $9.30 |
| STT-3.7 Realtime ($0.30/hr tier) | `assemblyai-stt-3-7-realtime` | ON + Context | 0.0% | 100.0% (8/8) | 0.0% | $6.80 |

**Key benchmark observations:**
- **Zero premature cutoffs on hesitant pauses**: On `hesitant_pause_es.wav` (containing an explicit 850ms mid-sentence silence gap after *"Um, how do you say..."*), AssemblyAI held the thought open as a single turn (`Turns: 1`, `0.0% WER`).
- **Context carryover and keyterms on cold foreign words**: When `repeat_spanish_table.wav` (*"Quisiera una mesa para dos, por favor."*) ran cold in an isolated session without prior Spanish context or `keyterms_prompt`, `"Quisiera"` drifted to `"Cuisinera"` (`14.3% WER`); with session context or dynamic `keyterms_prompt` active, recognition locked onto `"Quisiera"` (`0.0% WER`).
- **Why synthetic audio is only the regression floor**: Clean TTS fixtures verify pipeline correctness and regression safety, not real-world noisy/accented difficulty. In a live customer POV, swapping in 50-100 real accented learner clips and cafe/commute noise is where dynamic `keyterms_prompt`, Voice Focus, and `stt-3-7-realtime-agent` vs. `stt-3-7-realtime` separation becomes decisive.

---

## 5. Key Engineering Decisions & Production Trade-Offs

| Decision | Choice in This POC | Why / Production Trade-Off |
| :--- | :--- | :--- |
| **STT Model** | `assemblyai-stt-3-7-realtime-agent` ($0.45/hr) | Built for voice agents: semantic endpointing holds hesitant learner pauses open while firing rapidly on complete turns, plus single-stream 32-language detection and live `keyterms_prompt` + `agent_context`. Use `--compare-tiers` or the UI dropdown to benchmark against `assemblyai-stt-3-7-realtime` ($0.30/hr) if minimizing COGS is the top priority. |
| **Transport (POC vs. Production)** | Direct FastAPI + raw AssemblyAI v3/v1 WebSockets | Maximizes wire-level transparency in the POC (every `UpdateConfiguration`, `Turn`, `WordBoundaries`, and `Terminate` frame is visible live with a single API key and zero WebRTC native build friction). In production over mobile/lossy networks at scale, migrate media transport to WebRTC via **Pipecat** (`pipecat-ai[assemblyai]`) or **LiveKit** (`livekit-agents[assemblyai]`). See [examples/pipecat_migration.py](examples/pipecat_migration.py). |
| **Session-Duration Billing Hygiene** | Explicit `Terminate` + `try/finally` + 90s idle watchdog | AssemblyAI streaming STT is billed by open WebSocket session duration. Every disconnect, error, or 90-second idle period sends `{"type": "Terminate"}`, logs server-reported `session_duration_seconds`, and closes sockets cleanly so idle mobile tabs cannot silently burn margin. |
| **Audio Fundamentals** | Browser `AudioWorklet` -> `16000 Hz` mono `pcm_s16le` (100ms chunks); TTS playback at `24000 Hz` mono `pcm_s16le` | Explicit sample-rate resampling and 100ms chunk cadence prevent codec/resampling distortion during both live tutoring and offline eval runs. |
| **Single-Key Stack + BYO-LLM Option** | AssemblyAI LLM Gateway (`gemma-4-31b` / `qwen3.5-4b-32k-fast`) | Zero extra vendor keys for instant evaluation; set `LLM_BASE_URL` and `LLM_API_KEY` in `.env` to keep a customer's existing OpenAI, Anthropic, or Bedrock LLM untouched during rip-and-replace. |

---

## 6. How We Run the Customer Evaluation (2-Week POV to Production)

1. **Discovery & Success Criteria Up Front (Day 1-2)**: Align with the business sponsor (churn/conversion KPI and target $/learner-min ceiling) and engineering leads (current pipeline, incumbent failure modes, audio codec specs).
2. **Dataset Audit & Apples-to-Apples Benchmark (Day 3-5)**: Collect 50-100 representative learner clips (code-switching, non-native accents, hesitant pauses, cafe/commute noise). Run `eval/audio_validator.py` to eliminate bad truth files or sample-rate mismatches, then benchmark AssemblyAI vs. the incumbent via `eval/adapters.py`.
3. **Interactive Tutor Pilot & Dynamic Keyterms Tuning (Week 2)**: Tune `min_turn_silence`, `max_turn_silence`, `vad_threshold`, and dynamic `keyterms_prompt` injection in a shared customer Slack channel using real learner flows.
4. **Migration & Production Rollout**: Swap STT and TTS cleanly inside their existing Pipecat or LiveKit stack (`examples/pipecat_migration.py`), leverage AssemblyAI's unlimited concurrency (no capacity reservations), verify EU compliance, and hand off cleanly to AssemblyAI Forward Deployed Engineers for production scaling.

### Security, Privacy & EU GDPR Readiness

| Requirement | AssemblyAI Capability | Status in This POC |
| :--- | :--- | :--- |
| **EU Data Residency** | Dedicated EU AWS endpoints (`streaming.eu.assemblyai.com`, `tts.eu.assemblyai.com`) | Enabled by default (`ASSEMBLYAI_REGION=eu`) + live UI toggle |
| **No Training on Customer Audio** | Automatic no-training on EU endpoints; Zero Data Retention (ZDR) for streaming | Documented & supported |
| **PII Protection** | Configurable PII redaction (`redact_pii`) for learner names/emails/accounts | Supported on v3 streaming config |
| **Compliance & Scaling** | SOC 2 Type II, GDPR DPA, unlimited streaming concurrency | Production rollout checklist |

---

## 7. Repository Layout

```text
poc/
├── app/
│   ├── config.py              # Settings, US/EU endpoints, verified 2026 pricing
│   ├── stt_client.py          # Direct AssemblyAI v3 STT WS (UpdateConfiguration, Terminate)
│   ├── llm_client.py          # AssemblyAI LLM Gateway SSE client + [KEYTERMS] parser
│   ├── tts_client.py          # Direct AssemblyAI-TTS-1 WS (WordBoundaries, Cancel barge-in)
│   ├── telemetry.py           # Per-hop p50/p95 latency & consumer unit economics
│   ├── server.py              # FastAPI WebSocket orchestrator + 90s idle watchdog
│   └── static/index.html      # Full-duplex voice UI, karaoke sync, telemetry HUD, wire inspector
├── eval/
│   ├── audio_validator.py     # WAV header/signal audit, multilingual normalization, WER/recall
│   ├── adapters.py            # Pluggable StreamingSTTAdapter (AssemblyAI + Incumbent template)
│   ├── generate_fixtures.py   # Reproducible 16kHz PCM fixture generator
│   ├── fixtures/              # 6 committed 16kHz mono PCM WAV test clips + manifest.json
│   └── run_eval.py            # Apples-to-apples evaluation runner -> Markdown + JSON reports
├── examples/
│   └── pipecat_migration.py   # Drop-in Pipecat production migration snippet
├── tests/
│   └── test_smoke.py          # Fast unit tests (keyterms, telemetry, validator, FastAPI)
├── pyproject.toml             # uv / PEP 621 project & tool config
├── requirements.txt           # Standard pip fallback
└── .env.example               # Single-key environment template
```
