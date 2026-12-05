# AssemblyAI Language-Learning Voice Agent: Reference POC & Technical Evaluation Suite

A production-oriented reference voice agent and technical evaluation harness built for a **rip-and-replace evaluation** of a language-learning voice tutor on **AssemblyAI**.

The entire end-to-end voice stack runs on a **single `ASSEMBLYAI_API_KEY`**:
- **Streaming STT**: `assemblyai-stt-3-7-realtime-agent` (single-stream 32-language detection, code-switching, hybrid acoustic + semantic endpointing, per-word timestamps, live mid-stream `UpdateConfiguration`)
- **LLM Reasoning**: AssemblyAI LLM Gateway (`gemma-4-31b` / `qwen3.5-4b-32k-fast`, zero markup on the same key)
- **Streaming TTS**: Dual prewarmed `AssemblyAI-TTS-1` sockets (`language=english` + `language=<target_language>` on the same `voice_id`, `$0` extra concurrency fees, ~90-190ms TTFA, instant `Cancel` barge-in)

---

## Contents

1. [Quickstart (Under 60 Seconds, Single API Key)](#1-quickstart-under-60-seconds-single-api-key)
2. [Customer Problem & Target Learner Experience](#2-customer-problem--target-learner-experience)
3. [Architecture & Key Engineering Decisions](#3-architecture--key-engineering-decisions)
4. [Technical Evaluation Plan & Benchmark Harness (`eval/`)](#4-technical-evaluation-plan--benchmark-harness-eval)
5. [Production Unit Economics (PAYGO, Per 1,000 Learner Minutes)](#5-production-unit-economics-paygo-per-1000-learner-minutes)
6. [Security, Privacy & EU GDPR Readiness](#6-security-privacy--eu-gdpr-readiness)
7. [Repository Layout](#7-repository-layout)

---

## 1. Quickstart (Under 60 Seconds, Single API Key)

### Prerequisites
- Python 3.11+ (managed automatically by [`uv`](https://docs.astral.sh/uv/))
- One `ASSEMBLYAI_API_KEY`

### Run with `uv` (Recommended)
```bash
git clone https://github.com/ben-stone-ai/assemblyai-language-tutor-poc.git
cd assemblyai-language-tutor-poc
cp .env.example .env
# Add your ASSEMBLYAI_API_KEY inside .env

uv sync
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in Chrome or Edge:
1. Click **Start call** and ask *"How do I ask for the check in Spanish?"* (or type a turn in the text box at the bottom if you do not have a microphone).
2. Watch the two-line **Phrase Completion** card populate (English + target language), see foreign phrases highlighted in cobalt in Kyla's live caption (matching the native `AssemblyAI-TTS-1` target socket), repeat the phrase aloud for live word tracking and a 3-star score, and inspect live latency, itemized voice cost, sequential evals, and raw AssemblyAI control frames in the right-hand inspector.

<details>
<summary>Optional: Production Pronunciation Grading (Azure AI Speech) &amp; Standard <code>pip</code> Fallback</summary>

#### Production Pronunciation Grading (Zero Extra Python Installs)
By default (with only `ASSEMBLYAI_API_KEY` set), repeat-back grading runs in zero-dependency **`lexical`** mode. To enable deterministic per-word and IPA phoneme accuracy scoring (~250-400ms on repeat-back turns only), add an Azure AI Speech key to `poc/.env`:

```env
AZURE_SPEECH_KEY=your_azure_speech_key_here
AZURE_SPEECH_REGION=uksouth
```

Restart the server. When `AZURE_SPEECH_KEY` is present (and `PRONUNCIATION_BACKEND` is not explicitly overridden), the app **automatically defaults to `azure`**; when omitted, it stays cleanly on `lexical`. You can also switch between backends live in the UI under **Optional Module: Attempt Grading**.

#### Standard `venv` + `pip` Fallback
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your ASSEMBLYAI_API_KEY inside .env

uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```
</details>

---

## 2. Customer Problem & Target Learner Experience

For a rip-and-replace evaluation with a consumer language-learning app, the POC and benchmark suite are anchored around three commercial hypotheses:

1. **Learner Retention & Conversion (Core Product Accuracy)**: Learners churn when a voice tutor mishears mid-sentence language switching (*"How do you say la cuenta, por favor?"*), interrupts hesitant mid-thought pauses, or fails to catch pronunciation mistakes honestly.
2. **Consumer Unit Economics & Responsiveness**: Consumer subscriptions run on tight margins. Consolidating STT, LLM Gateway, and dual-socket TTS onto AssemblyAI keeps the full core stack under **$0.01 per learner minute** (<$0.10 per 10-minute session) while maintaining low voice-to-voice latency.
3. **Low-Friction Migration & EU GDPR**: Engineering needs a clean swap without rewriting their transport stack, plus dedicated EU data residency (`streaming.eu.assemblyai.com` and `tts.eu.assemblyai.com`), Zero Data Retention, and PII controls for European learners.

### Target Learner Flow

| Step | What Happens | Why It Matters for Retention |
| :--- | :--- | :--- |
| **1. Learner asks naturally** | Asks how to say a word or phrase, mixing languages or pausing mid-thought without toggling modes | Removes friction and lets beginners speak naturally from the first turn |
| **2. Tutor listens patiently** | Holds hesitant pauses open until the thought finishes and captures exact verbs and foreign words | Prevents premature cutoffs and misheard target phrases |
| **3. Tutor teaches bilingually** | Explains briefly in English, speaks the phrase with a native accent, and invites the learner to try | Keeps coaching clear while modelling authentic native pronunciation |
| **4. Learner repeats aloud** | Practises saying the phrase back naturally, with instant barge-in to interrupt or ask for it slower | Feels like a real human tutor instead of a walkie-talkie |
| **5. Optional attempt feedback** | Checks how close the attempt sounded, coaches missed sounds to retry, or moves to the next phrase | Builds speaking confidence with honest, actionable feedback |

---

## 3. Architecture & Key Engineering Decisions

The architecture keeps focus squarely on the core product experience (a learner asks how to say a word or phrase, and the tutor teaches it naturally) while isolating optional repeat-back grading in a clean downstream module (`app/pronunciation.py`).

**End-to-End Turn Pipeline:** `Browser Mic (16kHz PCM)` -> `AssemblyAI STT-3.7 Agent` -> `AssemblyAI LLM Gateway` -> `Dual AssemblyAI-TTS-1 Sockets` (+ optional `app/pronunciation.py` on repeat-back turns)

| Stage | Component | Responsibility & Wire Protocol |
| :--- | :--- | :--- |
| **1. Audio Capture** | Browser (`AudioWorklet`) -> FastAPI WebSocket | Streams 16kHz mono `pcm_s16le` frames over WebSocket with instant barge-in support |
| **2. Streaming STT** | `assemblyai-stt-3-7-realtime-agent` | Single-stream 32-language detection, code-switching, and hybrid semantic endpointing (`min/max_turn_silence`, VAD, live `UpdateConfiguration`) |
| **3. Structured Reasoning** | AssemblyAI LLM Gateway (`gemma-4-31b` / `qwen3.5-4b-32k-fast`) | Returns structured JSON with semantic intent (`is_attempt`), bilingual segments, and phrase-card metadata |
| **4. Bilingual Speech** | Dual Prewarmed `AssemblyAI-TTS-1` Sockets | Routes English coaching to `language=english` and target phrases to `language=<target>` on the same `voice_id` (`Cancel` barge-in ready) |
| **5. Attempt Grading (Optional)** | `app/pronunciation.py` (gated by `looks_like_attempt`) | Isolated repeat-back scoring via zero-dependency `lexical` match or deterministic Azure AI Speech per-word + IPA phoneme grading |

### Key Design Decisions & Trade-Offs

| Decision | Choice in This POC | Why / Production Trade-Off |
| :--- | :--- | :--- |
| **STT Model & Unbiased Decoding** | `assemblyai-stt-3-7-realtime-agent` ($0.45/hr), zero keyword injection | Built specifically for voice agents where an LLM/TTS loop triggers on `end_of_turn`: hybrid acoustic + semantic endpointing holds hesitant pauses open while firing quickly on complete turns, plus Voice Focus and single-stream 32-language detection (`assemblyai-stt-3-7-realtime` targets human-read captions/notetakers and ignores agent turn-detection parameters). Keeping STT unbiased prevents dictionary auto-correction from masking pronunciation mistakes. |
| **Dual Prewarmed TTS-1 Sockets** | Two `AssemblyAI-TTS-1` sockets (`english` + `<target>`) on one `voice_id` | Because TTS-1 fixes `language` per session and bills strictly per character ($15/1M chars, `$0` extra concurrency fees), dual sockets eliminate English-accented foreign mispronunciations (such as Spanish `baja` with a hard J) at `$0.00` extra cost. |
| **Isolated Pronunciation Grading** | Pluggable `app/pronunciation.py` (`lexical` default; auto-`azure` if keyed) | Good real-time STT recognizes what a speaker *intended* to say even with an accent, and raw STT word confidences are too noisy for pronunciation grading. Separating semantic STT from acoustic scoring keeps the conversational loop clean while letting teams plug in deterministic per-word and IPA phoneme grading (Azure AI Speech) only on short repeat-back turns. |
| **Transport (POC vs. Production)** | Direct FastAPI + raw AssemblyAI v3/v1 WebSockets | Maximizes wire-level transparency in the POC (every `UpdateConfiguration`, `Turn`, `FlushDone`, `Cancel`, and `Terminate` frame is visible live with a single API key and zero WebRTC native build friction). In production over mobile/lossy networks at scale, migrate media transport to WebRTC via **Pipecat** (`pipecat-ai[assemblyai]`) or **LiveKit** (`livekit-agents[assemblyai]`). |
| **Billing-Safe Session Lifecycle** | Explicit `Terminate` + `try/finally` + 90s idle watchdog | AssemblyAI streaming STT is billed by open WebSocket session duration. Every disconnect, error, or 90-second idle period sends `{"type": "Terminate"}`, logs server-reported `session_duration_seconds`, and closes sockets cleanly so idle tabs never silently burn margin. |

### Developer Levers Exposed in Code (`app/config.py`) & UI (`Settings` Overlay)

| Lever | Scope | What It Tunes on AssemblyAI |
| :--- | :--- | :--- |
| **`min_turn_silence` / `max_turn_silence`** | **Live mid-stream** | Controls semantic endpointing patience (`128ms` / `1920ms` defaults) via `UpdateConfiguration` with zero reconnect: fast turnaround on complete turns while holding hesitant pauses open. |
| **`vad_threshold`** | Connect-time | Audio loudness gate (`0.40` default) balancing quiet-speaker pickup against cafe noise and barge-in triggers. |
| **`agent_context`** | **Live mid-stream** | Off by default so repeat-back pronunciation stays unbiased. Toggle ON to pass Kyla's last spoken turn into STT via `UpdateConfiguration`. |
| **`llm_model`** | Per-turn | `gemma-4-31b` (stronger bilingual coaching) vs. `qwen3.5-4b-32k-fast` (lowest TTFT) on AssemblyAI LLM Gateway. |
| **`voice_id` & `region`** | Connect-time | Dual-language `AssemblyAI-TTS-1` sockets on any built-in or instant-cloned voice ID + EU (`streaming.eu` / `tts.eu`) vs. US routing. |

---

## 4. Technical Evaluation Plan & Benchmark Harness (`eval/`)

### How We Run the 2-Week Customer POV
1. **Discovery & Success Criteria Up Front (Day 1-2)**: Align with the business sponsor (learner retention/conversion KPI and target `$/learner-min` ceiling) and engineering leads (current pipeline, incumbent failure modes, audio codec specs).
2. **Dataset Audit & Apples-to-Apples Benchmark (Day 3-5)**: Collect 50-100 representative real learner recordings (code-switching, non-native accents, hesitant pauses, cafe/commute noise). Run `eval/audio_validator.py` and audit ground-truth transcripts against raw audio (so accurate models are not penalized as "insertions" for catching words human transcribers missed), then benchmark AssemblyAI head-to-head against the incumbent on the exact same 100ms audio feeder, normalizer, and `ForceEndpoint` TTFS clock.
3. **Interactive Tutor Pilot & Endpointing Tuning (Week 2)**: Tune `min_turn_silence`, `max_turn_silence`, `vad_threshold`, and pronunciation strictness in a shared customer Slack channel using real learner flows, plus blind native-speaker MOS checks on bilingual TTS output.
4. **Migration & Production Rollout**: Swap STT and TTS cleanly inside their existing Pipecat or LiveKit stack, leverage AssemblyAI's unlimited concurrency (no capacity reservations), verify EU compliance, and hand off cleanly to AssemblyAI Forward Deployed Engineers for production scaling.

### Running the Harness & Tests
```bash
# Run AssemblyAI STT-3.7 Agent + TTS-1 evaluation on committed 16kHz PCM fixtures
uv run python -m eval.run_eval

# Run unit tests & lint checks
uv run pytest -v
uv run ruff check app eval tests
```

Outputs are written to `eval/latest_report.md` and `eval/latest_report.json` (automatically surfaced in the web UI's **Pipeline Evals** panel).

### What the Evaluation Harness Validates & Baseline Snapshot
1. **Pre-Flight Audio & Truth-File Gate (`eval/audio_validator.py`)**: Verifies 16kHz mono `pcm_s16le` headers, RMS signal levels, and consistent multilingual Unicode/punctuation normalization before scoring.
2. **STT Pass 1 (Phrase Understanding & Turn-Detection Accuracy)**: Measures **Target-Phrase Recall / Missed Entity Rate (MER)** on high-stakes foreign phrases without keyword biasing, normalized **Code-Switching WER**, **Premature Cutoff Rate** (including an 850ms mid-sentence learner pause), and **Completed-Turn Finalization Rate**.
3. **STT Pass 2 (Pure Model Speed via `ForceEndpoint`)**: Trims trailing silence to simulate a client-side VAD trigger, sends `{"type": "ForceEndpoint"}` right at end of speech, and measures **TTFS (Time to Final Segment, p50 / p95)** with configurable silence wait stripped out.
4. **TTS Pass (`AssemblyAI-TTS-1` Speed & 5-Language Native Pronunciation Fidelity)**: Measures **TTFA (p50 / p95)** across 15 everyday phrases covering all 5 non-English launch languages (Spanish, French, German, Italian, Portuguese). When `AZURE_SPEECH_KEY` is configured, feeds the synthesized 16kHz PCM into Azure Speech Pronunciation Assessment as an independent acoustic judge per locale (`es-ES`, `fr-FR`, `de-DE`, `it-IT`, `pt-BR`) to flag languages that benefit from native voice cloning.
5. **Billing Teardown Audit**: Verifies server-reported `session_duration_seconds` on `Terminate`.

| Metric (Latest EU Run, `eval/latest_report.md`) | Result | Notes |
| :--- | ---: | :--- |
| **Pre-Flight Audio Gate** | **6/6 PASS** | 16kHz mono `pcm_s16le`, healthy RMS (-26.9 to -24.0 dBFS) |
| **STT Target-Phrase Recall (1 - MER)** | **100.0%** (8/8) | Unbiased decoding across EN/ES/FR/DE |
| **STT Code-Switching WER** | **0.0%** | Normalized multilingual Levenshtein WER |
| **STT Premature Cutoff Rate** | **0.0%** | Holds 850ms mid-sentence hesitant pause without splitting |
| **STT Pure Model Speed (TTFS p50 / p95)** | **133.8ms / 154.1ms** | `ForceEndpoint` at end of voiced speech |
| **TTS Speed across 5 Languages (TTFA p50 / p95)** | **152.1ms / 195.5ms** | 15 phrases across ES/FR/DE/IT/PT (`aai-kyla`) |
| **TTS Native Accuracy (Azure Acoustic Judge)** | **87.7% avg** | ES 99.3%, FR 91.7%, PT 88.3%, IT 86.0%, DE 73.3% (flags DE for native voice clone) |

> **Honest Scope Note on Fixtures**: The 6 committed WAV clips in `eval/fixtures/` were synthesized at `16000 Hz` mono `pcm_s16le` via `AssemblyAI-TTS-1` as a reproducible smoke test. In a live 2-week POV, we replace these with 50-100 audited real learner recordings (non-native accents and background noise) and run the incumbent provider through the exact same audio feeder and clock.

---

## 5. Production Unit Economics (PAYGO, Per 1,000 Learner Minutes)

All figures below use standard production Pay-As-You-Go list rates (no free-tier credits assumed):

| Segment | Component | Production PAYGO Rate | Usage Assumption | Cost / 1k Min |
| :--- | :--- | :--- | :--- | ---: |
| **Streaming STT** | `assemblyai-stt-3-7-realtime-agent` | $0.45 / session hr | 1,000 open session min (clean `Terminate` teardown) | **$7.50** |
| **Streaming TTS (Dual Sockets)** | `AssemblyAI-TTS-1` (EN + target) | $15 / 1M chars ($0 concurrency fee) | 120 tutor chars/min (120k chars / 1k min) | **$1.80** |
| **Subtotal: AssemblyAI Voice Layer** | STT + Dual-Socket TTS | -- | Core voice-provider swap comparison | **$9.30** |
| **LLM Gateway (Zero Markup)** | `gemma-4-31b` | $0.14/1M in, $0.40/1M out | 3.5 turns/min (900 in, 100 out tok/turn) | **$0.58** |
| **Subtotal: Full AssemblyAI Stack** | STT + Dual-Socket TTS + LLM Gateway | -- | End-to-end single-key stack (<$0.01/min) | **$9.88** |
| **Optional Repeat-Back Grading** | Azure AI Speech Pronunciation Assessment | $1.30 / audio hr (S0 PAYGO: $1.00 STT + $0.30 PA, billed/sec) | ~20% of call audio (gated by `looks_like_attempt`) | **$4.33** |
| **Total: All-In Cascaded Stack** | Full AssemblyAI + Azure Grading | -- | vs. $60-$300/1k min on native S2S audio tokens | **$14.21** |

---

## 6. Security, Privacy & EU GDPR Readiness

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
│   ├── config.py              # Developer levers map, US/EU endpoints, verified 2026 pricing
│   ├── stt_client.py          # Direct AssemblyAI v3 STT WS (UpdateConfiguration, Terminate)
│   ├── llm_client.py          # AssemblyAI LLM Gateway structured JSON client
│   ├── tts_client.py          # Direct AssemblyAI-TTS-1 WS (dual language, Cancel barge-in)
│   ├── pronunciation.py       # Optional modular repeat-back grading (lexical or Azure Speech)
│   ├── telemetry.py           # Per-hop p50/p95 latency & consumer unit economics
│   ├── fixtures.py            # Optional sample-clip & eval-report loaders
│   ├── session.py             # Real-time VoiceAgentSession (STT -> Grading -> LLM -> dual TTS)
│   ├── server.py              # Clean FastAPI entrypoint & /ws/session router
│   └── static/                # Split editorial UI (index.html, styles.css, app.js)
├── eval/
│   ├── audio_validator.py     # WAV header/RMS audit, trailing-silence trim, normalization, WER/recall
│   ├── generate_fixtures.py   # Reproducible 16kHz PCM fixture generator
│   ├── fixtures/              # 6 committed 16kHz mono PCM WAV test clips + manifest.json
│   └── run_eval.py            # Direct AssemblyAI eval (accuracy + turn detection + ForceEndpoint TTFS + TTS)
├── tests/
│   └── test_smoke.py          # Fast unit tests (parser, pronunciation, telemetry, FastAPI)
├── pyproject.toml             # uv / PEP 621 project & tool config
├── requirements.txt           # Standard pip fallback
└── .env.example               # Single-key environment template
```
