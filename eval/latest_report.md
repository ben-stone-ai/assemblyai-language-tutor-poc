# AssemblyAI Technical Evaluation Report

- Generated: `2026-12-05T01:51:07+00:00`
- STT Model: `assemblyai-stt-3-7-realtime-agent` | TTS Voice: `aai-kyla` | Region: `EU`
- Pre-Flight Audio Gate: `6/6` STT clips passed 16kHz mono PCM & RMS checks
- Billing Teardown Audit: `Terminate` confirmed (`34.0s` natural pass, `26.0s` TTFS pass)

## 1. Executive Summary (STT + TTS + Unit Economics)

| Dimension | Metric | Result | Notes |
| :--- | :--- | ---: | :--- |
| **STT Phrase Understanding** | Target-Phrase Recall (1 - MER) | **100.0%** (8/8) | High-stakes foreign phrases captured intact (unbiased, no keyterms) |
| **STT Phrase Understanding** | Code-Switching WER (Normalized) | **0.0%** | Multilingual Levenshtein WER across EN/ES/FR/DE |
| **STT Turn Detection (Accuracy)** | Premature Cutoff Rate | **0.0%** | Including 850ms mid-sentence hesitant pause |
| **STT Turn Detection (Accuracy)** | Completed-Turn Finalization | **100.0%** | Completed turns cleanly emitted `end_of_turn: True` |
| **STT Model Speed (ForceEndpoint)** | TTFS p50 / p95 | **133.8ms / 154.1ms** | Time to Final Segment with silence wait stripped out |
| **TTS Streaming Speed** | TTFA p50 / p95 (5 languages) | **152.1ms / 195.5ms** | Time to First Audio across 15 phrases (ES/FR/DE/IT/PT) |
| **TTS Native Accuracy (Azure Judge)** | Native Pronunciation Fidelity | **87.7% accuracy (80.6% pron)** | Independent acoustic pronunciation check on `AssemblyAI-TTS-1` |
| **Unit Economics** | Full AssemblyAI Stack / 1k Min | **$9.88** | Voice layer $9.30 + Gemma Gateway $0.58 (<$0.01/min) |

## 2. Unit Economics Breakdown by Stack Segment (Per 1,000 Learner Minutes)

| Segment | Component | Unit Rate | Usage Assumption | Cost / 1k Min |
| :--- | :--- | :--- | :--- | ---: |
| **Streaming STT** | `assemblyai-stt-3-7-realtime-agent` | $0.45 / session hr | 1,000 open session min (clean Terminate teardown) | **$7.50** |
| **Streaming TTS (Dual Sockets)** | `AssemblyAI-TTS-1` (EN + target) | $15 / 1M chars ($0 concurrency fee) | 120 tutor chars/min (120k chars / 1k min) | **$1.80** |
| **LLM Gateway (Zero Markup)** | `gemma-4-31b` | $0.14/1M in, $0.40/1M out | 3.5 turns/min (900 in, 100 out tok/turn) | **$0.58** |
| **Optional Repeat-Back Grading** | Azure AI Speech Pronunciation Assessment | $1.30 / audio hr (S0 PAYGO: $1.00 STT + $0.30 PA) | ~20% of call audio (gated by looks_like_attempt) | **$4.33** |
| **Subtotal: AssemblyAI Voice Layer** | STT + Dual-Socket TTS | -- | Core voice-provider swap comparison | **$9.30** |
| **Subtotal: Full AssemblyAI Stack** | STT + Dual-Socket TTS + LLM Gateway | -- | End-to-end single-key stack (<$0.01/min) | **$9.88** |
| **Total: All-In Cascaded Stack** | Full AssemblyAI + Azure Grading | -- | vs. $60-$300/1k min on native S2S audio tokens | **$14.21** |

## 3. Streaming TTS Evaluation Across All 5 Launch Languages (`AssemblyAI-TTS-1`)

| Language | Phrases | TTFA p50 | Azure Accuracy (Avg) | Azure PronScore (Avg) |
| :--- | ---: | ---: | ---: | ---: |
| **Spanish** | 3 | 193.7ms | 99.3% | 99.3% |
| **French** | 3 | 152.1ms | 91.7% | 85.7% |
| **German** | 3 | 148.8ms | 73.3% | 42.3% |
| **Italian** | 3 | 146.4ms | 86.0% | 82.7% |
| **Portuguese** | 3 | 157.2ms | 88.3% | 93.0% |

### Per-Phrase TTS Breakdown (`AssemblyAI-TTS-1` -> Azure Independent Acoustic Judge)

| Language | Phrase | TTFA | Azure Accuracy | Azure PronScore |
| :--- | :--- | ---: | ---: | ---: |
| Spanish | Baja el volumen, por favor. | 193.7ms | 100% | 99% |
| Spanish | La cuenta, por favor. | 139.6ms | 100% | 100% |
| Spanish | ¿Dónde está el baño? | 199.6ms | 98% | 99% |
| French | Où est la gare, s'il vous plaît? | 192.0ms | 86% | 69% |
| French | Dépêche-toi, on est en retard. | 152.1ms | 95% | 92% |
| French | Je voudrais un café au lait. | 147.8ms | 94% | 96% |
| German | Entschuldigung, sprechen Sie Englisch? | 192.3ms | 69% | 49% |
| German | Ich hätte gern die Rechnung. | 146.3ms | 80% | 38% |
| German | Wie komme ich zum Bahnhof? | 148.8ms | 71% | 40% |
| Italian | Vorrei un caffè, per favore. | 190.0ms | 93% | 94% |
| Italian | Quanto costa questo? | 146.4ms | 78% | 87% |
| Italian | Dov'è la stazione dei treni? | 144.9ms | 87% | 67% |
| Portuguese | Onde fica o banheiro? | 193.4ms | 87% | 92% |
| Portuguese | A conta, por favor. | 157.2ms | 87% | 92% |
| Portuguese | Muito obrigado pela ajuda. | 147.1ms | 91% | 95% |

## 4. Per-Case STT Results

| Case | Category | Turns | TTFS | WER | Reference | Transcript |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `cs_spanish_check` | code_switching | 1 | 155.1ms | 0.0% | How do you say la cuenta por favor when asking for the bill in Spanish? | How do you say la cuenta, por favor when asking for the bill in Spanish? |
| `cs_french_station` | code_switching | 1 | 121.8ms | 0.0% | Wait how do I ask où est la gare in French? | Wait, how do I ask où est la gare in French? |
| `repeat_spanish_table` | target_phrase_repeat | 1 | 110.4ms | 0.0% | Quisiera una mesa para dos por favor. | Quisiera una mesa para dos, por favor. |
| `repeat_german_excuse` | target_phrase_repeat | 1 | 151.0ms | 0.0% | Entschuldigung sprechen Sie Englisch? | Entschuldigung, sprechen Sie Englisch? |
| `hesitant_pause_es` | hesitation_endpointing | 1 | 145.9ms | 0.0% | Um how do you say I would like a coffee with oat milk in Spanish? | Um, how do you say I would like a coffee with oat milk in Spanish? |
| `short_utterance_slower` | short_utterance | 1 | 107.9ms | 0.0% | Again slower please. | Again, slower, please. |

## 5. Pre-Flight Audio & Signal Validation Gate

| File | Sample Rate | Channels | Duration | RMS (dBFS) | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `cs_spanish_check.wav` | 16000Hz | 1 | 4.96s | -25.1 | PASS |
| `cs_french_station.wav` | 16000Hz | 1 | 3.92s | -26.9 | PASS |
| `repeat_spanish_table.wav` | 16000Hz | 1 | 3.6s | -24.0 | PASS |
| `repeat_german_excuse.wav` | 16000Hz | 1 | 2.64s | -26.0 | PASS |
| `hesitant_pause_es.wav` | 16000Hz | 1 | 5.57s | -25.8 | PASS |
| `short_utterance_slower.wav` | 16000Hz | 1 | 1.6s | -26.5 | PASS |
