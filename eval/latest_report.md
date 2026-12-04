# AssemblyAI Technical Evaluation Report

- Generated: `2026-12-04T01:50:10+00:00`
- Region: `EU` | Audio Format: `16kHz mono pcm_s16le`
- Fixtures Validated: `6/6` passed header & signal checks

## 1. Run Comparison Summary

| Run | Model | Keyterms | Avg WER | Target-Phrase Recall | Premature Cutoff Rate | EoT p50 | EoT p95 | Est. $/1k Learner Min |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| STT-3.7 Agent (Keyterms OFF) | `assemblyai-stt-3-7-realtime-agent` | OFF | 0.0% | 100.0% (8/8) | 0.0% | 1531.0ms | 1687.0ms | $9.30 |
| STT-3.7 Agent (Keyterms ON) | `assemblyai-stt-3-7-realtime-agent` | ON + Context | 0.0% | 100.0% (8/8) | 0.0% | 1520.3ms | 1709.0ms | $9.30 |
| STT-3.7 Realtime ($0.30/hr tier) | `assemblyai-stt-3-7-realtime` | ON + Context | 0.0% | 100.0% (8/8) | 0.0% | 1109.7ms | 1258.2ms | $6.80 |

## 2. Per-Case Transcripts (Keyterms ON Run)

| Case | Category | Turns | WER | Reference | Transcript |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `cs_spanish_check` | code_switching | 1 | 0.0% | How do you say la cuenta por favor when asking for the bill in Spanish? | How do you say la cuenta, por favor when asking for the bill in Spanish? |
| `cs_french_station` | code_switching | 1 | 0.0% | Wait how do I ask où est la gare in French? | Wait, how do I ask où est la gare in French? |
| `repeat_spanish_table` | target_phrase_repeat | 1 | 0.0% | Quisiera una mesa para dos por favor. | Quisiera una mesa para dos, por favor. |
| `repeat_german_excuse` | target_phrase_repeat | 1 | 0.0% | Entschuldigung sprechen Sie Englisch? | Entschuldigung, sprechen Sie Englisch? |
| `hesitant_pause_es` | hesitation_endpointing | 1 | 0.0% | Um how do you say I would like a coffee with oat milk in Spanish? | Um, how do you say, I would like a coffee with oat milk in Spanish? |
| `short_utterance_slower` | short_utterance | 1 | 0.0% | Again slower please. | Again, slower, please. |

## 3. Audio & Truth-File Validation Gate

| File | Sample Rate | Channels | Duration | RMS (dBFS) | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `cs_spanish_check.wav` | 16000Hz | 1 | 4.96s | -25.1 | PASS |
| `cs_french_station.wav` | 16000Hz | 1 | 3.92s | -26.9 | PASS |
| `repeat_spanish_table.wav` | 16000Hz | 1 | 3.6s | -24.0 | PASS |
| `repeat_german_excuse.wav` | 16000Hz | 1 | 2.64s | -26.0 | PASS |
| `hesitant_pause_es.wav` | 16000Hz | 1 | 5.57s | -25.8 | PASS |
| `short_utterance_slower.wav` | 16000Hz | 1 | 1.6s | -26.5 | PASS |
