# ASR-1 (12-16 19:18 KST): Table's SenseVoice vs Korean streaming Zipformer 174M, same runtime and conditions

- **Data:** Zeroth-Korean test (457 utterances, 4,287 s, 10 speakers; the mirror matches OpenSLR's counts).
- **Runtime:** sherpa-onnx 2.0.4 (= Table's), 1 thread, PC CPU, audio fed in 0.1 s chunks with 1 s of trailing silence.
- **Model:** SenseVoice is the identical model Table runs (recovered from its pinned archive), with Table's VAD settings
  and its 0.6 s partial re-decoding.

| | SenseVoice (Table) | Zipformer 174M (chunk-32 int8) |
|---|---|---|
| CER, all 457 | 5.42% | 5.53% |
| CER, 433 utterances without digits or Latin letters in either output (removes the ITN number-format mismatch with spelled-out references) | 4.96% | 5.51% |
| Per-utterance difference | SenseVoice worse in 192, Zipformer worse in 161; Wilcoxon p = 0.76 | |
| Compute per audio second | **398.6 ms** | **57.5 ms** (6.9× less) |
| Compute after the end of speech until the final text (on top of the same 0.35 s silence rule), p50 / p95 | 54 / 143 ms | 63 / 75 ms |
| First partial text (0.1 s resolution) | 1.5 s median | 1.5 s median |

- **Reading:**
  - **Accuracy:** no detectable difference on read Korean speech.
  - **Cost:** the streaming transducer needs about 1/7 of the CPU and has a tighter p95 tail at the end of speech.
  - Most of SenseVoice's cost is Table's partial-text design: the whole utterance is decoded again every 0.6 s, so the
    cost grows with utterance length. It is not the model itself.
- **Decision under the user's rules:**
  - Zipformer 174M stays comparison-only. Its AI-Hub training-data terms (nationals-only access on dataset 123;
    overseas use of derivatives unstated) are unresolved, so it is neither integrated nor transferred.
  - The integrable gain that needs no new model is in Table's partial scheme: decode partials on a sliding window, or
    less often, or use the final decode only. This goes to the Table team as a measured finding.
  - If the rights are cleared later, Zipformer would replace only the `listen` role of the existing voice-worker. It
    would not become a second ASR.
- **Limits:** read speech only, so conversational speech and noise are not tested. Not measured: Table's WASM build in
  a browser (native Python here, same runtime version), and process memory (the RSS read failed on Windows; reported
  as 0, not used).
