# Korean streaming Zipformer vs Table's existing voice stack (12-16 ~14:25 KST): not downloaded yet; licence first

## What Table already runs (Renat-table-v2 `claude/v2-p0-03` 4cd6f66, docs/VOICE.md, src/ui/voice-worker.ts)
- sherpa-onnx WASM 2.0.4 → Silero VAD (threshold 0.5, min silence 0.35 s, min speech 0.12 s) → **SenseVoice Small
  int8**, which is offline (non-streaming) and decodes each finished utterance.
- Partial text while the user is speaking: every ~0.6 s the **whole buffer so far is decoded again**.
- TTS: Supertonic 3 int8, cancellable mid-sentence (barge-in).
- Everything is local; the files are fetched once by `scripts/fetch-voice.ts` with sha256 pins.

## Where a streaming transducer could really help (analysis, not yet measured)
1. **Partial-text cost.** Re-decoding the whole buffer every 0.6 s costs O(length²) per utterance. A streaming
   transducer decodes each chunk once, O(length).
2. **End-of-speech latency.** Now it is 0.35 s of silence plus a full decode of the utterance. A streaming model
   already has the text when the silence starts, so only the endpoint rule remains.
3. **Korean accuracy.** Unknown for SenseVoice Small on Korean conversational speech in our setting. This has to be
   measured, not assumed.

## Licence: why nothing was downloaded
- `k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16` is converted from johnBamma's icefall KsponSpeech recipe
  (zipformer v1). Its card states no licence.
- `kangkyu/icefall-asr-ko-streaming-zipformer-174m` (155.7 M parameters) is trained on KsponSpeech plus an AIHub mix,
  ~6,500 h. It reports 7.53% CER streaming on the KsponSpeech eval (int8, chunk 64).
- KsponSpeech and the other AIHub corpora are distributed by AIHub under its own terms. Whether weights trained on them
  may be used in a commercialisable product is **not clear** from either model card. The 12-16 rules allow only rights
  that are clearly confirmed.
- So the approved download stays unused until the user decides on this point. Evaluation-only use would be
  independent research use, but even that needs the user's call, given the AIHub terms.

## Measurement plan (once the licence question is settled)
- **Test audio:**
  - Zeroth-Korean (OpenSLR SLR40, CC BY 4.0) test split. Its download needs approval.
  - Plus real Korean utterances from Table's own recorded takes, if the user agrees.
- **Both stacks under the same sherpa-onnx runtime** (Table's pinned build plus the online-recognizer build), measured
  on the same PC CPU, 1 thread:
  - CER;
  - time from end of speech to final text (p50/p95);
  - time to first partial;
  - CPU ms per audio second;
  - peak memory.
- **Integration rule:** if Zipformer wins, it replaces SenseVoice only in the `listen` role of Table's existing
  voice-worker. It does not become a second ASR. The change goes to the Table team as a proposal, not into a parallel
  pipeline.
