# AI ↔ Table coordination (12-16 14:40 KST): voice, co-creation latency, GPU

1. **Voice: one stack, Table's.** The AI side builds no ASR. Table's sherpa-onnx + Silero VAD + SenseVoice Small +
   Supertonic 3 (V2-IMPL-80) is the shared base.
   - A Korean streaming Zipformer would only ever replace SenseVoice in the `listen` role, and only if it wins on CER,
     end-of-speech latency and CPU cost on the same runtime (`ASR-ZIPFORMER-DECISION.md`).
   - It is on hold because the licence of the KsponSpeech/AIHub-trained weights is unclear.
2. **Co-creation turn of 148 s (V2-IMPL-85).** To attack this in the inference structure rather than with a GPU, the AI
   side needs the AI-side trace of that turn:
   - time per stage (prompt build, prefill, decode tokens, law parse, oracle checks, numeric search);
   - the 6 law candidates and why each failed the oracle;
   - the final law found by numeric search.
   - Request to Table: write it next to `evidence/cocreation-2026-12-16/verify-cocreation-pc.json`, or say where it is
     on the PC. The PC `renat-ai` copy has no file changed today.
3. **GPU.** The runner fixed today keeps running under GPU-HOLD and holds only GPU jobs.
   - It no longer stops any process it did not start. The llama-servers Table started at 13:09, 13:15 and 14:06 were
     left running.
   - A Table hold from 14:19 to 14:23 was honoured, and the queue resumed after it.
