"""Korean ASR comparison for Table's voice input, same runtime and conditions (user approvals 12-16 15:41 and 18:25).
Runs in the isolated eval venv (tools/eval-venv: sherpa-onnx, pyarrow, soundfile, numpy), never in train-venv.
Zipformer 174M is used for comparison only (rights of its AI-Hub training data unresolved; no integration, no transfer).

  python scripts/pc/asr_eval.py extract <wasm-archive-dir> <out-dir>
      Table's pinned sherpa-onnx v2.0.4 vad-asr build packs SenseVoice int8 + Silero VAD into an Emscripten .data file;
      the file table in the loader .js gives each file's byte range, so the exact model Table runs is recovered.
  python scripts/pc/asr_eval.py eval <sensevoice-dir> <zipformer-dir> <zeroth-test.parquet> <out.json> [--n N]

Both systems see the same audio, fed in 0.1 s chunks as a microphone would deliver it, with 1.0 s of trailing silence:
- SenseVoice path = Table's voice-worker: Silero VAD (threshold 0.5, min silence 0.35 s, min speech 0.12 s, window 512)
  -> each finished segment decoded offline; while speaking, the buffer so far is decoded again every 0.6 s (partials).
- Zipformer path: streaming transducer (chunk-32 int8), endpoint after 0.35 s trailing silence (same as the VAD).
Measured per utterance: final text (CER vs the reference, spaces and punctuation removed), compute ms per audio second,
compute after the end of speech until the final text, time to first partial text, and process RSS after loading.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000


def extract(archive, out_dir):
    """read the loader .js and the .data straight from the pinned tar.bz2 (no shell tools), write each packed file."""
    import hashlib
    import tarfile
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tf:
        names = tf.getnames()
        js = tf.extractfile(next(n for n in names if n.endswith("sherpa-onnx-wasm-main-vad-asr.js"))).read().decode("utf-8", "ignore")
        data = tf.extractfile(next(n for n in names if n.endswith("sherpa-onnx-wasm-main-vad-asr.data"))).read()
    files = re.findall(r'"?filename"?\s*:\s*"([^"]+)"\s*,\s*"?start"?\s*:\s*(\d+)\s*,\s*"?end"?\s*:\s*(\d+)', js)
    rec = []
    for name, s0, e in files:
        b = data[int(s0):int(e)]; p = out_dir / Path(name).name; p.write_bytes(b)
        rec.append({"file": name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
    if not rec:
        raise SystemExit("no file table found in the loader .js")
    (out_dir / "EXTRACTED.json").write_text(json.dumps({"from": str(archive), "files": rec}, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


def norm(t):
    return re.sub(r"[\s\.,!?\"'·…~\-]", "", t)


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev = cur
    return d[len(h)], max(1, len(r))


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:  # noqa: BLE001
        import ctypes
        import ctypes.wintypes as w

        class PMC(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2 ** 20


def load_zeroth(path, n):
    import io

    import pyarrow.parquet as pq
    import soundfile as sf
    t = pq.read_table(path); cols = t.column_names; rows = t.slice(0, n).to_pylist() if n else t.to_pylist()
    tcol = "text" if "text" in cols else next(c for c in cols if "text" in c or "sentence" in c)
    out = []
    for r in rows:
        a = r["audio"]; x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            raise SystemExit(f"unexpected sample rate {sr}")
        out.append({"id": r.get("id") or a.get("path"), "speaker": r.get("speaker_id"), "text": r[tcol], "x": x})
    return out, {"rows_total": t.num_rows, "columns": cols, "speakers": len({r.get("speaker_id") for r in t.select(["speaker_id"]).to_pylist()}) if "speaker_id" in cols else None}


def sense_voice_run(sherpa, root, x):
    vcfg = sherpa.VadModelConfig(); vcfg.silero_vad.model = str(root / "silero_vad.onnx"); vcfg.silero_vad.threshold = 0.5
    vcfg.silero_vad.min_silence_duration = 0.35; vcfg.silero_vad.min_speech_duration = 0.12; vcfg.silero_vad.window_size = 512
    vcfg.sample_rate = SR; vcfg.num_threads = 1
    vad = sherpa.VoiceActivityDetector(vcfg, buffer_size_in_seconds=30)
    rec = sense_voice_run.rec
    buf = np.concatenate([x, np.zeros(SR, np.float32)]); speech_end = len(x) / SR
    comp = 0.0; comp_after_end = 0.0; first_partial = None; texts = []; speaking = False; heard = []; last_partial = 0.0; t_audio = 0.0
    for k in range(0, len(buf), SR // 10):
        ch = buf[k:k + SR // 10]; t_audio = (k + len(ch)) / SR; t0 = time.perf_counter()
        vad.accept_waveform(ch)
        if vad.is_speech_detected() and not speaking:
            speaking = True; heard = []; last_partial = t_audio
        if speaking:
            heard.append(ch)
        while not vad.empty():
            samples = np.array(vad.front.samples, dtype=np.float32); vad.pop()  # copy before pop: front is freed by pop
            s = rec.create_stream(); s.accept_waveform(SR, samples); rec.decode_stream(s); texts.append(s.result.text)
            speaking = False
        if speaking and t_audio - last_partial >= 0.6:
            last_partial = t_audio; s = rec.create_stream(); s.accept_waveform(SR, np.concatenate(heard)); rec.decode_stream(s)
            if first_partial is None and s.result.text.strip():
                first_partial = t_audio
        dt = time.perf_counter() - t0; comp += dt
        if t_audio > speech_end:
            comp_after_end += dt
    return " ".join(texts), comp, comp_after_end, first_partial


def zipformer_run(sherpa, x):
    """streaming: segments end at endpoints (0.35 s trailing silence); after each, the stream is reset and decoding goes on."""
    rec = zipformer_run.rec; s = rec.create_stream(); buf = np.concatenate([x, np.zeros(SR, np.float32)]); speech_end = len(x) / SR
    comp = 0.0; comp_after_end = 0.0; first_partial = None; segs = []; final_at = None
    for k in range(0, len(buf), SR // 10):
        ch = buf[k:k + SR // 10]; t_audio = (k + len(ch)) / SR; t0 = time.perf_counter()
        s.accept_waveform(SR, ch)
        while rec.is_ready(s):
            rec.decode_stream(s)
        txt = rec.get_result(s)
        if first_partial is None and txt.strip():
            first_partial = t_audio
        if rec.is_endpoint(s):
            if txt.strip():
                segs.append(txt)
                if t_audio > speech_end and final_at is None:
                    final_at = t_audio
            rec.reset(s)
        dt = time.perf_counter() - t0; comp += dt
        if t_audio > speech_end and final_at is None:
            comp_after_end += dt
    tail = rec.get_result(s)
    if tail.strip():
        segs.append(tail)
    return " ".join(segs), comp, comp_after_end, first_partial


def evaluate(sv_dir, zf_dir, parquet, out, n=0):
    import sherpa_onnx as sherpa
    svd = Path(sv_dir); zfd = Path(zf_dir)
    data, info = load_zeroth(parquet, n); res = {"info": info, "sherpa_onnx": sherpa.__version__ if hasattr(sherpa, "__version__") else None, "systems": {}}
    r0 = rss_mb()
    sense_voice_run.rec = sherpa.OfflineRecognizer.from_sense_voice(model=str(svd / "sense-voice.onnx"),
                                                                    tokens=str(svd / "tokens.txt"), num_threads=1, language="ko", use_itn=True)
    r1 = rss_mb()
    zipformer_run.rec = sherpa.OnlineRecognizer.from_transducer(
        tokens=str(zfd / "tokens.txt"), encoder=str(zfd / "encoder-epoch-99-avg-1-chunk-32-left-128.int8.onnx"),
        decoder=str(zfd / "decoder-epoch-99-avg-1-chunk-32-left-128.int8.onnx"), joiner=str(zfd / "joiner-epoch-99-avg-1-chunk-32-left-128.int8.onnx"),
        num_threads=1, sample_rate=SR, feature_dim=80, enable_endpoint_detection=True, rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=0.35, rule3_min_utterance_length=30, decoding_method="greedy_search")
    r2 = rss_mb()
    res["rss_mb"] = {"before": round(r0), "sensevoice_load": round(r1 - r0), "zipformer_load": round(r2 - r1)}
    for name, fn in (("sensevoice_table", lambda x: sense_voice_run(sherpa, svd, x)), ("zipformer_174m", lambda x: zipformer_run(sherpa, x))):
        errs = chars = 0; comp = aud = 0.0; after = []; firsts = []; items = []
        for u in data:
            hyp, c, ca, fp = fn(u["x"])
            if name == "sensevoice_table" and len(items) < 5:  # sanity: the same model on the whole utterance, no VAD
                s_ = sense_voice_run.rec.create_stream(); s_.accept_waveform(SR, u["x"]); sense_voice_run.rec.decode_stream(s_); u["sv_whole"] = s_.result.text
            e, nref = cer(u["text"], hyp); errs += e; chars += nref; comp += c; aud += len(u["x"]) / SR
            after.append(ca * 1000); firsts.append(fp)
            items.append({"id": u["id"], "ref": u["text"], "hyp": hyp, "cer": e / nref, **({"sv_whole": u["sv_whole"]} if "sv_whole" in u else {})})
        res["systems"][name] = {"utterances": len(data), "audio_s": round(aud, 1), "CER": errs / chars, "compute_ms_per_audio_s": 1000 * comp / aud,
                                "after_end_ms_p50": float(np.percentile(after, 50)), "after_end_ms_p95": float(np.percentile(after, 95)),
                                "first_partial_s_median": float(np.median([f for f in firsts if f is not None])) if any(f is not None for f in firsts) else None,
                                "items": items}
        print(json.dumps({k: v for k, v in res["systems"][name].items() if k != "items"}), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "extract":
        extract(a[2], a[3])
    elif a[1] == "eval":
        evaluate(a[2], a[3], a[4], a[5], int(a[a.index("--n") + 1]) if "--n" in a else 0)
