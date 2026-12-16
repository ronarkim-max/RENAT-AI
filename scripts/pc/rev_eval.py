"""Reverse-design OFFLINE evaluation (user approval 2026-12-17 07:16 KST; evaluation only): Demucs stem separation +
Basic Pitch note transcription of each stem. Runs only in tools/rev-venv (runner-enforced). Never downloads.
  python scripts/pc/rev_eval.py <demucs_weights_dir> <audio_list.json> <out_dir> [probe]
audio_list.json: [{"id": ..., "path": ...}, ...]. Writes per item: stems/*.wav, notes_<stem>.json, midi_<stem>.mid, report.json."""
import os

for k, v in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "DO_NOT_TRACK": "1"}.items():
    os.environ[k] = v
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(k, None)
import importlib
import inspect
import json
import sys
import time
from pathlib import Path


def probe(out):
    """record versions and the demucs loading API so the local-weights path can be checked before any real run."""
    rep = {}
    for m in ("torch", "torchaudio", "demucs", "basic_pitch", "onnxruntime", "numpy"):
        try:
            mod = importlib.import_module(m); rep[m] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            rep[m] = f"ERR {e!r}"
    try:
        import demucs.pretrained as dp
        rep["demucs_pretrained_file"] = dp.__file__; rep["get_model_sig"] = str(inspect.signature(dp.get_model))
        rep["demucs_pretrained_src"] = inspect.getsource(dp)[:6000]
        import demucs.repo as dr
        rep["demucs_repo_src"] = inspect.getsource(dr)[:8000]
    except Exception as e:  # noqa: BLE001
        rep["demucs_api_err"] = repr(e)
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        rep["basic_pitch_model_path"] = str(ICASSP_2022_MODEL_PATH)
        p = Path(ICASSP_2022_MODEL_PATH)
        rep["basic_pitch_model_files"] = [str(x) for x in (p.parent.glob("**/*") if p.parent.exists() else [])][:40]
    except Exception as e:  # noqa: BLE001
        rep["basic_pitch_err"] = repr(e)
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / "probe.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_src")}, indent=1))


def load_local(d):
    """demucs 4.1 HF layout: <sig>.safetensors with class/init args in its metadata and the <sig>.json sidecar.
    The installed demucs LocalRepo only scans .th files, so the model is built here from the sidecar, locally."""
    import fractions
    import inspect as _i
    import importlib as _im
    from safetensors.torch import load_file
    sig = (d / "htdemucs.yaml").read_text().split("[")[1].split("]")[0].strip().strip("'\"")
    meta = json.loads((d / f"{sig}.json").read_text())

    def fx(o):
        if isinstance(o, dict):
            return fractions.Fraction(o["numerator"], o["denominator"]) if o.get("_type") == "fraction" else {k: fx(v) for k, v in o.items()}
        if isinstance(o, list):
            return [fx(v) for v in o]
        return o
    mod, cls = meta["klass"].rsplit(".", 1); klass = getattr(_im.import_module(mod), cls)
    kw0 = fx(json.loads(meta["kwargs"])); ps = _i.signature(klass).parameters; kw = {k: v for k, v in kw0.items() if k in ps}
    load_local.dropped = sorted(set(kw0) - set(kw)); load_local.meta = meta
    model = klass(*json.loads(meta["args"]), **kw); missing = model.load_state_dict(load_file(str(d / f"{sig}.safetensors")), strict=True)
    return model


def _pkg_resources_shim():
    """resampy 0.4.2 (pulled in by basic-pitch) still does `import pkg_resources`, which the setuptools in rev-venv no
    longer ships. Provide only resource_filename, resolved inside the already-installed package; nothing is installed."""
    if "pkg_resources" in sys.modules:
        return
    try:
        import pkg_resources  # noqa: F401
        return
    except ImportError:
        pass
    import types
    m = types.ModuleType("pkg_resources")
    m.resource_filename = lambda pkg, rel: os.path.join(os.path.dirname(importlib.import_module(pkg).__file__), rel)
    sys.modules["pkg_resources"] = m


def run(weights, items, out):
    _pkg_resources_shim()
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    t0 = time.time(); model = load_local(Path(weights)); model.eval(); dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
    rep = {"load_s": round(time.time() - t0, 1), "device": dev, "sources": list(model.sources), "items": []}
    for it in json.loads(Path(items).read_text(encoding="utf-8")):
        o = Path(out) / it["id"]; (o / "stems").mkdir(parents=True, exist_ok=True); r = {"id": it["id"]}
        a, sr = sf.read(it["path"], always_2d=True); x = torch.tensor(a.T, dtype=torch.float32)
        if sr != model.samplerate:
            import torchaudio
            x = torchaudio.functional.resample(x, sr, model.samplerate)
        t1 = time.time()
        with torch.no_grad():
            ref = x.mean(0); y = apply_model(model, ((x - ref.mean()) / (ref.std() + 1e-8))[None].to(dev), device=dev, split=True, overlap=0.25)[0] * (ref.std() + 1e-8) + ref.mean()
        r["sep_s"] = round(time.time() - t1, 1); energies = {}
        for name, stem in zip(model.sources, y.cpu().numpy()):
            p = o / "stems" / f"{name}.wav"; sf.write(p, stem.T, model.samplerate); energies[name] = round(float(10 * np.log10(np.mean(stem ** 2) + 1e-12)), 1)
            t2 = time.time(); _, midi, notes = predict(str(p), ICASSP_2022_MODEL_PATH)
            midi.write(str(o / f"midi_{name}.mid"))
            (o / f"notes_{name}.json").write_text(json.dumps([[float(n[0]), float(n[1]), int(n[2]), float(n[3])] for n in notes]))
            r[f"notes_{name}"] = len(notes); r[f"bp_s_{name}"] = round(time.time() - t2, 1)
        r["stem_db"] = energies; rep["items"].append(r); print(json.dumps(r), flush=True)
    (Path(out) / "report.json").write_text(json.dumps(rep, indent=1))


def _sisdr(ref, est):
    import numpy as np
    ref = ref - ref.mean(); est = est - est.mean(); a = (est @ ref) / (ref @ ref + 1e-12); t = a * ref
    return float(10 * np.log10((t @ t) / (((est - t) @ (est - t)) + 1e-12) + 1e-12))


def verify(weights, items, out):
    """REV-3 tool checks. (1) loader: dropped kwargs, safetensors header metadata vs sidecar, parameter count, strict load;
    (2) remix test: re-separating the sum of Demucs' own stems must give them back (a mis-loaded model cannot);
    (3) resampy: does Basic Pitch call resampy at all, on a 44.1 kHz and a 22.05 kHz input, and do notes change if the
    audio is pre-resampled by an independent resampler (scipy polyphase) instead."""
    _pkg_resources_shim()
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    rep = {}; d = Path(weights); model = load_local(d); model.eval()
    rep["dropped_kwargs"] = load_local.dropped; rep["n_params"] = int(sum(p.numel() for p in model.parameters()))
    try:
        from safetensors import safe_open
        with safe_open(str(next(d.glob("*.safetensors"))), "pt") as f:
            md = f.metadata() or {}
        rep["st_metadata_keys"] = sorted(md); rep["st_meta_matches_sidecar"] = {k: (md.get(k) == load_local.meta.get(k)) for k in ("klass", "args", "kwargs") if k in md}
    except Exception as e:  # noqa: BLE001
        rep["st_meta_err"] = repr(e)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev); rep["remix"] = []
    for it in json.loads(Path(items).read_text(encoding="utf-8"))[:3]:
        sd = Path(it["stems_dir"]); stems = {n: sf.read(sd / f"{n}.wav", always_2d=True)[0].T for n in model.sources}
        mix = sum(stems.values()); x = torch.tensor(mix, dtype=torch.float32); ref = x.mean(0)
        with torch.no_grad():
            y = apply_model(model, ((x - ref.mean()) / (ref.std() + 1e-8))[None].to(dev), device=dev, split=True, overlap=0.25)[0].cpu().numpy() * float(ref.std() + 1e-8) + float(ref.mean())
        rep["remix"].append({"id": it["id"], **{n: round(_sisdr(stems[n].mean(0), y[i].mean(0)), 2) for i, n in enumerate(model.sources)}})
    import resampy
    import resampy.core
    import librosa
    calls = {"n": 0}; orig = resampy.resample

    def counted(*a, **k):
        calls["n"] += 1; return orig(*a, **k)
    resampy.resample = counted; resampy.core.resample = counted  # patched before basic_pitch binds any name
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    rep["resampy_filter_file"] = str(Path(resampy.__file__).parent / "data"); rep["resampy_filter_files"] = sorted(p.name for p in (Path(resampy.__file__).parent / "data").glob("*"))
    src = json.loads(Path(items).read_text(encoding="utf-8"))[0]["stems_dir"] + "/other.wav"; a, sr = sf.read(src, always_2d=True); m = a.mean(1)
    tmp = Path(out); tmp.mkdir(parents=True, exist_ok=True); sf.write(tmp / "t44.wav", m, sr)
    from scipy.signal import resample_poly
    sf.write(tmp / "t22.wav", resample_poly(m, 22050, sr), 22050)
    res = {}
    for name in ("t44", "t22"):
        calls["n"] = 0; _, _, notes = predict(str(tmp / f"{name}.wav"), ICASSP_2022_MODEL_PATH); res[name] = {"resampy_calls": calls["n"], "notes": [(round(float(n[0]), 3), int(n[2])) for n in notes]}
    A, B = set(res["t44"]["notes"]), set(res["t22"]["notes"])
    rep["resampy"] = {"calls_44k": res["t44"]["resampy_calls"], "calls_22k": res["t22"]["resampy_calls"], "n44": len(A), "n22": len(B), "jaccard_exact": round(len(A & B) / max(1, len(A | B)), 3),
                      "librosa": librosa.__version__, "resampy": getattr(resampy, "__version__", "?")}
    (tmp / "verify.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def bp_only(_w, items, out):
    """Basic Pitch on given files (oracle-separation condition)."""
    _pkg_resources_shim()
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    for it in json.loads(Path(items).read_text(encoding="utf-8")):
        o = Path(out) / it["id"]; o.mkdir(parents=True, exist_ok=True); _, _, notes = predict(it["path"], ICASSP_2022_MODEL_PATH)
        (o / "notes.json").write_text(json.dumps([[float(n[0]), float(n[1]), int(n[2]), float(n[3])] for n in notes])); print(it["id"], len(notes), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[4] in ("verify", "bp"):
        (verify if sys.argv[4] == "verify" else bp_only)(sys.argv[1], sys.argv[2], sys.argv[3])
        sys.exit(0)
    if len(sys.argv) > 4 and sys.argv[4] == "probe":
        probe(sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3])
