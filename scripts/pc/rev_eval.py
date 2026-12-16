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
    kw = fx(json.loads(meta["kwargs"])); ps = _i.signature(klass).parameters; kw = {k: v for k, v in kw.items() if k in ps}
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


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[4] == "probe":
        probe(sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3])
