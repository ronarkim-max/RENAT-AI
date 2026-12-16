"""ACE-Step 1.5 2B turbo: isolated, OFFLINE local evaluation (user approval 2026-12-16 22:02 KST; evaluation only).
Runs only in tools/ace-venv (runner-enforced). Never downloads: every downloader entry point is replaced by a function
that raises. Records timing, VRAM, dtype and the files it read.
  python scripts/pc/ace_eval.py <code.zip> <ckpt_dir> <work_dir> <prompts.json> <out_dir>
prompts.json: [{"id": ..., "caption": ..., "bpm": ..., "keyscale": ..., "duration": ..., "seed": ...}, ...]"""
import os

for k, v in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "USE_HUB_KERNELS": "NO",
             "MODELSCOPE_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "GRADIO_ANALYTICS_ENABLED": "False"}.items():
    os.environ[k] = v
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(k, None)
import json
import sys
import time
import zipfile
from pathlib import Path


def main(zp, ckpt, work, prompts, out, device="cuda"):
    work = Path(work); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    root = work / "ACE-Step-1.5-ca1e85fe9430179831e6bc6be790c332190a3866"
    if not root.exists():
        with zipfile.ZipFile(zp) as z:
            z.extractall(work)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(Path(ckpt).resolve())
    sys.path.insert(0, str(root))
    import torch
    import acestep.model_downloader as MD
    import acestep.core.generation.handler.init_service_downloads as ISD

    def _no_download(*a, **k):
        raise RuntimeError("offline evaluation: downloading is disabled")

    def _main_exists(d=None):  # the LM is not part of this evaluation (DiT-only, as recommended for <= 6 GB)
        d = Path(d) if d else Path(os.environ["ACESTEP_CHECKPOINTS_DIR"])
        return all(MD._contains_model_weights(d / c) for c in ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B"))
    for mod in (MD, ISD):
        for n in ("ensure_main_model", "ensure_dit_model", "ensure_vae_model"):
            if hasattr(mod, n):
                setattr(mod, n, _no_download)
        setattr(mod, "check_main_model_exists", _main_exists)
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    rep = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "bf16": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()), "runs": []}
    t0 = time.time(); h = AceStepHandler()
    msg, ok = h.initialize_service(project_root=str(root), config_path="acestep-v15-turbo", device=device, offload_to_cpu=(device == "cuda"), offload_dit_to_cpu=(device == "cuda"))  # cpu: float32, for tasks that overflow in fp16 on Turing
    rep.update(init_s=round(time.time() - t0, 1), init_ok=ok, init_msg=str(msg)[-800:], dtype=str(getattr(h, "dtype", "")))
    print(json.dumps({k: v for k, v in rep.items() if k != "runs"}), flush=True)
    if not ok:
        (out / "report.json").write_text(json.dumps(rep, indent=1)); sys.exit(2)
    for p in json.loads(Path(prompts).read_text(encoding="utf-8")):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        extra = {}
        if p.get("task") == "cover":  # re-render a source piece's structure (evaluation of structure vs rendering; not RENAT's work)
            extra = {"src_audio": str(Path(p["src_audio"]).resolve()), "audio_cover_strength": float(p.get("cover_strength", 0.5))}
        gp = GenerationParams(task_type=p.get("task", "text2music"), thinking=False, caption=p["caption"], lyrics="[Instrumental]", instrumental=True, **extra,
                              bpm=p.get("bpm"), keyscale=p.get("keyscale", ""), timesignature=p.get("timesignature", "4"), duration=p.get("duration", 60),
                              inference_steps=8, seed=p.get("seed", 1), use_cot_metas=False, use_cot_caption=False, use_cot_language=False)
        res = generate_music(h, None, params=gp, config=GenerationConfig(batch_size=1, audio_format="wav"), save_dir=str(out / p["id"]))
        r = {"id": p["id"], "ok": bool(res.success), "s": round(time.time() - t1, 1), "vram_peak_mib": int(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0,
             "files": [a.get("path") for a in (res.audios or [])], "msg": str(res.status_message)[-300:]}
        rep["runs"].append(r); print(json.dumps(r), flush=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
