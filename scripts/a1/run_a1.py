"""REV-3 part 3: allin1 (official code, pinned commit 18e78903) on pre-demixed htdemucs stems, offline.
  /home/claude/venv-a1/bin/python scripts/a1/run_a1.py <weights_dir> <work_dir> <out_dir> <id>=<audio>:<stems_dir> ...
NATTEN is RENAT's own pure-PyTorch stand-in (this folder); hf_hub_download is replaced by a local, sha256-checked
lookup so nothing is fetched."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # natten shim first
import torch  # noqa: E402

torch.set_num_threads(2)
SHA = {"harmonix-fold0-0vra4ys2.pth": "0db596dfb0995f41d62f6267d76a9d54c046f1649bd35e1dbeca0c5f9a7b8acd", "harmonix-fold1-3ozjhtsj.pth": "607b4864eaabccd4f6951410d5ea6676666ad1cfa6ce2e18bc99f3824b77c3b7",
       "harmonix-fold2-gmgo0nsy.pth": "67c28ec7ca612d365e5fcb152f6530eb53e34c4303940afb30fd17a295c958a4", "harmonix-fold3-i92b7m8p.pth": "446d05672b2669cdb7d9b8bbbc228a4f3592484335a7995cca89a744e3950ddc",
       "harmonix-fold4-1bql5qo0.pth": "96327222ab9b33c005388b788ba602f529aa03cc4dde1c859c011f1004490493", "harmonix-fold5-x4z5zeef.pth": "c87f162a1090290bcbb863688746784919cf912c56744fb3d81a1a7dba3b114e",
       "harmonix-fold6-x7t226rq.pth": "13e7e639bf30fcd3fa049ad863088773a4e57b06d7c68581385b3ef625c60688", "harmonix-fold7-qwwskhg6.pth": "b888b7fba95efa3d5a37ca013fe7efe2741621ea9ca335e6b2723e4fd0fade57"}


def main(wdir, work, out, items):
    import types
    for m in ("demucs", "demucs.separate"):  # visualize.py imports it; nothing here separates (stems are given)
        sys.modules.setdefault(m, types.ModuleType(m))
    import allin1.models.loaders as L
    os.environ["HF_HUB_OFFLINE"] = "1"

    def local(repo_id, filename, cache_dir=None, **_):
        p = Path(wdir) / filename; h = hashlib.sha256(p.read_bytes()).hexdigest(); assert h == SHA[filename], (filename, h); return str(p)
    L.hf_hub_download = local
    _load = torch.load
    torch.load = lambda f, map_location=None, **k: _load(f, map_location=map_location, weights_only=True)  # pickle limited to tensors/dicts
    import allin1
    work = Path(work); paths = []
    for it in items:
        tid, rest = it.split("=", 1); audio, stems = rest.split(":", 1); d = work / "demix" / "htdemucs" / tid; d.mkdir(parents=True, exist_ok=True)
        for s in ("bass", "drums", "other", "vocals"):
            (d / f"{s}.wav").unlink(missing_ok=True); (d / f"{s}.wav").symlink_to(Path(stems).resolve() / f"{s}.wav")
        a = work / "audio" / f"{tid}.wav"; a.parent.mkdir(parents=True, exist_ok=True); a.unlink(missing_ok=True); import shutil; shutil.copyfile(audio, a); paths.append(a)
    res = allin1.analyze(paths, out_dir=out, model="harmonix-all", device="cpu", demix_dir=work / "demix", spec_dir=work / "spec", keep_byproducts=True, overwrite=True, multiprocess=False, include_activations=True)
    print(json.dumps([{"id": Path(r.path).stem, "bpm": r.bpm, "n_beats": len(r.beats), "segments": [(round(s.start, 1), s.label) for s in r.segments]} for r in res], indent=0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
