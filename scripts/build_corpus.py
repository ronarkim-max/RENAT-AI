"""Build the G2 Creative Corpus: Tate CC0 metadata + seed sources + verified data-engine creations."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genesis import corpus, datasets, planners, bench
from genesis.experience import ExperienceRegistry

tate_csv, commit, out, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
reg = ExperienceRegistry(out / "corpus.jsonl")
t = time.time()
rep = {"tate": datasets.import_tate(tate_csv, reg, source_commit=commit)}
for s in corpus.SEED_SOURCES:
    corpus.add_source(reg, s)
co = datasets.media_cooccurrence(reg)
reg.append({"id": "wiki-media-cooccurrence-tate", "kind": "wiki", "origin": "simulation", "task": "media co-occurrence in time-based Tate works",
            "summary": json.dumps(co), "family": "wiki-tate", "split": "dev",
            "rights": {"license": "CC0-1.0", "consent": True, "uses": ["reference", "analysis", "train", "redistribute"]},
            "verification": {"status": "passed", "by": "computed from CC0 metadata"}})
rep["cooccurrence"] = co
seeds = datasets.brief_seeds(reg, n, seed=0)
cases, _, _ = bench.load_v2()
from genesis.plandsl import leak_check
rep["seed_leak_check"] = leak_check([s["brief"] for s in seeds], [c["brief"] for c in cases])
rep["engine"] = datasets.data_engine(reg, planners.studio_planner, seeds, author="agent:studio-planner")
rep["corpus"] = corpus.corpus_stats(reg)
rep["chain"] = reg.verify()
rep["seconds"] = round(time.time() - t, 1)
try:
    datasets.export_training_jsonl(reg, out / "train.jsonl", [c["brief"] for c in cases])
except Exception as e:
    rep["export"] = f"refused: {e}"
(out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in rep.items() if k != "cooccurrence"}, ensure_ascii=False))
