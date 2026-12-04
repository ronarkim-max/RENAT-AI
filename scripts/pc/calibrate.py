"""Run on the user's PC: measure real llama.cpp speed and store it next to the planner's estimate.

usage: python scripts/pc/calibrate.py --bench <path-to-llama-bench> --gguf <model.gguf> --model qwen3.5-4b --quant Q4_K_M \
           [--ngl 99] [--n-cpu-moe N] --out var/pc/calibration.jsonl
       python scripts/pc/calibrate.py --parse bench.json --model ... --quant ...   (parse an existing llama-bench -o json file)
Writes one JSONL line per run: measured tok/s, the planner estimate, ratio, hardware string, llama.cpp build.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genesis import compute


def parse(bench_json: list[dict]) -> dict:
    tg = [r for r in bench_json if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0]
    pp = [r for r in bench_json if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0]
    first = bench_json[0] if bench_json else {}
    return {"decode_tok_s": tg[0]["avg_ts"] if tg else None, "prompt_tok_s": pp[0]["avg_ts"] if pp else None,
            "gpu": first.get("gpu_info"), "build": first.get("build_commit"), "n_gpu_layers": first.get("n_gpu_layers"),
            "model_size_bytes": first.get("model_size")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench"); ap.add_argument("--gguf"); ap.add_argument("--parse")
    ap.add_argument("--model", required=True); ap.add_argument("--quant", required=True)
    ap.add_argument("--ngl", default="99"); ap.add_argument("--n-cpu-moe"); ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--out", default="var/pc/calibration.jsonl")
    a = ap.parse_args()
    if a.parse:
        data = json.loads(Path(a.parse).read_text())
    else:
        cmd = [a.bench, "-m", a.gguf, "-ngl", a.ngl, "-p", "512", "-n", "128", "-o", "json", "-fa", "1"]
        if a.n_cpu_moe:
            cmd += ["--n-cpu-moe", a.n_cpu_moe]
        data = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    m = parse(data)
    est = compute.plan_model(a.model, a.quant, "gtx1660s-6g", a.ctx)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": a.model, "quant": a.quant, "measured": m,
           "estimate_tok_s": est["est_decode_tok_s"], "ratio_measured_over_estimate":
           round(m["decode_tok_s"] / est["est_decode_tok_s"], 3) if m["decode_tok_s"] and est["est_decode_tok_s"] else None,
           "args": {"ngl": a.ngl, "n_cpu_moe": a.n_cpu_moe}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
