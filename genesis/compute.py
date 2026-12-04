"""Adaptive Compute: one model contract, several execution profiles. Measures, never assumes."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess

PROFILES = {
    "dev-cpu": {"inference": "numpy (genesis.nn)", "training": "numpy (genesis.nn)", "max_model": "tiny",
                "status": "available"},
    "local-3090": {"inference": "llama.cpp GGUF (official) baseline", "training": "official PEFT/NeMo path",
                   "max_model": "Nemotron 3.5 Bolt 74B-A9B 24GB (2-bit) candidate — unverified",
                   "status": "not present in this environment"},
    "rented-train": {"inference": "vLLM/official", "training": "official BF16 recipe",
                     "max_model": "per approved budget", "status": "requires user budget approval"},
}


def measure() -> dict:
    mem_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem_kb = int(line.split()[1])
    except OSError:
        pass
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            gpu = None
    du = shutil.disk_usage(os.getcwd())
    return {"cpus": os.cpu_count(), "ram_gb": round(mem_kb / 1024 / 1024, 2), "gpu": gpu,
            "disk_free_gb": round(du.free / 1e9, 1), "python": platform.python_version(),
            "machine": platform.machine()}


def select_profile(env: dict) -> str:
    if env.get("gpu") and "24" in str(env["gpu"]):
        return "local-3090"
    return "dev-cpu"


# ====================================================================== low-end planner (pc-gtx1660s)
"""Memory/speed planner for consumer hardware. All outputs are ESTIMATES until measured with
`llama-bench` on the target PC; the planner states its assumptions and calibration source."""

HARDWARE = {
    "gtx1660s-6g": {
        "gpu": "NVIDIA GeForce GTX 1660 SUPER (TU116)", "compute_capability": "7.5", "vram_gb": 6.0,
        "vram_bandwidth_gbs": 336.0, "tensor_cores": 0, "fp16": "dedicated FP16 units, 2x FP32 rate (~10 TFLOPS)",
        "bf16": False, "int8_dp4a": True, "pcie": "3.0 x16",
        "ram_gb": 16.0, "ram_bandwidth_gbs": 38.0,  # dual-channel DDR4-2400..3200 assumed; measure on the PC
        "reserve_vram_gb": 0.8,  # CUDA context + compute buffers + desktop
        "reserve_ram_gb": 4.5,   # OS + browser + RENAT studio
        "notes": ["no Tensor Cores: FlashAttention-2 kernels (sm80+) and tensor-core GEMMs unavailable; llama.cpp "
                  "uses MMQ/dp4a integer kernels and its non-tensor FA path",
                  "no BF16: training must use FP16 mixed precision (loss scaling) or FP32",
                  "6 GB VRAM: dense ≤ ~8B at 4-bit fully on GPU; MoE via --n-cpu-moe; 14B dense = split, slow"],
    },
}
# llama.cpp GGUF average bits per weight (approximate, includes scales)
BPW = {"Q8_0": 8.5, "Q6_K": 6.56, "Q5_K_M": 5.69, "Q4_K_M": 4.85, "IQ4_XS": 4.25, "Q3_K_M": 3.91,
       "IQ3_XXS": 3.06, "Q2_K": 2.96, "IQ2_M": 2.7, "IQ2_XXS": 2.06, "native-4bit": 4.0}
# decode efficiency vs. raw bandwidth, calibrated so a 7B Q4_0 (~4.5 bpw) on the GTX 1660 gives ~41 tok/s
# (public llama.cpp CUDA benchmark, see research/genesis/G2-lowend.md)
GPU_EFF, CPU_EFF = 0.48, 0.55

MODELS = {
    "qwen3.5-4b": {"params_b": 4.7, "active_b": 4.7, "kv_kib_tok": 32.0, "license": "Apache-2.0", "moe": False,
                   "repo": "Qwen/Qwen3.5-4B", "role": "default chat+planner (fully on GPU)"},
    "qwen3.5-9b": {"params_b": 9.7, "active_b": 9.7, "kv_kib_tok": 32.0, "license": "Apache-2.0", "moe": False,
                   "repo": "Qwen/Qwen3.5-9B", "role": "quality mode (needs 3-bit to fit or CPU split)"},
    "gemma-4-e4b": {"params_b": 8.0, "active_b": 4.5, "kv_kib_tok": 15.1, "license": "Apache-2.0", "moe": False,
                    "repo": "google/gemma-4-E4B-it", "role": "multimodal (image/audio in) alternative",
                    "note": "total parameter count incl. per-layer embeddings uncertain; size from QAT download"},
    "nemotron-3.5-bolt-e4b": {"params_b": 8.0, "active_b": 4.5, "kv_kib_tok": 15.1, "license": "OpenMDW-1.1", "moe": False,
                              "repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", "role": "instruction-following alternative",
                              "fixed_quant": "native-4bit"},
    "qwen3-14b": {"params_b": 14.8, "active_b": 14.8, "kv_kib_tok": 160.0, "license": "Apache-2.0", "moe": False,
                  "repo": "Qwen/Qwen3-14B", "role": "14B dense research (CPU/GPU split)"},
    "qwen3.6-35b-a3b": {"params_b": 35.0, "active_b": 3.0, "kv_kib_tok": 20.0, "license": "Apache-2.0", "moe": True,
                        "expert_frac": 0.92, "repo": "Qwen/Qwen3.6-35B-A3B", "role": "large MoE via expert offload"},
}


def plan_model(model: str, quant: str, hw: str = "gtx1660s-6g", ctx: int = 8192) -> dict:
    h, m = HARDWARE[hw], MODELS[model]
    quant = m.get("fixed_quant", quant)
    bpw = BPW[quant]
    file_gb = m["params_b"] * bpw / 8 * 1.03
    kv_gb = m["kv_kib_tok"] * 1024 * ctx / 1e9
    vram = h["vram_gb"] - h["reserve_vram_gb"]
    ram = h["ram_gb"] - h["reserve_ram_gb"]
    plan = {"model": model, "quant": quant, "license": m["license"], "repo": m["repo"], "file_gb": round(file_gb, 2),
            "kv_gb_at_ctx": round(kv_gb, 2), "ctx": ctx, "estimate": True}
    active_gb = m["active_b"] * bpw / 8
    if m["moe"]:
        dense_gb = file_gb * (1 - m["expert_frac"])
        expert_gb = file_gb * m["expert_frac"]
        gpu_expert = max(0.0, vram - dense_gb - kv_gb)
        cpu_expert = max(0.0, expert_gb - gpu_expert)
        fits = cpu_expert <= ram
        frac_cpu = cpu_expert / expert_gb if expert_gb else 0
        act_expert = active_gb * m["expert_frac"]
        t = (active_gb * (1 - m["expert_frac"]) + act_expert * (1 - frac_cpu)) / (h["vram_bandwidth_gbs"] * GPU_EFF) + \
            act_expert * frac_cpu / (h["ram_bandwidth_gbs"] * CPU_EFF)
        plan.update(fits=fits, placement=f"all layers -ngl 99, experts of ~{round(frac_cpu*100)}% layers on CPU (--n-cpu-moe)",
                    gpu_gb=round(dense_gb + kv_gb + gpu_expert, 2), cpu_ram_gb=round(cpu_expert, 2),
                    est_decode_tok_s=round(1 / t, 1) if fits else 0.0,
                    flags=["-ngl", "99", "--n-cpu-moe", "<sweep>", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmap"])
    else:
        on_gpu = min(1.0, max(0.0, (vram - kv_gb) / file_gb))
        cpu_gb = file_gb * (1 - on_gpu)
        fits = cpu_gb <= ram
        t = active_gb * on_gpu / (h["vram_bandwidth_gbs"] * GPU_EFF) + active_gb * (1 - on_gpu) / (h["ram_bandwidth_gbs"] * CPU_EFF)
        plan.update(fits=fits, placement="fully on GPU" if on_gpu >= 0.999 else f"{round(on_gpu*100)}% layers on GPU (-ngl N), rest CPU",
                    gpu_gb=round(file_gb * on_gpu + kv_gb, 2), cpu_ram_gb=round(cpu_gb, 2),
                    est_decode_tok_s=round(1 / t, 1) if fits else 0.0,
                    flags=["-ngl", "99" if on_gpu >= 0.999 else "<sweep>", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
    return plan


def lowend_shortlist(hw: str = "gtx1660s-6g") -> list[dict]:
    combos = [("qwen3.5-4b", "Q4_K_M", 16384), ("qwen3.5-4b", "Q6_K", 8192), ("qwen3.5-9b", "Q4_K_M", 8192),
              ("qwen3.5-9b", "IQ3_XXS", 8192), ("gemma-4-e4b", "Q4_K_M", 8192), ("nemotron-3.5-bolt-e4b", "native-4bit", 8192),
              ("qwen3-14b", "Q4_K_M", 4096), ("qwen3-14b", "IQ3_XXS", 4096), ("qwen3.6-35b-a3b", "IQ2_XXS", 8192),
              ("qwen3.6-35b-a3b", "Q3_K_M", 8192)]
    return [plan_model(m, q, hw, c) for m, q, c in combos]


def qlora_vram_estimate(params_b: float, seq: int = 1024, rank: int = 16, hidden: int = 2560, layers: int = 36) -> dict:
    """Rough QLoRA (4-bit base, FP16 compute, gradient checkpointing, batch 1) VRAM estimate in GB."""
    base = params_b * 4.5 / 8
    lora_params = 2 * rank * hidden * 4 * layers  # q,k,v,o adapters
    adapters = lora_params * (2 + 2 + 8) / 1e9    # fp16 weights + grads + fp32 Adam moments
    acts = layers * seq * hidden * 2 * 2 / 1e9 + seq * 151_000 * 2 * 2 / 1e9  # checkpointed acts + logits
    total = base + adapters + acts + 0.6
    return {"params_b": params_b, "seq": seq, "rank": rank, "est_vram_gb": round(total, 2), "estimate": True}


# ====================================================================== large-model streaming tier (GPU / RAM / SSD)
"""Three-tier residency model for MoE checkpoints larger than VRAM+RAM (Bolt 74B, Edge0 145B/120B).
Per token, active expert bytes not resident in VRAM/RAM must be read from SSD. Two cache regimes bracket reality:
uniform expert access (pessimistic) and skewed/hot-expert access with hit rate ≈ sqrt(resident fraction) (optimistic,
roughly what a static expert profile + prerouter prefetch buys). Replace ssd_gbs with the PC's DiskSpd measurement."""

LARGE = {
    "nemotron-3.5-bolt-74b-a9b-24gb": {"file_gb": 22.0, "active_b": 9.0, "bpw": 2.4, "expert_frac": 0.85, "license": "OpenMDW-1.1",
                                        "repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF", "engine": "llama.cpp (official GGUF path)",
                                        "notes": "hybrid Mamba-2/Transformer MoE; native 2-bit QAD; official llama.cpp + vLLM paths"},
    "edge0-120b-q3k": {"file_gb": 30.0, "active_b": 10.0, "bpw": 3.4, "expert_frac": 0.9, "license": "Edge0 Community Model License 1.0 + Qwen Community License 1.0",
                       "repo": "Edge0/Edge0-120B-q3k", "engine": "edge0-infer / edge0-strata only (CUDA 13; Turing support unverified)"},
    "edge0-145b-q3k": {"file_gb": 43.8, "active_b": 10.12, "bpw": 3.4, "expert_frac": 0.9, "license": "Edge0 Community Model License 1.0 + Qwen Community License 1.0",
                       "repo": "Edge0/Edge0-145B-q3k", "engine": "edge0-infer / edge0-strata only (CUDA 13; Turing support unverified)",
                       "notes": "latent MoE 48 layers, 512 experts, top-10 + 1 shared"},
}


def plan_streaming(model: str, hw: str = "gtx1660s-6g", ssd_gbs: float = 2.0, ram_gb: float | None = None) -> dict:
    h, m = HARDWARE[hw], LARGE[model]
    vram = h["vram_gb"] - h["reserve_vram_gb"] - 0.6          # attention/KV/compute buffers for the dense part
    ram = (ram_gb if ram_gb is not None else h["ram_gb"]) - h["reserve_ram_gb"]
    resident = min(m["file_gb"], max(0.0, vram) + max(0.0, ram))
    frac_res = resident / m["file_gb"]
    active = m["active_b"] * m["bpw"] / 8                       # GB touched per token
    act_exp = active * m["expert_frac"]
    act_dense = active - act_exp
    out = {"model": model, "file_gb": m["file_gb"], "resident_gb": round(resident, 1), "resident_frac": round(frac_res, 3),
           "active_gb_per_token": round(active, 2), "ssd_gbs_assumed": ssd_gbs, "ram_gb": ram + h["reserve_ram_gb"],
           "engine": m["engine"], "license": m["license"], "estimate": True}
    for regime, hit in (("uniform", frac_res), ("hot_experts", min(1.0, frac_res ** 0.5))):
        miss_gb = act_exp * (1 - hit)
        t_gpu = act_dense / (h["vram_bandwidth_gbs"] * GPU_EFF)
        t_ram = act_exp * hit / (h["ram_bandwidth_gbs"] * CPU_EFF)   # resident experts mostly computed on CPU
        t_ssd = miss_gb / ssd_gbs if ssd_gbs else float("inf")
        out[regime] = {"ssd_gb_per_token": round(miss_gb, 2), "est_tok_s": round(1 / (t_gpu + t_ram + t_ssd), 2),
                       "bottleneck": max((("ssd", t_ssd), ("ram", t_ram), ("gpu", t_gpu)), key=lambda x: x[1])[0]}
    return out


def min_ram_for_residency(model: str, hw: str = "gtx1660s-6g") -> dict:
    """Smallest system RAM (GB) so the whole checkpoint is resident (no SSD streaming), and the resulting estimate."""
    h, m = HARDWARE[hw], LARGE[model]
    vram = h["vram_gb"] - h["reserve_vram_gb"] - 0.6
    need = m["file_gb"] - vram + h["reserve_ram_gb"]
    sizes = [16, 24, 32, 48, 64, 96, 128]
    ram = next(s for s in sizes if s >= need)
    return {"model": model, "ram_needed_gb": round(need, 1), "next_standard_size_gb": ram,
            "est_at_that_ram": plan_streaming(model, hw, ssd_gbs=2.0, ram_gb=ram)["uniform"]}
