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
