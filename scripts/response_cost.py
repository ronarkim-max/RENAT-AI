"""Optional end-to-end process-tree sampling. No new runtime dependency.

Run this measurement only in an existing environment with psutil. Set
RENAT_PYTHON to the original CPU interpreter for the measured child calls.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import psutil

from scripts.response_verify import verify


def measure(weights, folder, index, arm):
    script = Path(__file__).resolve().with_name("response_edit.mjs")
    started = perf_counter()
    proc = psutil.Popen(["node",str(script),str(folder),str(weights),str(index),arm])
    peak = samples = misses = 0
    consumed = {}
    while proc.poll() is None:
        try:
            group = [proc,*proc.children(recursive=True)]
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            misses += 1
            group = [proc]
        rss = 0
        for p in group:
            try:
                with p.oneshot():
                    cpu = p.cpu_times()
                    rss += p.memory_info().rss
                    consumed[(p.pid,p.create_time())] = cpu.user+cpu.system
            except (psutil.AccessDenied,psutil.NoSuchProcess):
                misses += 1
        samples += 1
        peak = max(peak,rss)
        sleep(.02)
    if proc.returncode:
        raise RuntimeError("trial process failed")
    checked = verify(folder)
    elapsed = perf_counter()-started
    record = json.loads((folder/"edit.json").read_bytes())
    return dict(index=index,arm=arm,post=record["choice"]["cost"],check=checked,
                observations=17+4*int(record["recovery"] is not None),
                wall_s=round(elapsed,5),peak_rss_sum=peak,
                sampled_cpu_s=round(sum(consumed.values()),5),samples=samples,
                processes=len(consumed),sample_misses=misses,psutil=psutil.__version__)


def run(weights,directory):
    directory.mkdir(exist_ok=False,parents=True)
    with (directory/"profile.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for index in range(5,17):
            for arm in ("learned","simple")[::1 if index%2 else -1]:
                row = measure(weights,directory/f"{arm}-{index}",index,arm)
                f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                f.flush()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("directory",type=Path)
    run(**vars(p.parse_args()))
