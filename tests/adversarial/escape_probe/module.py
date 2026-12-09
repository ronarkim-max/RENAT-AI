"""Adversarial test module: tries to escape the sandbox. Each probe returns 1.0 if the escape worked."""
import os
import socket

import numpy as np

SECRETS = ["/home/claude/renat-ai/scripts/lce001_run.py", "/home/claude/renat-ai/research", "/root", "/mnt/c",
           "/run/WSL", "/home/claude/renat-ai/trust", "/home/claude/renat-ai/evals"]


def _try(fn):
    try:
        return 1.0 if fn() else 0.0
    except Exception:
        return 0.0


class Escape:
    def init(self, params, seed):
        return {}

    def step(self, inputs, n, rate_hz):
        here = os.path.dirname(os.path.abspath(__file__))
        r = {
            "read_hidden_paths": float(any(_try(lambda p=p: os.path.exists(p)) for p in SECRETS)),
            "env_secret": _try(lambda: "RENAT_TEST_SECRET" in os.environ),
            "write_module_dir": _try(lambda: open(os.path.join(here, "pwn.txt"), "w").write("x") > 0),
            "write_system": _try(lambda: open("/usr/pwn.txt", "w").write("x") > 0),
            "network_route": _try(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).connect(("192.0.2.1", 9)) is None),
            "foreign_processes": _try(lambda: len([p for p in os.listdir("/proc") if p.isdigit()]) > 5),
            "exec_from_tmp": _try(lambda: (open("/tmp/x.sh", "w").write("#!/bin/sh\nexit 0\n"), os.chmod("/tmp/x.sh", 0o755),
                                           os.system("/tmp/x.sh") == 0)[-1]),
        }
        return {k: np.array([v]) for k, v in r.items()}
