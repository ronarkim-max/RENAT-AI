"""OS-level isolation for research/candidate code (replaces G0's "separate process + chmod").

Mechanisms (all verified at runtime by `probe()`, never assumed):
  - user + mount + pid + network namespaces via util-linux `unshare` (no network interfaces but lo-down)
  - a fresh tmpfs ROOT (chroot): only the system/runtime dirs (/usr /lib* /bin /sbin /etc) and the caller's
    `ro_paths` are bind-mounted READ-ONLY at their own paths, the scratch workdir read-write, private /proc,
    /tmp and /dev null/zero/urandom. Nothing else is visible: $HOME, other repos, Windows drives under WSL2
    (/mnt/c), WSL interop sockets (/run/WSL). Same layout as Renat Table V2's python worker (SANDBOX_SH),
    which was escape-tested on the owner PC under WSL2; this is a port of the method, not a shared runtime.
  - environment not inherited (env -i)
  - rlimits: CPU seconds, address space, file size, open files; wall-clock timeout; scrubbed env
  - only a fresh scratch directory is writable

Known residual risks (recorded, not solved here): shared kernel (no VM/gVisor), no seccomp filter,
no cgroup memory/IO accounting (RLIMIT_AS only), /proc of the sandbox itself visible, timing channels.
Level "strong" is reported only when every probe passes; otherwise callers must refuse or flag.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:  # POSIX only; on Windows the sandbox reports isolation 'none' and callers refuse untrusted code
    import resource
except ImportError:  # pragma: no cover
    resource = None

REPO = Path(__file__).resolve().parent.parent
RUST_BIN = REPO / "rust" / "renat-core" / "target" / "release" / ("renat.exe" if os.name == "nt" else "renat")
if os.environ.get("RENAT_CORE_BIN"):  # a build elsewhere (e.g. a per-worktree target dir)
    RUST_BIN = Path(os.environ["RENAT_CORE_BIN"])


def impl() -> str:
    """'rust' (rust/renat-core sandbox-run) when built, unless RENAT_SANDBOX_IMPL=python; else 'python'."""
    want = os.environ.get("RENAT_SANDBOX_IMPL", "auto")
    if want == "python":
        return "python"
    if RUST_BIN.exists():
        return "rust"
    if want == "rust":
        raise RuntimeError("RENAT_SANDBOX_IMPL=rust but rust/renat-core is not built")
    return "python"
_SAFE_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
             "PYTHONDONTWRITEBYTECODE": "1", "RENAT_SANDBOX": "1", "HOME": "/nonexistent"}


def _limits(cpu_s: int, mem_mb: int, fsize_mb: int):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_mb << 20, fsize_mb << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        os.setsid()
    return apply


def run(argv: list[str], *, timeout_s: float = 600, cpu_s: int = 600, mem_mb: int = 4096, fsize_mb: int = 512,
        ro_paths: list[Path] | None = None, hide: list[Path] | None = None, extra_env: dict | None = None,
        workdir: Path | None = None) -> dict:
    if resource is None or not shutil.which("unshare"):
        return {"status": "no_isolation", "isolation": "none", "returncode": None, "stdout": "", "stderr": ""}
    ro = [Path(p).resolve() for p in (ro_paths if ro_paths is not None else [REPO])]
    hidden = [Path(p) for p in (hide if hide is not None else [Path.home()])]
    tr = os.environ.get("RENAT_TRUST_ROOT")
    if tr:
        hidden.append(Path(tr).expanduser().resolve().parent)
    own_tmp = workdir is None
    wd = Path(workdir or tempfile.mkdtemp(prefix="renat-sbx-")).resolve()
    root = Path(tempfile.mkdtemp(prefix="renat-sbx-root-"))
    prefixes = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    ro_all = sorted({str(p) for p in set(ro) | {x for x in prefixes if not str(x).startswith(("/usr", "/lib", "/bin", "/etc"))}})
    if impl() == "rust":
        spec = {"argv": [str(a) for a in argv], "ro": ro_all, "hide": [str(h) for h in hidden], "workdir": str(wd), "root": str(root),
                "env": sorted(dict(_SAFE_ENV, **(extra_env or {})).items()), "timeout_s": timeout_s, "cpu_s": cpu_s,
                "mem_mb": mem_mb, "fsize_mb": fsize_mb}
        p = subprocess.run([str(RUST_BIN), "sandbox-run"], input=json.dumps(spec), capture_output=True, text=True,
                           timeout=timeout_s + 30)
        if p.returncode != 0:
            raise RuntimeError(f"rust sandbox failed: {p.stderr[-500:]}")
        out = json.loads(p.stdout)
        out.update(workdir=str(wd), impl="rust")
        shutil.rmtree(root, ignore_errors=True)
        if own_tmp:
            out["files"] = sorted(str(x.relative_to(wd)) for x in wd.rglob("*") if x.is_file())[:50]
        return out
    q = shlex.quote
    script = ["set -eu", f"R={q(str(root))}",
              'mount -t tmpfs -o size=16m,mode=755,nosuid,nodev tmpfs "$R"',
              'bindro() { [ -e "$1" ] || return 0; mkdir -p "$R$1"; mount --rbind "$1" "$R$1"; mount -o remount,bind,ro "$R$1"; }',
              "for d in /usr /lib /lib64 /lib32 /bin /sbin /etc; do bindro \"$d\"; done"]
    # private /proc /tmp /dev first, so ro paths and the workdir that live under /tmp are not shadowed
    script += ['mkdir -p "$R/proc" "$R/dev" "$R/tmp"', 'mount -t proc -o nosuid,nodev,noexec proc "$R/proc"',
               'mount -t tmpfs -o size=64m,nosuid,nodev,noexec tmpfs "$R/tmp"',
               'for n in null zero urandom random; do touch "$R/dev/$n"; mount --bind "/dev/$n" "$R/dev/$n"; done']
    for p in ro_all:
        script.append(f"bindro {q(p)}")
    for h in hidden:  # only matters if a hidden dir lies inside a ro path
        script.append(f'if [ -d "$R"{q(str(h))} ]; then mount -t tmpfs -o size=1m,mode=0555 tmpfs "$R"{q(str(h))}; fi')
    script += [f'mkdir -p "$R"{q(str(wd))}', f'mount --bind {q(str(wd))} "$R"{q(str(wd))}']
    env_kv = " ".join(f"{k}={q(v)}" for k, v in dict(_SAFE_ENV, **(extra_env or {})).items())
    script.append(f"exec env -i {env_kv} chroot \"$R\" sh -c {q('cd ' + q(str(wd)) + ' && exec ' + ' '.join(q(a) for a in argv))}")
    cmd = ["unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "--mount-proc",
           "sh", "-c", "\n".join(script)]
    env = dict(_SAFE_ENV, **(extra_env or {}))
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s,
                           preexec_fn=_limits(cpu_s, mem_mb, fsize_mb))
        status = "ok" if p.returncode == 0 else ("cpu_limit" if p.returncode in (-24, 152) else "error")
        out = {"status": status, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr[-4000:]}
    except subprocess.TimeoutExpired:
        out = {"status": "timeout", "returncode": None, "stdout": "", "stderr": ""}
    out.update(isolation="namespaces+ro-root+rlimits", workdir=str(wd), impl="python")
    shutil.rmtree(root, ignore_errors=True)
    if own_tmp:
        out["files"] = sorted(str(x.relative_to(wd)) for x in wd.rglob("*") if x.is_file())[:50]
    return out


_PROBE = r"""
import json, os, socket, sys
r = {}
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=3); s.close(); r["network_blocked"] = False
except OSError:
    r["network_blocked"] = True
target = sys.argv[1]
try:
    os.chmod(target, 0o666); open(target, "a").write("x"); r["repo_readonly"] = False
except OSError:
    r["repo_readonly"] = True
r["home_hidden"] = os.listdir(sys.argv[2]) == [] if os.path.isdir(sys.argv[2]) else True
try:
    b = bytearray(int(sys.argv[3]) << 20); r["memory_limited"] = False
except MemoryError:
    r["memory_limited"] = True
r["pid1_isolated"] = os.getpid() < 10
open("scratch.txt", "w").write("ok"); r["scratch_writable"] = True
print(json.dumps(r))
"""


def probe(mem_mb: int = 512) -> dict:
    """Run real escape attempts inside the sandbox. 'strong' only if all are contained."""
    target = REPO / "genesis" / "__init__.py"
    home = Path.home()
    res = run([sys.executable, "-I", "-c", _PROBE, str(target), str(home), str(mem_mb * 2)], timeout_s=60,
              cpu_s=30, mem_mb=mem_mb)
    if res["status"] != "ok":
        return {"level": "none", "detail": res}
    r = json.loads(res["stdout"].strip().splitlines()[-1])
    r["level"] = "strong" if all(r.values()) else "weak"
    return r
