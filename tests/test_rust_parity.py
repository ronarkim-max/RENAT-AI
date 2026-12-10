"""Python <-> Rust (rust/renat-core) parity for the migrated slice. Skipped when the binary is not built:
   cargo build --release --manifest-path rust/renat-core/Cargo.toml"""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from genesis import rft
from genesis.util import canonical, sha256_obj

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "rust" / "renat-core" / "target" / "release" / "renat"


def run(args, stdin=""):
    p = subprocess.run([str(BIN), *args], input=stdin.encode(), capture_output=True)
    return p.returncode, p.stdout.decode()


def rnd_value(r, depth=0):
    k = r.randrange(7 if depth < 3 else 4)
    if k == 0:
        return r.choice([None, True, False])
    if k == 1:
        return r.randint(-10**15, 10**15)
    if k == 2:
        return r.choice([r.uniform(-1, 1) * 10 ** r.randint(-12, 22), 0.0, -0.0, 1e16, 1e-5, 0.1, 100.0, 5e-324, 1.7976931348623157e308])
    if k == 3:
        return "".join(r.choice(["a", "Z", "가", "😀", "\u0001", "\n", "\t", '"', "\\", " ", "\x7f", "é", "�"]) for _ in range(r.randint(0, 8)))
    if k == 4:
        return [rnd_value(r, depth + 1) for _ in range(r.randint(0, 4))]
    return {f"{r.choice(['', 'B', 'a', '😀', 'ﬀ', '가', '\u0002'])}k{r.randint(0, 99)}{r.choice(['', 'é', '😀', 'ﬀ'])}": rnd_value(r, depth + 1)
            for _ in range(r.randint(0, 4))}


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustParity(unittest.TestCase):
    def test_canonical_and_hash_fuzz(self):
        r = random.Random(7)
        for _ in range(400):
            v = rnd_value(r)
            s = json.dumps(v, ensure_ascii=False)
            code, out = run(["canon", "genesis"], s)
            self.assertEqual(code, 0)
            self.assertEqual(out, canonical(v), s)
            self.assertEqual(run(["hash-obj"], s)[1].strip(), sha256_obj(v))

    def test_real_experience_hashes(self):
        f = REPO / "research/genesis/lce/lce001-v1-runs-2026-12-10/run-qwen4b-cpu-v3.2.jsonl"
        for line in f.read_text("utf-8").splitlines():
            v = json.loads(line)
            self.assertEqual(run(["hash-obj"], line)[1].strip(), sha256_obj(v))

    def test_rft_select_parity(self):
        r = random.Random(3)
        cases = rft.dev_cases()
        rows = []
        for c in cases:
            for s in range(3):
                ok = r.random() < 0.6
                beta = r.choice([1.0, 2.0, r.uniform(0, 3)])  # duplicate plans exercise the distinct-plan rule
                rows.append({"case": c["id"], "family": c["family"], "sample": s, "brief": c["brief"], "hash": f"h{c['id']}{s}",
                             "plan": {"laws": [{"id": "l", "kind": "sir", "params": {"beta": beta, "i0": 1e-5}}], "media": [], "routes": []},
                             "grade": {"valid": ok, "score": r.choice([0.5, 0.7, round(r.random(), 4)]) if ok else 0.0}})
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / "s.jsonl"
            sp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), "utf-8")
            sysf = Path(d) / "sys.txt"
            sysf.write_text("SYSTEM 규칙", "utf-8")
            for pc in (1, 2, 3):
                code, out = run(["rft-select", "--threshold", "0.5", "--per-case", str(pc), "--system-file", str(sysf), str(sp)])
                self.assertEqual(code, 0)
                got = [json.loads(x) for x in out.splitlines()]
                want = rft.select(rows, threshold=0.5, system="SYSTEM 규칙", per_case=pc)
                self.assertEqual(got, want)
                self.assertEqual([g["messages"][2]["content"] for g in got], [w["messages"][2]["content"] for w in want])

    def test_leak_check_parity(self):
        from genesis import bench
        from genesis.plandsl import leak_check
        locked = [c["brief"] for c in bench.load_v2()[0]]
        with tempfile.TemporaryDirectory() as d:
            lf = Path(d) / "locked.json"
            lf.write_text(json.dumps(locked, ensure_ascii=False), "utf-8")
            texts = [c["brief"] for c in rft.dev_cases()]
            code, out = run(["leak-check", "--locked", str(lf)], "\n".join(texts))
            self.assertEqual((code, json.loads(out)["overlap"]), (0, 0))
            leak_check(texts, locked)
            bad = texts + [locked[5][:60] + " extra words"]
            code, out = run(["leak-check", "--locked", str(lf)], "\n".join(bad))
            self.assertEqual(code, 1)
            with self.assertRaises(Exception):
                leak_check(bad, locked)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(BIN.exists(), "rust binary not built")
class TestRustSandboxParity(unittest.TestCase):
    def _both(self, argv, **kw):
        import os
        import sys
        from genesis import sandbox
        out = {}
        for impl in ("python", "rust"):
            os.environ["RENAT_SANDBOX_IMPL"] = impl
            try:
                r = sandbox.run(argv, **kw)
            finally:
                os.environ.pop("RENAT_SANDBOX_IMPL", None)
            self.assertEqual(r["impl"], impl)
            out[impl] = {k: r[k] for k in ("status", "returncode", "stdout", "isolation")}
        return out

    def test_same_outcomes(self):
        import sys
        py = sys.executable
        cases = [
            ([py, "-I", "-c", "import os;print(sorted(os.environ))"], {}),                         # env -i + safe env
            ([py, "-I", "-c", "import os;print(os.path.exists('/root'), os.listdir('/'))"], {}),   # root layout
            ([py, "-I", "-c", "open('/usr/x','w')"], {}),                                          # ro /usr
            ([py, "-I", "-c", "import sys;sys.exit(3)"], {}),                                      # exit code
            ([py, "-I", "-c", "while True: pass"], {"cpu_s": 1, "timeout_s": 20}),                 # CPU rlimit
            ([py, "-I", "-c", "import time;time.sleep(30)"], {"timeout_s": 2}),                    # wall timeout
            ([py, "-I", "-c", "b=bytearray(900<<20);print('big')"], {"mem_mb": 512}),              # address space
        ]
        for argv, kw in cases:
            o = self._both(argv, **kw)
            self.assertEqual(o["python"], o["rust"], argv)
