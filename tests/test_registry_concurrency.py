"""OS-level append serialization. Synthetic registry in a private temporary directory."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from pathlib import Path
import tempfile
from threading import Barrier
import unittest

from genesis.experience import ExperienceRegistry


def record(i):
    return dict(id=f"note-{i}", kind="evidence", task="화음", family="local-synthetic", split="train",
                origin="simulation", rights=dict(consent=True, license="self-generated", uses=["train"]),
                verification=dict(status="passed"))


def writer(path, n, start):
    reg = ExperienceRegistry(path)
    start.wait(timeout=15)
    for i in range(8):
        reg.append(record(1+i+8*n))


class RegistryConcurrency(unittest.TestCase):
    def test_local_writers(self):
        for processes in (False, True):
            with self.subTest(processes=processes), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "experience.jsonl"
                reg = ExperienceRegistry(path)
                reg.append(record(0))
                if processes:
                    ctx = multiprocessing.get_context("spawn")
                    start = ctx.Barrier(4)
                    jobs = [ctx.Process(target=writer, args=(path, i, start)) for i in range(4)]
                    try:
                        for job in jobs:
                            job.start()
                        for job in jobs:
                            job.join(30)
                            self.assertEqual(job.exitcode, 0)
                    finally:
                        for job in jobs:
                            if job.is_alive():
                                job.terminate()
                                job.join(5)
                else:
                    start = Barrier(4)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        futures = [pool.submit(writer, path, i, start) for i in range(4)]
                        for job in futures:
                            job.result()
                records = reg.verified_records()
                self.assertEqual(len(records), 33)
                self.assertEqual({r["id"] for r in records}, {record(i)["id"] for i in range(33)})
                self.assertEqual(len(reg.training_manifest()["records"]), 33)


if __name__ == "__main__":
    unittest.main()
