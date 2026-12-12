from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from hashlib import sha256

import numpy as np

from scripts import response_refine as tune, response_verify as verify


class MeasuredCorrection(unittest.TestCase):
    def test_projection_and_repeat_disagreement(self):
        observations = [dict(uv=[i,j],measured=[-20+i,.4+.1*j]) for i in (0,1) for j in (0,1)]
        result = tune.propose(observations,[-19.2,.67])
        self.assertTrue(np.all(np.abs(result["direction"])<=.12))
        self.assertTrue(np.all((np.asarray(result["grid"])>=0)&(np.asarray(result["grid"])<=1)))
        with self.assertRaises(ValueError):
            tune.propose(observations+[dict(uv=[0,1],measured=[-12,.5])],[-19.2,.67])
        with self.assertRaises(ValueError):
            tune.propose(observations,[-19,.5])

    def test_kick_full_scale_allowed_mix_full_scale_forbidden(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hashes = {}
            def set_track(k,value):
                raw = np.full(192000,value,dtype="<f8").tobytes()
                (folder/("before-"+k+".f64le")).write_bytes(raw)
                hashes[k] = sha256(raw).hexdigest()
            set_track("kick",1.)
            set_track("pad",0.)
            set_track("mix",.7)
            verify.measure(folder,"before",hashes)
            set_track("pad",1/.7-1)
            set_track("mix",1.)
            with self.assertRaises(ValueError):
                verify.measure(folder,"before",hashes)
            set_track("mix",.7)
            set_track("pad",0.)
            set_track("kick",1.001)
            with self.assertRaises(ValueError):
                verify.measure(folder,"before",hashes)


if __name__ == "__main__":
    unittest.main()
