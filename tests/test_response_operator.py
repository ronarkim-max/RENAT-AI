import unittest
import numpy as np
from genesis.response_operator import ResponseOperator


class Check(unittest.TestCase):
    def test_gradient_and_time(self):
        m = ResponseOperator()
        rng = np.random.default_rng(87)
        r, h, y = [rng.normal(size=s) for s in ((4, 6, 2), (4, 6), (4,))]
        loss, a, b = m.loss_grad(r, h, y)
        z = m.encode(r)
        p = m.respond(z, h[:, ::-1])
        self.assertAlmostEqual(loss, np.mean((p[:, -1]-y)**2))
        np.testing.assert_allclose(p[:, :-1], m.respond(z, h[:, :0:-1]))
        for net, grad in ((m.sender, a), (m.receiver, b)):
            for key in ("W1", "W2"):
                w = net.p[key]
                orig = w.copy()
                d = rng.normal(size=w.shape)
                w[:] = orig + d*1e-6
                plus = m.loss_grad(r,h,y)[0]
                w[:] = orig - d*1e-6
                minus = m.loss_grad(r,h,y)[0]
                w[:] = orig
                self.assertAlmostEqual((plus-minus)/2e-6, (grad[key]*d).sum(), places=5)

    def test_pack(self):
        obj = ResponseOperator().pack()
        self.assertEqual(obj, ResponseOperator.unpack(obj).pack())
        obj["matrices"][0][1][0] = 128
        with self.assertRaises(ValueError):
            ResponseOperator.unpack(obj)


if __name__ == "__main__":
    unittest.main()
