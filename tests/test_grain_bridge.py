import unittest
from scripts.grain_bridge import np,loss,TinyNet,metric
from scripts.grain_relay import relay
from scripts.grain_check import unpack,pack


class Bridge(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(55)
        a,b = [TinyNet(0,6,24,i,dim=16) for i in (0,1)]
        x,y = rng.normal(size=(2,10,16))
        _,ga,gb = loss(a,b,x,y)
        for net,g in ((a,ga),(b,gb)):
            for key in net.p:
                w = net.p[key]
                original = w.copy()
                direction = rng.normal(size=w.shape)
                w[:] = original+1e-6*direction
                plus = loss(a,b,x,y)[0]
                w[:] = original-1e-6*direction
                minus = loss(a,b,x,y)[0]
                w[:] = original
                self.assertAlmostEqual((plus-minus)/2e-6,(direction*g[key]).sum(),places=5)

    def test_no_labels(self):
        x,y = np.random.default_rng(8).normal(size=(2,40,6))
        a,w = relay(x,y,16)
        y[16:] = np.nan
        b,z = relay(x,y,16)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(w,z)

    def test_ties(self):
        x = np.ones((24,6))
        self.assertEqual(metric(x,x)["hit"],0)
        self.assertEqual(metric(x,x)["median"],24)

    def test_roundtrip(self):
        w = TinyNet(0,6,24,3,dim=16).p
        obj = pack(dict(runs=[dict(source="hand",weights=[w,w])]))
        for net in unpack(obj)[0]:
            for k,v in w.items():
                self.assertLessEqual(np.max(abs(net.p[k]-v)),np.max(abs(v))/254+1e-12)


if __name__=="__main__":
    unittest.main()
