import unittest
from scripts.blind_transfer import np,probes,estimates,extend,corpus,measure,fit,assets
from scripts.motion_select import OnDemand
from scripts.output_check import inputs,costs,invent
from scripts.output_route import choose_stride


class Transfer(unittest.TestCase):
    def test_unidentifiable(self):
        x = probes()[:,:2]
        alternative = lambda v:-v+2*np.maximum(v-6,0)
        np.testing.assert_array_equal(-x,alternative(x))
        self.assertGreater(alternative(np.array([14.]))[0],0)

    def test_axis_cache(self):
        calls = []
        def sample(i,x):
            calls.append(i)
            return -x[:,:2]*[.7,1.8]
        c = OnDemand(2,sample)
        v = np.array([[2.,0.,0.],[0.,.5,.1]])
        for _ in range(2):
            np.testing.assert_allclose(c(lambda x:-x[:,:2]*[.7,1.8],v),-v[:,:2]*[.7,1.8])
        self.assertEqual(calls,[0])

    def test_no_metadata(self):
        rng = np.random.default_rng(212)
        x = rng.uniform(-1,1,(24,3))
        y = -x[:,:2]*[.7,1.8]
        for rate in estimates(x,y,-probes()[:,:2]*[.7,1.8]).values():
            np.testing.assert_allclose(rate,[[.7,1.8]])
        g,p = assets()
        for k in ("poly","mix","scipy"):
            model = fit(k,x,y,g,p)
            np.testing.assert_allclose(model(x[:1]),extend(model,rate)(x[:1]))

    def test_output(self):
        u,goal = inputs(False)
        for law in corpus(10503,5):
            expected = np.array([np.sqrt(np.mean((invent.simulate(law,v)[:,None]-goal)**2,axis=0))
                                 for v in u[:2]])
            np.testing.assert_allclose(costs(law,u[:2],goal,1),expected,atol=1e-10)
        self.assertEqual(choose_stride(inputs(True)[0]),1)
        self.assertEqual(choose_stride(u),4)


if __name__=="__main__":
    unittest.main()
