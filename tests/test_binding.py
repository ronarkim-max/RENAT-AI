import unittest
import numpy as np
from scripts.binding_cross import coefficients
from scripts.binding_transfer import moments
from scripts.binding_choice import decide
from scripts.binding_decision import consistent


class Binding(unittest.TestCase):
    def test_null_and_inversion(self):
        m = np.array([[.2,.3],[.8,.4]])
        self.assertEqual(decide(m,"previous"),1)
        self.assertEqual(decide(m,"current"),0)
        self.assertIsNone(decide(m,None))
        self.assertIsNone(decide(np.ones((2,2)),"current"))
        self.assertIsNone(consistent([.2,-.1]))
        self.assertIsNone(consistent([1.,np.nan]))

    def test_projections(self):
        rng = np.random.default_rng(30)
        ref = rng.normal(size=(15,4000))
        y = .6*ref
        b = rng.uniform(-.3,.3,(9,1))
        y[6:] += b*ref[:-6]
        a,keep = coefficients(y,ref)
        self.assertTrue(keep.all())
        np.testing.assert_allclose(a,b[:,0])
        m,t = moments(ref,y)
        r,p,q = m.T
        est = (q-r*p)*t/(1-r*r)
        gain = (ref[6:]*y[6:]).sum()/(ref[6:]**2).sum()
        np.testing.assert_allclose(est*gain,a,atol=1e-12)
        np.testing.assert_allclose(moments(ref,.3*y)[0],m,atol=1e-12)

    def test_collinear(self):
        _,keep = coefficients(np.ones((14,4000)),np.ones((14,4000)))
        self.assertFalse(keep.any())


if __name__=="__main__":
    unittest.main()
