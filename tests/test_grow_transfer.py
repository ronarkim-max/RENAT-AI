import unittest
from genesis import invent
from scripts.grow_transfer import np,grow,features,select,baseline,S
from scripts.grow_rollout import suite,rollout,step
from scripts.grow_guard import metadata,guarded


class Check(unittest.TestCase):
    def test_reference(self):
        laws = suite()[:3]
        u = np.random.default_rng(8842).uniform(-1,1,600)
        states,failed = rollout(lambda x:step(laws,x),u,len(laws))
        self.assertFalse(failed.any())
        for j,law in enumerate(laws):
            for i in range(2):
                ref = invent.simulate(dict(law,out=("var",i)),u)
                np.testing.assert_allclose(states[:,j,i],ref,rtol=1e-10,atol=1e-10)

    def test_bound(self):
        laws = suite()
        a,c = metadata(laws)
        for sign in (-1,1):
            states,bad = rollout(guarded(lambda x:sign*1e10,a,c),np.ones(600),len(laws))
            self.assertFalse(bad.any())
            self.assertTrue((abs(states)<=np.maximum([.1,.11],a/c)+1e-10).all())

    def test_frozen_prefix(self):
        rng = np.random.default_rng(90)
        x = rng.normal(size=(90,3))
        g = grow(x,np.sin(x),[],rng,True)
        z = features(x,g)
        grow(x,np.abs(x),g,rng,True)
        np.testing.assert_array_equal(z,features(x,g)[:,:z.shape[1]])
        self.assertTrue(all(-1<=p<i for i,(p,_) in enumerate(g)))

    def test_no_query_adaptation(self):
        rng = np.random.default_rng(901)
        x = rng.normal(size=(100,3))
        y = rng.normal(size=(S,7))
        p,t = select(baseline(x),y)
        x[S+1:] *= 30
        q,u = select(baseline(x),y)
        self.assertEqual(t,u)
        np.testing.assert_allclose(p[0],q[0])


if __name__=="__main__":
    unittest.main()
