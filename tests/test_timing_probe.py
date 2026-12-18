import unittest
from scripts.timing_probe import np,init,pool,objective,forward,read,Q,GRID,gaussian


class TestTiming(unittest.TestCase):
    def test_grad(self):
        f = pool(7001,9,"same")
        rng = np.random.default_rng(2)
        for branch in (True,False):
            p = init(1,branch).p
            p["clock"] += .032
            p["policy"] += .02
            _,g = objective(p,f,"active")
            for k in p:
                u = rng.normal(size=p[k].shape)
                orig = p[k].copy()
                p[k][:] = orig+1e-7*u
                a = objective(p,f,"active")[0]
                p[k][:] = orig-1e-7*u
                b = objective(p,f,"active")[0]
                p[k][:] = orig
                self.assertAlmostEqual((a-b)/2e-7,(g[k]*u).sum(),places=5)

    def test_no_peek(self):
        p = init(3,True).p
        f = pool(7010,10,"osc")
        trace = forward(p,f)
        unknown = np.ones_like(f,dtype=bool)
        for v in trace:
            i = (128*v[2]).astype(int)
            unknown[np.arange(len(i)),i] = False
            unknown[np.arange(len(i)),i+1] = False
        f[unknown] = np.nan
        np.testing.assert_allclose(forward(p,f)[-1][-1],trace[-1][-1],equal_nan=False)

    def test_gaussian(self):
        train = pool(7030,90,"same")
        mu,cov = train.mean(0),np.cov(train.T)
        t = np.array([[.19,.33,.94]])
        y = np.array([[.2,.3,.1]])
        a = np.stack([np.interp(t[0],GRID,v) for v in train])
        c = np.cov(np.hstack((a,train[:,Q])).T)
        oracle = mu[Q]+c[3:,:3]@np.linalg.solve(c[:3,:3]+1e-5*np.eye(3),y[0]-a.mean(0))
        np.testing.assert_allclose(gaussian(mu,cov,t,y)[0],oracle)


if __name__=="__main__":
    unittest.main()
