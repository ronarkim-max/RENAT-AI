import unittest

import numpy as np

from genesis import response
from scripts import response_replay as protocol, response_score as score, response_inverse as inv


class ResponseTransfer(unittest.TestCase):
    def test_gradient_through_system_solver(self):
        rng = np.random.default_rng(28)
        x,y = rng.random((5,19,2)),rng.normal(size=(5,19,3))
        model = response.Response(72)
        loss,grad = model.loss_grad(x,y,8)
        self.assertTrue(np.isfinite(loss))
        for k,w in model.basis.p.items():
            saved = w.copy()
            d = rng.normal(size=w.shape)
            eps = 2e-6
            w[:] = saved+eps*d
            right = model.loss_grad(x,y,8)[0]
            w[:] = saved-eps*d
            left = model.loss_grad(x,y,8)[0]
            w[:] = saved
            self.assertAlmostEqual((right-left)/(2*eps),np.sum(grad[k]*d),places=5)

    def test_adapts_without_changing_weights_or_using_names(self):
        rng = np.random.default_rng(51)
        x,y,q = rng.random((8,2)),rng.normal(size=(8,3)),rng.random((13,2))
        m = response.Response(17)
        params = m.basis.param_hash()
        values = m.predict(x,y,q)
        for ids in (np.arange(8)[::-1],rng.permutation(8)):
            np.testing.assert_allclose(m.predict(x[ids],y[ids],q),values,atol=1e-11)
        np.testing.assert_allclose(m.predict(x,3*y[:,::-1]+1,q),3*values[:,::-1]+1,atol=1e-11)
        self.assertEqual(params,m.basis.param_hash())
        with self.assertRaises(ValueError):
            m.predict(x,y,q+2)
        with self.assertRaises(ValueError):
            m.predict(x,y[:-1],q)

    def test_observation_budget_and_new_coordinates(self):
        bank = {seed:response.Response(seed) for seed in protocol.SEEDS}
        calls = []
        data = np.random.default_rng(51).normal(size=(36,3))
        def reveal(ids):
            calls.append(tuple(ids))
            return data[ids]
        for method in ("fixed","active","random-0","random-8"):
            calls.clear()
            path = list(protocol.trajectory(reveal,bank,method))
            self.assertEqual([len(c) for c in calls],[4,8,12])
            self.assertEqual([list(c) for c in calls],[p["ids"] for p in path])
            self.assertEqual(len(set(calls[-1])),12)
            for i in range(0,12,4):
                uv = protocol.POOL[list(calls[-1][i:i+4])]
                self.assertEqual(len(set(uv[:,0])),2)
                self.assertEqual(len(set(uv[:,1])),2)
        for k in (0,1):
            self.assertFalse(set(protocol.POOL[:,k]) & set(protocol.CHECK[:,k]))

    def test_hidden_change_cannot_affect_queries(self):
        bank = {17:response.Response(17)}
        data = np.random.default_rng(79).normal(size=(36,3))
        a = list(protocol.trajectory(lambda ids:data[ids],bank,"active"))
        unused = np.setdiff1d(np.arange(36),a[-1]["ids"])
        data[unused] += 30
        b = list(protocol.trajectory(lambda ids:data[ids],bank,"active"))
        self.assertEqual(a,b)

    def test_known_bilinear_and_fixed_units(self):
        x,q = protocol.POOL[list(protocol.FIRST)], protocol.CHECK
        def f(u):
            a,b = u.T
            return np.stack([a+b,a*b,3*a-2*b+1],axis=1)
        np.testing.assert_allclose(response.baseline("bilinear",x,f(x),q),f(q),atol=1e-12)
        for family in ("beat","form"):
            np.testing.assert_allclose(score.error(f(q)+score.units(family),f(q),family),1.)

    def test_inverse_budget_and_threshold(self):
        x = protocol.POOL[list(protocol.FIRST+protocol.FIXED[0])]
        obs = [dict(uv=uv.tolist(),measured=[-18+2*uv[0],.5+.15*uv[1],0]) for uv in x]
        net = {i:response.Response(i) for i in protocol.SEEDS}
        y = np.array([-17,.575])
        guesses = inv.propose(obs,y,net)
        for result in guesses.values():
            self.assertNotIn(result["uv"],x.tolist())
        self.assertLess(guesses["quadratic"]["predicted_cost"],1)
        with self.assertRaises(ValueError):
            inv.propose(obs[:7],y,net)
        self.assertGreater(inv.distance(y+np.array([.501,0]),y),1)


if __name__ == "__main__":
    unittest.main()
