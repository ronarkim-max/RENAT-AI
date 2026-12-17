import unittest
from scripts.active_lag import np, N, ROWS, products, infer, effect, RULERS


class Identification(unittest.TestCase):
    def test_nonidentifiable(self):
        lag = ROWS%8
        x = RULERS[ROWS%56]
        g = np.ones(N)
        np.testing.assert_allclose(effect(x,lag,g,"sat"),effect(x,lag,g,"product"))
        self.assertGreater(np.linalg.norm(effect(x*.5,lag,g,"sat")-effect(x*.5,lag,g,"product")),1)

    def test_pair_budget(self):
        lag = ROWS%8
        log = []
        def obs(x):
            log.append(x)
            return products(x)[ROWS,lag]
        j,a = infer(np.zeros((N,8)),obs)
        self.assertEqual(len(log),2)
        np.testing.assert_array_equal(sum(x.sum(1) for x in log),np.full(N,4))
        np.testing.assert_array_equal(a,lag<2)
        np.testing.assert_array_equal(j,np.minimum(lag,2))

    def test_oracle_score(self):
        lag = ROWS%8
        x = ROWS%56
        j,a = infer(np.eye(8)[lag],lambda v: -products(v)[ROWS,lag],x)
        np.testing.assert_array_equal(j,lag)
        np.testing.assert_array_equal(a,-products(RULERS[x])[ROWS,lag].max(1))


if __name__ == "__main__":
    unittest.main()
