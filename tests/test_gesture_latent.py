import unittest
from scripts.gesture_latent import parse,transfer,encode,np
from scripts.gesture_fork import branches


class Gesture(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("1 +1\n2 -0\n3 ??",True)[:4],"BCX!")
        self.assertEqual(parse("1 +1\n1 +0",True)[0],"!")
        with self.assertRaises(ValueError):
            transfer(np.ones(48),"X")

    def test_reversal_and_history(self):
        x = np.linspace(0,1,60)
        np.testing.assert_allclose(transfer(x,"D")[12:],1-x[:-12])
        np.testing.assert_allclose(transfer(x,"B")+transfer(x,"D"),1)
        np.testing.assert_allclose(transfer(x,"D")[:12],1)

    def test_symmetry(self):
        a = np.random.default_rng(0).normal(size=(30,96,2))
        np.testing.assert_allclose(encode(a),encode(a[:,::-1]+4))

    def test_secondary(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(size=90)
        b,_ = branches(rng.normal(size=(90,12)),x)
        np.testing.assert_allclose(x@b,0,atol=1e-10)
        self.assertTrue((abs(b)<=1).all())


if __name__=="__main__":
    unittest.main()
