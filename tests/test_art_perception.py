import unittest
import numpy as np

from genesis import art_perception as eyes


class Perception(unittest.TestCase):
    def test_checkerboard_is_linear_gram_contrast(self):
        x=np.random.default_rng(105).normal(size=(70,9))
        for h in (1,3,16):
            actual=eyes.boundary(x,h)
            t=(np.arange(h)+.5)/(.5*h)
            w=np.exp(-.5*t*t)
            w/=w.sum()
            k=np.r_[-w[::-1],w]
            for i in range(h,len(x)-h+1):
                segment=x[i-h:i+h]
                self.assertAlmostEqual(actual[i],float(k@(segment@segment.T)@k/x.shape[1]))

    def test_non_divisible_grid_includes_last_row_and_column(self):
        x=np.full((2,21,27,3),16,np.uint8)
        x[1,-1,-1]=255
        z,_=eyes.vision(x)
        self.assertGreater(z[1,-1],z[0,-1])
        self.assertTrue(np.array_equal(z[0,-20:-1],z[1,-20:-1]))

    def test_stereo_antiphase_and_missing_data(self):
        x=np.sin(np.arange(12000)*.13)
        u=eyes.features(np.column_stack([x,-x]),48000,8)
        self.assertTrue((u[:,0]>.6).all())
        np.testing.assert_allclose(u[:,1],1)
        with self.assertRaises(eyes.InsufficientEvidence):
            eyes.features(np.zeros((48000,2)),48000,8)
        with self.assertRaises(eyes.InsufficientEvidence):
            eyes.vision(np.zeros((3,64,60,4),np.uint8))
        with self.assertRaises(eyes.InsufficientEvidence):
            eyes.describe(np.ones((48000,2)),np.ones((192,64,60,4),np.uint8))

    def test_reciprocal_prediction_excludes_neighbouring_target_seconds(self):
        rng=np.random.default_rng(644)
        x=rng.normal(size=(24,4))
        y=rng.normal(size=(24,7))
        a,b=eyes.reciprocal(x,y)
        y[7]+=100.
        changed,_=eyes.reciprocal(x,y)
        self.assertEqual(a[8],changed[8])
        self.assertNotEqual(a[7],changed[7])
        self.assertTrue(np.isfinite(b).all())

    def test_intent_inversion_order_control_and_abstention(self):
        r=np.random.default_rng(29)
        d={k:r.random(24) for k in ("levels","fall","movement","a_to_v","v_to_a","audio_peak",
                                    "v_boundary","a_boundary")}
        times=eyes.request(d)["times"]
        self.assertEqual(len(set(times)),64)
        self.assertEqual(times,sorted(times))
        checks=[dict(consistent=True) for _ in range(4)]
        picks=eyes.alternatives(d,checks,r.random((80,2)),dict(integrated_lufs=-21,true_peak_dbtp=-4))
        self.assertEqual(picks[1]["levels"],picks[2]["levels"])
        self.assertNotEqual(picks[1]["levels"],picks[3]["levels"])
        self.assertEqual(sorted(picks[1]["levels"]),sorted(picks[3]["levels"]))
        self.assertFalse(np.array_equal(picks[1]["levels"],eyes.voice(d,checks,intent="fracture")))
        checks[2]["consistent"]=False
        with self.assertRaises(eyes.InsufficientEvidence):
            eyes.voice(d,checks)

    def test_static_view_does_not_manufacture_an_edit(self):
        audio=np.column_stack([np.sin(np.arange(48000*8)*.6)]*2)
        same=np.full((64,24,32,4),160,np.uint8)
        with self.assertRaises(eyes.InsufficientEvidence):
            eyes.describe(audio,same)


if __name__=="__main__":
    unittest.main()
