import unittest
from scripts.visual_cues import np,choose
from scripts.visual_path import latency
from scripts.visual_correspondence import match,review


class Cues(unittest.TestCase):
    def test_direction(self):
        a = np.zeros(90)
        a[[12,41,75]]=1
        b = np.roll(a,5)
        self.assertEqual(match(a,b),[[12,17],[41,46],[75,80]])
        self.assertEqual(match(a,a),[])
        self.assertEqual(match(b,a),[[17,12],[46,41],[80,75]])

    def test_mixed(self):
        a,b = np.zeros((2,100))
        a[[12,41,65,90]]=1
        b[[17,46,60,85]]=1
        self.assertEqual(match(a,b),[])

    def test_delay(self):
        graph = ("clock frame=24\npulseSize -> lag.in\nlag -> breathe.a\n"
                 "breathe -> eye.scale\nlag = delay(delay_s=0.333333333333, max_delay_s=1, mix=1, feedback=0)")
        self.assertEqual(latency(graph),8)
        with self.assertRaises(ValueError):
            latency(graph.replace("feedback=0","feedback=1"))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            choose(np.full(50,np.nan))
        a = np.zeros((16,4,4,3))
        self.assertEqual(review(a,a),("check identity",[]))


if __name__=="__main__":
    unittest.main()
