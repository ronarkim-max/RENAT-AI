import unittest
from scripts.contact_design import np,A,BANK,force,L,information,draw,episode
from scripts.contact_open import compare


class Contact(unittest.TestCase):
    def test_twins(self):
        np.testing.assert_allclose(force(BANK[:30],A[[2,10]],"base"),
                                   force(BANK[30:],A[[2,10]],"base"),atol=1e-14)
        self.assertGreater(abs(force(BANK[:30],A,"base")-force(BANK[30:],A,"base")).max(),1)
        np.testing.assert_allclose((A*A).sum(1),1)

    def test_information(self):
        w = np.full((1,60),1/60)
        direct = (L*np.log(L/L.mean(0))).sum(-1).mean(0)
        np.testing.assert_allclose(information(w)[0],direct)
        np.testing.assert_allclose(L.sum(2),1)
        np.testing.assert_allclose(information(np.eye(60)),0,atol=1e-12)

    def test_no_label_and_replay(self):
        theta,obs = draw(4901,128,"base")
        h,w,tape,_,_,_ = episode((theta,obs),"bayes")
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_array_equal(episode((theta[::-1],obs),"bayes")[2],tape)
        np.testing.assert_allclose(h[:,:2],.08*tape[:,:2,1])
        result = compare((theta,obs),"base",False,True)
        for example in result["examples"]:
            np.testing.assert_array_equal(tape[example["index"]],example["probe"])


if __name__=="__main__":
    unittest.main()
