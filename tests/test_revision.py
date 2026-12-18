import unittest
from scripts.revision import np,world,begin,indicators,update,L,INITIAL,proposal,TinyNet
from scripts.revision_route import route
from scripts.revision_check import grow


class Revision(unittest.TestCase):
    def test_evidence(self):
        _,b = world(8010,64,"dual")
        likelihood = np.prod([L[:,j,b[:,j]].T for j in INITIAL],axis=0)
        np.testing.assert_allclose(indicators(begin(b))[:,0],-np.log(likelihood.mean(1)))

    def test_masking(self):
        _,b = world(8011,64,"rotated")
        c = b.copy()
        c[:,1::2] = 16-c[:,1::2]
        for cut in (-1.,10.,1e6):
            np.testing.assert_allclose(route(b,cut)[0],route(c,cut,False)[0])
        _,m,y,_ = begin(b)
        net = TinyNet(1,48,64,3,dim=32)
        np.testing.assert_allclose(proposal(net,m,y),np.maximum(0,net.forward(np.column_stack((y,m)))[1][:,1:]))

    def test_terms(self):
        from scripts.revision import Z
        _,b = world(8012,64,"box")
        _,m,y,_ = begin(b)
        f,count,terms = grow(m,y,None)
        atoms = np.exp(4*(terms[:,:,:2]@Z.T-1))
        np.testing.assert_allclose(f,np.maximum(0,(atoms*terms[:,:,2:]).sum(1)),atol=1e-12)
        self.assertLessEqual(count.max(),8)


if __name__=="__main__":
    unittest.main()
