"""Small CPU checks for the projected gradients and predictive curvature."""
import unittest
import numpy as np
import torch

from theo_cl.vision import History, Network, patch_rows, sensitivities, subspace


class Checks(unittest.TestCase):
    def test_activation_energy_and_soft_weights(self):
        # Compare the implementation with an explicit SVD of the projected samples.
        rng = np.random.default_rng(201)
        hard = soft = (None, None)
        for t, rows in enumerate((rng.normal(size=(30,16)),rng.normal(size=(7,16)))):
            threshold = .8+.003*t
            old, weights = soft
            hard, free = subspace(rows,hard,threshold,False)
            soft, scaled = subspace(rows,soft,threshold,True)
            U, imp = soft
            np.testing.assert_allclose(free @ U,0,atol=1e-10)
            np.testing.assert_allclose(free @ free,free,atol=1e-10)
            np.testing.assert_allclose(scaled @ U, U*(1-imp), atol=1e-10)
            if t:
                proj = old @ (old.T @ rows.T)
                A,S,_ = np.linalg.svd(proj,full_matrices=False)
                strength = np.sqrt((old.T @ A)**2 @ S**2)
                new = np.linalg.svd(rows.T-proj,compute_uv=False)
                strength = np.r_[strength,new[:U.shape[1]-len(weights)]]
                target = 11*strength/(10*strength+max(strength))
                target[:len(weights)] = np.minimum(1.,target[:len(weights)]+weights)
                np.testing.assert_allclose(imp,target,atol=1e-10)
                self.assertLessEqual(np.linalg.norm(rows @ free)**2,(1-threshold)*np.linalg.norm(rows)**2+1e-9)

    def test_class_contraction(self):
        # Compare conv position sums and the dense factor to explicit per-sample Jacobians.
        torch.manual_seed(3)
        z = torch.randn(4,3,2,2,dtype=torch.double,requires_grad=True)
        W = torch.randn(10,3,dtype=torch.double)
        h = z.relu().mean((2,3))
        logits = h @ W.T
        R,B = sensitivities(logits,[(None,z),(None,h)])
        P = logits.detach().softmax(-1)
        K = torch.diag_embed(P)-P[:,:,None]*P[:,None,:]
        Q = W.T @ K @ W
        gates = (z.detach()>0).double().flatten(2)/4
        ref = (Q*(gates @ gates.transpose(1,2))).mean(0)
        torch.testing.assert_close(B,Q.mean(0))
        torch.testing.assert_close(R,ref)

    def test_convolution_and_quadratic(self):
        torch.manual_seed(3)
        x = torch.randn(5,3,32,32)
        net = Network().eval()
        weights = net.weights()
        self.assertEqual(sum(w.numel() for w in weights),6499328)
        self.assertEqual(net(x,0).shape,(5,10))
        torch.testing.assert_close(patch_rows(x,0) @ weights[0].flatten(1).T,
                                   net.body[0](x).movedim(1,-1).flatten(0,2),rtol=1e-5,atol=1e-6)
        # On a small model, the factorized operator equals an explicit Kronecker product.
        class Tiny:
            def layers(self,v):
                return [v.reshape(2,3)]
        hist = History("turn")
        A,B = torch.randn(4,2), torch.randn(5,3)
        R,S = A.T @ A, B.T @ B
        anchor,d,v = torch.randn(3,6)
        hist.records = [(anchor,[(R,S)])]
        matrix = torch.kron(R,S).double()
        torch.testing.assert_close(hist.gradient(Tiny(),d,False),matrix @ d.double(),rtol=1e-5,atol=1e-5)
        q = lambda y: .5*(y-anchor).double() @ matrix @ (y-anchor).double()
        diff = (hist.gradient(Tiny(),v,True)+.5*hist.gradient(Tiny(),d,False)) @ d.double()
        torch.testing.assert_close(diff,q(v+d)-q(v),rtol=1e-5,atol=1e-5)


if __name__=="__main__":
    unittest.main()
