"""Brute-force checks of the shim: (1) every query's window contains itself and k distinct same-dilation-group keys;
(2) interior bias index == centre + relative offset / d; (3) 1-D/2-D tensor ops equal explicit loops."""
import sys, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from natten.functional import _ws, _pb, natten1dqkrpb, natten1dav, natten2dqkrpb, natten2dav
ok = 0
for L in (5, 9, 17, 40, 101):
    for k in (3, 5, 7):
        for d in (1, 2, 3, 4, 8):
            if L < k * d:
                continue
            for i in range(L):
                w = [_ws(i, L, k, d) + j * d for j in range(k)]
                assert i in w and len(set(w)) == k and all(0 <= x < L and x % d == i % d for x in w), (L, k, d, i, w)
                for j, x in enumerate(w):
                    assert _pb(i, L, k, d) + j == (k - 1) + (x - i) // d, (L, k, d, i, j)  # bias = relative position
                ok += 1
torch.manual_seed(0); B, H, L, D, k, d = 2, 3, 23, 4, 5, 2
q, kk, v = torch.randn(B, H, L, D), torch.randn(B, H, L, D), torch.randn(B, H, L, D); rpb = torch.randn(H, 2 * k - 1)
a = natten1dqkrpb(q, kk, rpb, k, d); o = natten1dav(a.softmax(-1), v, k, d)
for i in range(L):
    w = [_ws(i, L, k, d) + j * d for j in range(k)]
    ref = torch.stack([(q[:, :, i] * kk[:, :, x]).sum(-1) + rpb[:, k - 1 + (x - i) // d] for x in w], -1)
    assert torch.allclose(a[:, :, i], ref, atol=1e-5)
    assert torch.allclose(o[:, :, i], (a[:, :, i].softmax(-1).unsqueeze(-1) * v[:, :, w]).sum(2), atol=1e-5)
X, Y, k2 = 9, 11, 3; q2, k2_, v2 = torch.randn(1, 2, X, Y, D), torch.randn(1, 2, X, Y, D), torch.randn(1, 2, X, Y, D); r2 = torch.randn(2, 5, 5)
a2 = natten2dqkrpb(q2, k2_, r2, k2, 1); o2 = natten2dav(a2.softmax(-1), v2, k2, 1)
for x in range(X):
    for y in range(Y):
        wx = [_ws(x, X, k2, 1) + j for j in range(k2)]; wy = [_ws(y, Y, k2, 1) + j for j in range(k2)]
        ref = torch.stack([(q2[:, :, x, y] * k2_[:, :, i, j]).sum(-1) + r2[:, k2 - 1 + i - x, k2 - 1 + j - y] for i in wx for j in wy], -1)
        assert torch.allclose(a2[:, :, x, y], ref, atol=1e-5)
        p = a2[:, :, x, y].softmax(-1); vv = torch.stack([v2[:, :, i, j] for i in wx for j in wy], 2)
        assert torch.allclose(o2[:, :, x, y], (p.unsqueeze(-1) * vv).sum(2), atol=1e-5)
print("natten shim checks passed:", ok, "window cases + 1d/2d tensor equivalence")
