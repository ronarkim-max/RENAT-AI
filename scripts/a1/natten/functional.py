import torch


def _ws(i, L, k, d):
    ns = k // 2
    if d <= 1:
        return max(i - ns, 0) + (i + ns >= L) * (L - i - ns - 1)
    if i - ns * d < 0:
        return i % d
    if i + ns * d >= L:
        imodd = i % d; a = (L // d) * d; b = L - a
        return L - b + imodd - 2 * ns * d if imodd < b else a + imodd - k * d
    return i - ns * d


def _pb(i, L, k, d):
    ns = k // 2
    if d <= 1:
        return ns + (i < ns) * (ns - i) + (i + ns >= L) * (L - i - 1 - ns)
    if i - ns * d < 0:
        return k - 1 - (i // d)
    if i + ns * d >= L:
        return (L - i - 1) // d
    return ns


_cache = {}


def _idx(L, k, d, device):
    key = (L, k, d, str(device))
    if key not in _cache:
        nb = torch.tensor([[_ws(i, L, k, d) + j * d for j in range(k)] for i in range(L)], device=device)
        pb = torch.tensor([[_pb(i, L, k, d) + j for j in range(k)] for i in range(L)], device=device)
        assert int(nb.min()) >= 0 and int(nb.max()) < L, (L, k, d)
        _cache[key] = (nb, pb)
    return _cache[key]


def natten1dqkrpb(q, k, rpb, kernel_size, dilation):
    """q, k: [B, H, L, D]; rpb: [H, 2k-1] -> [B, H, L, k]"""
    L = q.shape[2]; nb, pb = _idx(L, kernel_size, dilation, q.device)
    kn = k[:, :, nb]                                   # [B, H, L, k, D]
    a = (q.unsqueeze(3) * kn).sum(-1)
    return a + rpb[:, pb].unsqueeze(0) if rpb is not None else a


def natten1dav(attn, v, kernel_size, dilation):
    L = v.shape[2]; nb, _ = _idx(L, kernel_size, dilation, v.device)
    return (attn.unsqueeze(-1) * v[:, :, nb]).sum(3)


def natten2dqkrpb(q, k, rpb, kernel_size, dilation):
    """q, k: [B, H, X, Y, D]; rpb: [H, 2k-1, 2k-1] -> [B, H, X, Y, k*k]"""
    X, Y = q.shape[2], q.shape[3]; nx, px = _idx(X, kernel_size, dilation, q.device); ny, py = _idx(Y, kernel_size, dilation, q.device)
    kn = k[:, :, nx][:, :, :, :, ny]                   # [B, H, X, kx, Y, ky, D]
    a = torch.einsum("bhxyd,bhxiyjd->bhxyij", q, kn)
    if rpb is not None:
        a = a + rpb[:, px][:, :, :, py].permute(0, 1, 3, 2, 4).unsqueeze(0)   # [H, X, kx, Y, ky] -> [H, X, Y, kx, ky]
    return a.reshape(*a.shape[:4], -1)


def natten2dav(attn, v, kernel_size, dilation):
    X, Y = v.shape[2], v.shape[3]; nx, _ = _idx(X, kernel_size, dilation, v.device); ny, _ = _idx(Y, kernel_size, dilation, v.device)
    vn = v[:, :, nx][:, :, :, :, ny]                   # [B, H, X, kx, Y, ky, D]
    a = attn.reshape(*attn.shape[:4], kernel_size, kernel_size)
    return torch.einsum("bhxyij,bhxiyjd->bhxyd", a, vn)
