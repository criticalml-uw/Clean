import torch


def nystrom(matmul, dim, rank, device, dtype, oversample=0, probe=None, seed=None, power_iters=1,
            u_prev=None):
    k = min(rank + max(oversample, 0), dim)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        probe = None
    if probe is None:
        Omega = torch.randn(dim, k, device=device, dtype=dtype, generator=generator)
    else:
        p_cols = min(probe.shape[1], k)
        rest = k - p_cols
        Omega = probe[:, :p_cols].to(device=device, dtype=dtype)
        if rest > 0:
            Omega = torch.cat(
                [Omega, torch.randn(dim, rest, device=device, dtype=dtype, generator=generator)], dim=1)
    Omega = torch.linalg.qr(Omega, mode="reduced")[0]

    for _ in range(max(power_iters, 0)):
        Y = matmul(Omega)
        Omega = torch.linalg.qr(Y, mode="reduced")[0]

    Y = matmul(Omega).to(torch.float64)
    Omega64 = Omega.to(torch.float64)

    normY = torch.linalg.matrix_norm(Y, ord=2)
    if not torch.isfinite(normY) or normY == 0:
        return Omega[:, :rank].contiguous(), torch.zeros(rank, device=device, dtype=dtype)
    ulp = torch.nextafter(normY, torch.tensor(float("inf"), dtype=torch.float64, device=device)) - normY
    nu = torch.clamp(ulp, min=(dim ** 0.5) * torch.finfo(torch.float64).eps * normY)

    Y_nu = Y + nu * Omega64
    B = Omega64.T @ Y_nu
    B = (B + B.T) / 2

    C, info = torch.linalg.cholesky_ex(B)
    if int(info) == 0:
        Z = torch.linalg.solve_triangular(C, Y_nu.T, upper=False).T
    else:
        w, W = torch.linalg.eigh(B)
        beta = w.min().abs()
        s = w + beta
        keep = s > k * torch.finfo(torch.float64).eps * s.max()
        Z = (Y_nu @ W) * torch.where(keep, s.rsqrt(), torch.zeros_like(s))
        nu = nu + beta

    U, Sigma, _ = torch.linalg.svd(Z, full_matrices=False)
    Lam = torch.clamp(Sigma ** 2 - nu, min=0.0)
    U, Lam = U[:, :rank], Lam[:rank]
    if u_prev is not None:
        dots = (U * u_prev[:, :U.shape[1]].to(U)).sum(0)
        U = U * torch.where(dots < 0, -1.0, 1.0).to(U)
    return U.to(dtype).contiguous(), Lam.to(dtype).contiguous()
