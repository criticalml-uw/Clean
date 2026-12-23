from itertools import chain

import torch


class Clean(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.95, 0.95),
        shampoo_beta=-1,
        eps=1e-6,
        limiter_gamma=1.05,
        weight_decay=0.01,
        precondition_frequency=10,
        warm_start=True,
        rank=128,
        rank_l=None,
        rank_r=None,
        oversample=8,
        power_iters=1,
        seed_interval=0,
        scale=1.0,
        max_precond_dim=10000,
        merge_dims=False,
        normalize_grads=False,
        data_format="channels_first",
        correct_bias=True,
        compensation="off",
        comp_gamma=1.01,
        p_like_main=False,
        main_like_p=False,
        full_p=False,
        exact_transport=False,
        reproject=False,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "limiter_gamma": limiter_gamma,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "warm_start": warm_start,
            "rank": rank,
            "rank_l": rank_l,
            "rank_r": rank_r,
            "oversample": oversample,
            "power_iters": power_iters,
            "seed_interval": seed_interval,
            "scale": scale,
            "max_precond_dim": max_precond_dim,
            "merge_dims": merge_dims,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
            "compensation": compensation,
            "comp_gamma": comp_gamma,
            "p_like_main": p_like_main,
            "main_like_p": main_like_p,
            "full_p": full_p,
            "exact_transport": exact_transport,
            "reproject": reproject,
        }
        super().__init__(params, defaults)
        self._data_format = data_format
        self._param_seed = 0
        for group in self.param_groups:
            self._validate(group)

    @staticmethod
    def _validate(g):
        modes = ("off", "thin", "ambient", "auto")
        if g["compensation"] not in modes:
            raise ValueError(f"compensation must be one of {modes}, got {g['compensation']!r}")

        violations = {
            "exact_transport requires compensation='thin'":
                g["exact_transport"] and g["compensation"] != "thin",
            "reproject requires full_p":
                g["reproject"] and not g["full_p"],
            "main_like_p cannot be combined with p_like_main":
                g["main_like_p"] and g["p_like_main"],
            "full_p cannot be combined with main_like_p":
                g["full_p"] and g["main_like_p"],
        }
        for message, violated in violations.items():
            if violated:
                raise ValueError(message)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for key, value in self.defaults.items():
                group.setdefault(key, value)

        saved_ids = chain.from_iterable(g["params"] for g in state_dict["param_groups"])
        params = chain.from_iterable(g["params"] for g in self.param_groups)
        for saved_id, p in zip(saved_ids, params):
            for key, value in state_dict["state"].get(saved_id, {}).items():
                if torch.is_tensor(value):
                    value = self.state[p][key].to(value.dtype)
                self.state[p][key] = value

    @staticmethod
    def merge_dims(grad, max_precond_dim):
        new_shape, curr_shape = [], 1
        for dim in grad.shape:
            if curr_shape * dim <= max_precond_dim:
                curr_shape *= dim
            elif curr_shape > 1:
                new_shape.append(curr_shape)
                curr_shape = dim
            else:
                new_shape.append(dim)
        if curr_shape > 1 or not new_shape:
            new_shape.append(curr_shape)
        return grad.reshape(new_shape)

    def _matrixize(self, grad, group):
        if grad.dim() > 2 and group["merge_dims"]:
            assert self._data_format == "channels_first"
            grad = self.merge_dims(grad, group["max_precond_dim"])
        if grad.dim() != 2 or max(grad.shape) > group["max_precond_dim"]:
            return None
        return grad

    def _init_state(self, state, group, mat):
        def zeros(*shape):
            return torch.zeros(shape, device=mat.device, dtype=torch.float32)

        m, n = mat.shape
        r1 = min(group["rank_l"] or group["rank"], m)
        r2 = min(group["rank_r"] or group["rank"], n)
        state["U_L"], state["Lam_L"] = zeros(m, r1), zeros(r1)
        state["U_R"], state["Lam_R"] = zeros(n, r2), zeros(r2)
        state["exp_avg"], state["exp_avg_sq"] = zeros(r1, r2), zeros(r1, r2)
        state["seed_base"] = self._param_seed
        self._param_seed += 2

        mode, full_p = group["compensation"], group["full_p"]
        if mode == "off":
            return
        if mode == "auto":
            mode = "thin" if m * r2 + r1 * n < m * n else "ambient"
        state["comp_mode"] = mode
        state["p_A"] = zeros(m, r2) if full_p else zeros(r2)
        state["p_B"] = zeros(r1, n) if full_p else zeros(r1)
        state["p_C"] = zeros()
        if mode == "ambient":
            state["M_amb"] = zeros(m, n)
        else:
            state["M_A"], state["M_B"] = zeros(m, r2), zeros(r1, n)

    @staticmethod
    def _nystrom(U, Lam, A, beta, oversample, power_iters, warm_start, seed):
        def matmul(X):
            return beta * (U @ (Lam.unsqueeze(1) * (U.T @ X))) + (1.0 - beta) * (A @ (A.T @ X))

        dim, rank = U.shape
        k = min(rank + max(oversample, 0), dim)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=A.device)
            generator.manual_seed(seed)
        Omega = torch.randn(dim, k - rank if warm_start else k, device=A.device, dtype=A.dtype,
                            generator=generator)
        if warm_start:
            Omega = torch.cat([U, Omega], dim=1)
        Omega = torch.linalg.qr(Omega)[0]
        for _ in range(power_iters):
            Omega = torch.linalg.qr(matmul(Omega))[0]
        Y, Omega64 = matmul(Omega).double(), Omega.double()

        norm = torch.linalg.matrix_norm(Y, ord=2)
        if not torch.isfinite(norm) or norm == 0:
            return Omega[:, :rank].contiguous(), torch.zeros_like(Lam)
        eps = torch.finfo(torch.float64).eps
        ulp = torch.nextafter(norm, torch.full_like(norm, float("inf"))) - norm
        nu = torch.clamp(ulp, min=(dim ** 0.5) * eps * norm)
        Y_nu = Y + nu * Omega64
        B = Omega64.T @ Y_nu
        B = (B + B.T) / 2

        L, info = torch.linalg.cholesky_ex(B)
        if int(info) == 0:
            Z = torch.linalg.solve_triangular(L, Y_nu.T, upper=False).T
        else:
            w, W = torch.linalg.eigh(B)
            shift = w.min().abs()
            s = w + shift
            keep = s > k * eps * s.max()
            Z = (Y_nu @ W) * torch.where(keep, s.rsqrt(), torch.zeros_like(s))
            nu = nu + shift

        U_new, sigma, _ = torch.linalg.svd(Z, full_matrices=False)
        U_new = U_new[:, :rank]
        Lam_new = torch.clamp(sigma ** 2 - nu, min=0.0)[:rank]
        dots = (U_new * U.to(U_new)).sum(0)
        U_new = U_new * torch.where(dots < 0, -1.0, 1.0).to(U_new)
        return U_new.to(A.dtype).contiguous(), Lam_new.to(A.dtype).contiguous()

    def _refresh_subspace(self, state, mat, beta, oversample, warm_start=True, seed_interval=0,
                          power_iters=1):
        G, first = mat.float(), state["step"] == 1
        old_U_L, old_U_R = state["U_L"], state["U_R"]
        seed_L = seed_R = None
        if seed_interval > 0:
            seed_L = (((state["step"] - 1) // seed_interval) << 20) + state["seed_base"]
            seed_R = seed_L + 1

        sketch = dict(beta=beta, oversample=oversample, power_iters=power_iters,
                      warm_start=warm_start and not first and seed_interval <= 0)
        state["U_L"], state["Lam_L"] = self._nystrom(
            old_U_L, state["Lam_L"], G, seed=seed_L, **sketch)
        state["U_R"], state["Lam_R"] = self._nystrom(
            old_U_R, state["Lam_R"], G.T, seed=seed_R, **sketch)
        if not first:
            self._transport(state, old_U_L, old_U_R)

    def _transport(self, state, old_U_L, old_U_R):
        U_L, U_R, old_M = state["U_L"], state["U_R"], state["exp_avg"]
        R_L = U_L.T @ old_U_L
        state["exp_avg"] = R_L @ old_M @ (U_R.T @ old_U_R).T
        if "p_A" not in state:
            return

        R_R = old_U_R.T @ U_R
        if self.defaults["exact_transport"]:
            M_A, M_B = state["M_A"], state["M_B"]
            X = old_U_L @ (old_M @ R_R + M_B @ U_R) + M_A @ R_R
            Y = R_L @ (old_M @ old_U_R.T + M_B) + (U_L.T @ M_A) @ old_U_R.T
            M = U_L.T @ X
            state["exp_avg"], state["M_A"], state["M_B"] = M, X - U_L @ M, Y - M @ U_R.T
        elif "M_A" in state:
            M_A = state["M_A"] @ R_R
            state["M_A"] = M_A.sub_(U_L @ (U_L.T @ M_A))
            M_B = R_L @ state["M_B"]
            state["M_B"] = M_B.sub_((M_B @ U_R) @ U_R.T)

        if not (self.defaults["p_like_main"] or self.defaults["full_p"]):
            state["p_A"] = (R_R.square().T @ state["p_A"].unsqueeze(1)).squeeze(1).clamp_min(0)
            state["p_B"] = (R_L.square() @ state["p_B"].unsqueeze(1)).squeeze(1).clamp_min(0)
            if self.defaults["main_like_p"]:
                state["exp_avg_sq"] = (R_L.square() @ state["exp_avg_sq"]
                                       @ R_R.square()).clamp_min(0)

    def _refresh(self, mat, state, group):
        shampoo_beta = group["shampoo_beta"] if group["shampoo_beta"] >= 0 else group["betas"][1]
        self._refresh_subspace(state, mat, shampoo_beta, group["oversample"], group["warm_start"],
                               group["seed_interval"], group["power_iters"])

    @staticmethod
    def _ema(avg, x, beta):
        return avg.mul_(beta).add_(x, alpha=1.0 - beta)

    @staticmethod
    def _limit(comp, state, key, gamma, dtype=torch.float32):
        if not gamma or gamma <= 0:
            return comp
        cur = torch.linalg.vector_norm(comp, dtype=dtype)
        prev = state.get(key)
        if prev is not None:
            ceiling = prev * gamma
            binding = (prev > 0) & (cur > ceiling)
            scale = torch.where(binding, ceiling / cur.clamp_min(1e-30), torch.ones_like(cur))
            comp.mul_(scale.to(comp.dtype))
            cur = torch.where(binding, ceiling, cur)
        state[key] = cur
        return comp

    @staticmethod
    def _blocks(X, U_L, U_R):
        XL, XR = U_L.T @ X, X @ U_R
        S = XL @ U_R
        U_L_S = U_L @ S
        C = torch.addmm(X, U_L, XL, alpha=-1.0)
        C.addmm_(XR, U_R.T, alpha=-1.0)
        C.addmm_(U_L_S, U_R.T)
        return S, XR - U_L_S, XL - S @ U_R.T, C

    def _core_moments(self, S, state, group):
        (beta1, beta2), t, S = group["betas"], state["step"], S.float()
        exp_avg = self._ema(state["exp_avg"], S, beta1)
        exp_avg_sq = state["exp_avg_sq"].mul_(beta2).addcmul_(S, S, value=1.0 - beta2)
        if group["correct_bias"]:
            return exp_avg / (1.0 - beta1 ** t), exp_avg_sq / (1.0 - beta2 ** t)
        return exp_avg, exp_avg_sq

    def _update_second_moments(self, gA, gB, gC, state, group):
        beta2 = group["betas"][1]
        sA, sB = gA.float().square(), gB.float().square()
        if not group["full_p"]:
            sA, sB = sA.sum(0), sB.sum(1)
        self._ema(state["p_A"], sA, beta2)
        self._ema(state["p_B"], sB, beta2)
        self._ema(state["p_C"], torch.linalg.vector_norm(gC, dtype=torch.float32) ** 2, beta2)

    def _numerators(self, mat, gA, gB, gC, U_L, U_R, state, group):
        beta1 = group["betas"][0]
        if state["comp_mode"] == "ambient":
            M = self._ema(state["M_amb"], mat.float(), beta1).to(mat.dtype)
            _, nA, nB, nC = self._blocks(M, U_L, U_R)
            return nA, nB, nC, True
        nA = self._ema(state["M_A"], gA.float(), beta1).to(mat.dtype)
        nB = self._ema(state["M_B"], gB.float(), beta1).to(mat.dtype)
        return nA, nB, gC, False

    def _scale_by_moments(self, nA, nB, nC, ambient, U_L, U_R, state, group):
        (beta1, beta2), t = group["betas"], state["step"]
        eps, full_p = group["eps"], group["full_p"]
        (m, r1), (n, r2), dtype = U_L.shape, U_R.shape, nC.dtype

        bc_raw = bc_mom = 1.0
        if group["correct_bias"]:
            bc_raw = (1.0 - beta2 ** t) ** 0.5
            bc_mom = bc_raw / (1.0 - beta1 ** t)
        dof_A, dof_B = (1, 1) if full_p else (m - r1, n - r2)
        dof_C = (m - r1) * (n - r2)
        dA = dof_A ** 0.5 * bc_mom
        dB = dof_B ** 0.5 * bc_mom
        dC = dof_C ** 0.5 * (bc_mom if ambient else bc_raw)

        cA = nA * (dA / (state["p_A"].sqrt() + eps)).to(dtype)
        kB = (dB / (state["p_B"].sqrt() + eps)).to(dtype)
        cB = nB * (kB if full_p else kB.unsqueeze(1))
        cC = nC.mul_((dC / (state["p_C"].sqrt() + eps)).to(dtype))
        if group["reproject"]:
            cA -= U_L @ (U_L.T @ cA)
            cB -= (cB @ U_R) @ U_R.T

        cA = self._limit(cA, state, "phi_A", group["comp_gamma"])
        cB = self._limit(cB, state, "phi_B", group["comp_gamma"])
        cC = self._limit(cC, state, "phi_C", group["comp_gamma"])
        return cA, cB, cC

    def _compensated_update(self, mat, U_L, U_R, state, group):
        S, gA, gB, gC = self._blocks(mat, U_L, U_R)
        self._update_second_moments(gA, gB, gC, state, group)
        nA, nB, nC, ambient = self._numerators(mat, gA, gB, gC, U_L, U_R, state, group)
        m_hat, v_hat = self._core_moments(S, state, group)
        main = (m_hat / (v_hat.sqrt() + group["eps"])).to(mat.dtype)
        cA, cB, cC = self._scale_by_moments(nA, nB, nC, ambient, U_L, U_R, state, group)

        cC.addmm_(cA, U_R.T)
        cC.addmm_(U_L, cB)
        return cC.addmm_(U_L @ main, U_R.T)

    def _uncompensated_update(self, mat, U_L, U_R, state, group):
        S, A, B, update = self._blocks(mat, U_L, U_R)
        update.addmm_(A, U_R.T)
        update.addmm_(U_L, B)

        m_hat, v_hat = self._core_moments(S, state, group)
        N = m_hat / (v_hat.sqrt() + group["eps"])
        norm = S.float().norm()
        if norm > 0:
            update.mul_((N.norm() / norm).to(mat.dtype))
        update = self._limit(update, state, "residual_norm", group["limiter_gamma"], dtype=None)
        return update.addmm_(U_L @ N.to(mat.dtype), U_R.T)

    def _matrix_update(self, mat, state, group):
        if "U_L" not in state:
            self._init_state(state, group, mat)
        if (state["step"] - 1) % group["precondition_frequency"] == 0:
            self._refresh(mat, state, group)

        U_L, U_R = state["U_L"].to(mat.dtype), state["U_R"].to(mat.dtype)
        if group["compensation"] == "off":
            return self._uncompensated_update(mat, U_L, U_R, state, group)
        return self._compensated_update(mat, U_L, U_R, state, group)

    def _adam_update(self, grad, state, group):
        (beta1, beta2), t = group["betas"], state["step"]
        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(grad)
            state["exp_avg_sq"] = torch.zeros_like(grad)
        exp_avg = self._ema(state["exp_avg"], grad, beta1)
        exp_avg_sq = state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        step_size = group["lr"]
        if group["correct_bias"]:
            step_size = step_size * ((1.0 - beta2 ** t) ** 0.5) / (1.0 - beta1 ** t)
        return exp_avg / (exp_avg_sq.sqrt() + group["eps"]), step_size

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                state["step"] = state.get("step", 0) + 1

                mat = self._matrixize(p.grad, group)
                if mat is None:
                    update, step_size = self._adam_update(p.grad, state, group)
                else:
                    update = self._matrix_update(mat, state, group).reshape(p.grad.shape)
                    step_size = group["scale"] * group["lr"]

                if group["normalize_grads"]:
                    update = update / (1e-30 + torch.mean(update ** 2) ** 0.5)
                p.add_(update, alpha=-step_size)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])

        return loss
