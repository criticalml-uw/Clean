import torch
import torch.optim as optim

import bitsandbytes.functional as F

from .checkpoint_utils import ExactStateLoadMixin
from .nystrom import nystrom
from .quantization import quantize_tensor_stochastic, dequantize_tensor


class QClean(ExactStateLoadMixin, optim.Optimizer):
    _COMP_MODES = ("off", "thin", "ambient", "auto")

    _QUANT_KEYS = {
        "U_L": "quantize_q",
        "U_R": "quantize_q",
        "Lam_L": "quantize_gg",
        "Lam_R": "quantize_gg",
        "exp_avg": "quantize_m",
        "M_A": "quantize_m",
        "M_B": "quantize_m",
        "M_amb": "quantize_m",
    }

    _CACHED_KEYS = tuple(_QUANT_KEYS) + ("exp_avg_sq",)

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas=(0.95, 0.95),
        shampoo_beta: float = -1,
        eps: float = 1e-6,
        limiter_gamma: float = 1.05,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        warm_start: bool = True,
        rank: int = 128,
        oversample: int = 8,
        power_iters: int = 1,
        seed_interval: int = 0,
        scale: float = 1.0,
        max_precond_dim: int = 10000,
        merge_dims: bool = False,
        normalize_grads: bool = False,
        data_format: str = "channels_first",
        correct_bias: bool = True,
        compensation: str = "off",
        comp_gamma: float = 1.01,
        quantize_q: bool = True,
        quantize_gg: bool = True,
        gg_bits: int = 8,
        quantize_m: bool = True,
        quantize_v: bool = True,
        v_group_size: int = 256,
    ):
        if compensation not in self._COMP_MODES:
            raise ValueError(f"compensation must be one of {self._COMP_MODES}, "
                             f"got {compensation!r}")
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
            "quantize_q": quantize_q,
            "quantize_gg": quantize_gg,
            "gg_bits": gg_bits,
            "quantize_m": quantize_m,
            "quantize_v": quantize_v,
            "v_group_size": v_group_size,
        }
        super().__init__(params, defaults)
        self._data_format = data_format
        self._param_seed = 0
        self._step_cache = {}

    @staticmethod
    def _bits(name, group):
        return group["gg_bits"] if name in ("Lam_L", "Lam_R") else 8

    def _store(self, name, T, state, group, cache=True):
        if isinstance(T, torch.Tensor):
            state[name + "_dtype"] = T.dtype

        if T is None or not group[self._QUANT_KEYS[name]]:
            state[name] = T
            state[name + "_quant"] = None
            return

        packed, scales, zeros, orig_numel = quantize_tensor_stochastic(T, self._bits(name, group))
        state[name] = None
        state[name + "_quant"] = (packed, scales, zeros, T.shape, orig_numel)

        if cache:
            self._step_cache[(id(state), name)] = T
        else:
            self._step_cache.pop((id(state), name), None)

    def _get(self, name, state, group):
        if not group[self._QUANT_KEYS[name]] or state.get(name + "_quant") is None:
            return state.get(name)

        key = (id(state), name)
        if key in self._step_cache:
            return self._step_cache[key]

        packed, scales, zeros, org_shape, orig_numel = state[name + "_quant"]
        T = dequantize_tensor(packed, state.get(name + "_dtype", torch.float32),
                              self._bits(name, group), orig_numel, org_shape, scales, zeros)
        self._step_cache[key] = T
        return T

    @staticmethod
    def _v_blocksize(group: dict) -> int:
        bs = group.get("v_group_size", 256)
        return bs if (isinstance(bs, int) and bs > 0) else 256

    def _v_qmap(self, device):
        cache = self.__dict__.setdefault("_v_qmap_cache", {})
        qmap = cache.get(device)
        if qmap is None:
            qmap = F.create_dynamic_map(signed=False).to(device)
            cache[device] = qmap
        return qmap

    def _store_v(self, V, state: dict, group: dict):
        if isinstance(V, torch.Tensor):
            state["exp_avg_sq_dtype"] = V.dtype

        if V is None or not group["quantize_v"]:
            state["exp_avg_sq"] = V
            state["exp_avg_sq_quant"] = None
            return

        code = self._v_qmap(V.device)
        bs = self._v_blocksize(group)
        qv, qstate = F.quantize_blockwise(V.contiguous(), code=code, blocksize=bs)
        absmax = qstate.absmax if hasattr(qstate, "absmax") else qstate[0]
        state["exp_avg_sq"] = None
        state["exp_avg_sq_quant"] = (qv, absmax, V.shape)
        self._step_cache[(id(state), "exp_avg_sq")] = V

    def _get_v(self, state: dict, group: dict):
        if not group["quantize_v"] or state.get("exp_avg_sq_quant") is None:
            return state.get("exp_avg_sq")

        key = (id(state), "exp_avg_sq")
        if key in self._step_cache:
            return self._step_cache[key]

        qv, absmax, shape = state["exp_avg_sq_quant"]
        code = self._v_qmap(qv.device)
        V = F.dequantize_blockwise(qv, absmax=absmax, code=code,
                                   blocksize=self._v_blocksize(group))
        V = V.reshape(shape).to(state.get("exp_avg_sq_dtype", torch.float32))
        self._step_cache[key] = V
        return V

    def _has_m(self, state: dict) -> bool:
        return state.get("exp_avg") is not None or state.get("exp_avg_quant") is not None

    def _release(self, state: dict):
        for name in self._CACHED_KEYS:
            self._step_cache.pop((id(state), name), None)

    def merge_dims(self, grad, max_precond_dim):
        assert self._data_format in ["channels_first", "channels_last"]
        if self._data_format == "channels_last" and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)
        shape = grad.shape
        new_shape = []

        curr_shape = 1
        for sh in shape:
            temp_shape = curr_shape * sh
            if temp_shape > max_precond_dim:
                if curr_shape > 1:
                    new_shape.append(curr_shape)
                    curr_shape = sh
                else:
                    new_shape.append(sh)
                    curr_shape = 1
            else:
                curr_shape = temp_shape

        if curr_shape > 1 or len(new_shape) == 0:
            new_shape.append(curr_shape)

        return grad.reshape(new_shape)

    def _matrixize(self, grad, group):
        max_precond_dim = group["max_precond_dim"]
        if grad.dim() == 2:
            mat = grad
        elif grad.dim() > 2 and group["merge_dims"]:
            assert self._data_format == "channels_first", (
                "QClean supports merge_dims only for channels_first data"
            )
            mat = self.merge_dims(grad, max_precond_dim)
            if mat.dim() != 2:
                return None
        else:
            return None

        if max(mat.shape) > max_precond_dim:
            return None
        return mat

    @staticmethod
    def _mode_for(kind, m, n, r1, r2):
        if kind != "auto":
            return kind
        return "thin" if (m * r2 + r1 * n) < (m * n) else "ambient"

    @staticmethod
    def _limit(comp, state, key, gamma):
        if not gamma or gamma <= 0:
            return comp
        cur = torch.linalg.vector_norm(comp, dtype=torch.float32)
        prev = state.get(key)
        if prev is not None:
            ceiling = prev * gamma
            binding = (prev > 0) & (cur > ceiling)
            scale = torch.where(binding, ceiling / cur.clamp_min(1e-30), torch.ones_like(cur))
            comp.mul_(scale.to(comp.dtype))
            cur = torch.where(binding, ceiling, cur)
        state[key] = cur
        return comp

    def _init_comp_state(self, state, group, mode, m, n, r1, r2, device):
        f32 = dict(device=device, dtype=torch.float32)
        state["p_A"] = torch.zeros(r2, **f32)
        state["p_B"] = torch.zeros(r1, **f32)
        state["p_C"] = torch.zeros((), **f32)
        if mode == "thin":
            self._store("M_A", torch.zeros(m, r2, **f32), state, group)
            self._store("M_B", torch.zeros(r1, n, **f32), state, group)
        elif mode == "ambient":
            self._store("M_amb", torch.zeros(m, n, **f32), state, group)

    @torch.no_grad()
    def _refresh_subspace(self, state, group, mat, beta2, oversample, warm_start=True,
                          seed_interval=0, power_iters=1):
        G = mat.float()
        U_L, Lam_L = self._get("U_L", state, group), self._get("Lam_L", state, group)
        U_R, Lam_R = self._get("U_R", state, group), self._get("Lam_R", state, group)
        m, n = G.shape
        r1, r2 = U_L.shape[1], U_R.shape[1]

        def matmul_L(Omega):
            old = U_L @ (Lam_L.unsqueeze(1) * (U_L.T @ Omega))
            new = G @ (G.T @ Omega)
            return beta2 * old + (1.0 - beta2) * new

        def matmul_R(Omega):
            old = U_R @ (Lam_R.unsqueeze(1) * (U_R.T @ Omega))
            new = G.T @ (G @ Omega)
            return beta2 * old + (1.0 - beta2) * new

        if seed_interval > 0:
            epoch = (state["step"] - 1) // seed_interval
            seed_L = (epoch << 20) + state["seed_base"]
            seed_R = seed_L + 1
        else:
            seed_L = seed_R = None

        probe = warm_start and state["step"] > 1 and seed_interval <= 0
        prev = state["step"] > 1
        U_L_new, Lam_L_new = nystrom(
            matmul_L, m, r1, G.device, G.dtype, oversample=oversample,
            probe=U_L if probe else None, seed=seed_L, power_iters=power_iters,
            u_prev=U_L if prev else None)
        U_R_new, Lam_R_new = nystrom(
            matmul_R, n, r2, G.device, G.dtype, oversample=oversample,
            probe=U_R if probe else None, seed=seed_R, power_iters=power_iters,
            u_prev=U_R if prev else None)
        self._store("U_L", U_L_new, state, group, cache=False)
        self._store("Lam_L", Lam_L_new, state, group, cache=False)
        self._store("U_R", U_R_new, state, group, cache=False)
        self._store("Lam_R", Lam_R_new, state, group, cache=False)

        if not prev:
            return

        U_L_new = self._get("U_L", state, group)
        U_R_new = self._get("U_R", state, group)
        R_L = U_L_new.T @ U_L
        R_R = U_R_new.T @ U_R
        self._store("exp_avg", R_L @ self._get("exp_avg", state, group) @ R_R.T,
                    state, group)

        if "p_A" not in state:
            return

        R_R = U_R.T @ U_R_new
        M_A = self._get("M_A", state, group)
        if M_A is not None:
            M_A = M_A @ R_R
            M_A -= U_L_new @ (U_L_new.T @ M_A)
            self._store("M_A", M_A, state, group)
            M_B = R_L @ self._get("M_B", state, group)
            M_B -= (M_B @ U_R_new) @ U_R_new.T
            self._store("M_B", M_B, state, group)

        state["p_A"] = (R_R.square().T @ state["p_A"].unsqueeze(1)).squeeze(1).clamp_min(0)
        state["p_B"] = (R_L.square() @ state["p_B"].unsqueeze(1)).squeeze(1).clamp_min(0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()

        self._step_cache = {}

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            shampoo_beta = group["shampoo_beta"] if group["shampoo_beta"] >= 0 else beta2
            eps = group["eps"]

            for p in group["params"]:
                state = self.state[p]
                grad = p.grad
                if grad is None:
                    continue

                state["step"] = state.get("step", 0) + 1
                t = state["step"]

                mat = self._matrixize(grad, group)
                if mat is None:
                    self._adamw_step(p, grad, state, group, beta1, beta2, eps, t)
                else:
                    self._nystrom_step(p, grad, mat, state, group, beta1, beta2,
                                       eps, shampoo_beta, t)

                self._release(state)

        return loss

    @torch.no_grad()
    def _nystrom_step(self, p, grad, mat, state, group, beta1, beta2, eps,
                      shampoo_beta, t):
        T = group["precondition_frequency"]
        m, n = mat.shape
        r1 = min(group["rank"], m)
        r2 = min(group["rank"], n)
        mode = self._mode_for(group["compensation"], m, n, r1, r2)

        if "U_L" not in state:
            zeros = lambda *shape: torch.zeros(*shape, device=mat.device, dtype=torch.float32)
            self._store("U_L", zeros(m, r1), state, group, cache=False)
            self._store("Lam_L", zeros(r1), state, group, cache=False)
            self._store("U_R", zeros(n, r2), state, group, cache=False)
            self._store("Lam_R", zeros(r2), state, group, cache=False)
            self._store("exp_avg", zeros(r1, r2), state, group)
            self._store_v(zeros(r1, r2), state, group)
            state["seed_base"] = self._param_seed
            self._param_seed += 2
            if mode != "off":
                self._init_comp_state(state, group, mode, m, n, r1, r2, mat.device)

        if (t - 1) % T == 0:
            self._refresh_subspace(state, group, mat, shampoo_beta, group["oversample"],
                                   group["warm_start"], group["seed_interval"],
                                   group.get("power_iters", 1))

        U_L = self._get("U_L", state, group).to(mat.dtype)
        U_R = self._get("U_R", state, group).to(mat.dtype)

        GL = U_L.T @ mat
        S = GL @ U_R

        exp_avg = self._get("exp_avg", state, group)
        exp_avg_sq = self._get_v(state, group)
        S32 = S.float()
        exp_avg.mul_(beta1).add_(S32, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(S32, S32, value=1.0 - beta2)
        self._store("exp_avg", exp_avg, state, group)
        self._store_v(exp_avg_sq, state, group)

        if group["correct_bias"]:
            m_hat = exp_avg / (1.0 - beta1 ** t)
            v_hat = exp_avg_sq / (1.0 - beta2 ** t)
        else:
            m_hat, v_hat = exp_avg, exp_avg_sq
        N32 = m_hat / (v_hat.sqrt() + eps)
        main = N32.to(mat.dtype)

        if mode == "off":
            update = self._residual(mat, state, group, U_L, U_R, GL, S, S32, N32)
        else:
            update = self._compensation(mat, state, group, mode, U_L, U_R, GL, S,
                                        beta1, beta2, eps, t)

        update.addmm_(U_L @ main, U_R.T)

        if update.shape != grad.shape:
            update = update.reshape(grad.shape)

        if group["normalize_grads"]:
            update = update / (1e-30 + torch.mean(update ** 2) ** 0.5)

        p.add_(update, alpha=-group["scale"] * group["lr"])

        if group["weight_decay"] > 0.0:
            p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

    def _residual(self, mat, state, group, U_L, U_R, GL, S, S32, N32):
        U_L_S = U_L @ S
        GR = mat @ U_R
        residual = torch.addmm(mat, U_L, GL, alpha=-1.0)
        residual.addmm_(GR, U_R.T, alpha=-1.0)
        residual.addmm_(U_L_S, U_R.T)
        residual.addmm_(GR.sub(U_L_S), U_R.T)
        residual.addmm_(U_L, GL - S @ U_R.T)

        denom = S32.norm()
        if denom > 0:
            residual = residual * (N32.norm() / denom).to(mat.dtype)

        gamma = group["limiter_gamma"]
        if gamma and gamma > 0:
            cur = residual.norm()
            prev = state.get("residual_norm")
            if prev is not None:
                ceiling = prev * gamma
                binding = (prev > 0) & (cur > ceiling)
                scale = torch.where(binding, ceiling / cur.clamp_min(1e-30),
                                    torch.ones_like(cur))
                residual.mul_(scale.to(residual.dtype))
                cur = torch.where(binding, ceiling, cur)
            state["residual_norm"] = cur

        return residual

    def _compensation(self, mat, state, group, mode, U_L, U_R, GL, S, beta1, beta2, eps, t):
        m, n = mat.shape
        r1, r2 = U_L.shape[1], U_R.shape[1]
        gamma = group["comp_gamma"]

        GR = mat @ U_R
        U_L_S = U_L @ S
        gA = GR - U_L_S
        gB = GL - S @ U_R.T
        resid = torch.addmm(mat, U_L, GL, alpha=-1.0)
        resid.addmm_(GR, U_R.T, alpha=-1.0)
        resid.addmm_(U_L_S, U_R.T)

        p_A, p_B, p_C = state["p_A"], state["p_B"], state["p_C"]
        p_A.mul_(beta2).add_(gA.float().square().sum(0), alpha=1.0 - beta2)
        p_B.mul_(beta2).add_(gB.float().square().sum(1), alpha=1.0 - beta2)
        raw_C = torch.linalg.vector_norm(resid, dtype=torch.float32)
        p_C.mul_(beta2).add_(raw_C ** 2, alpha=1.0 - beta2)

        if mode == "thin":
            M_A = self._get("M_A", state, group)
            M_B = self._get("M_B", state, group)
            M_A.mul_(beta1).add_(gA.float(), alpha=1.0 - beta1)
            M_B.mul_(beta1).add_(gB.float(), alpha=1.0 - beta1)
            self._store("M_A", M_A, state, group)
            self._store("M_B", M_B, state, group)
            nA = M_A.to(mat.dtype)
            nB = M_B.to(mat.dtype)
            nC = resid
            momentum_C = False
        else:
            M = self._get("M_amb", state, group)
            M.mul_(beta1).add_(mat.float(), alpha=1.0 - beta1)
            self._store("M_amb", M, state, group)
            Mc = M.to(mat.dtype)
            ML = U_L.T @ Mc
            MS = ML @ U_R
            MR = Mc @ U_R
            U_L_MS = U_L @ MS
            nA = MR - U_L_MS
            nB = ML - MS @ U_R.T
            nC = torch.addmm(Mc, U_L, ML, alpha=-1.0)
            nC.addmm_(MR, U_R.T, alpha=-1.0)
            nC.addmm_(U_L_MS, U_R.T)
            momentum_C = True

        if group["correct_bias"]:
            bc2 = (1.0 - beta2 ** t) ** 0.5
            bc_mom = bc2 / (1.0 - beta1 ** t)
            bc_raw = bc2
        else:
            bc_mom = bc_raw = 1.0

        dA = (m - r1) ** 0.5 * bc_mom
        dB = (n - r2) ** 0.5 * bc_mom
        dC = ((m - r1) * (n - r2)) ** 0.5 * (bc_mom if momentum_C else bc_raw)

        cA = nA * (dA / (p_A.sqrt() + eps)).to(mat.dtype)
        cB = nB * (dB / (p_B.sqrt() + eps)).unsqueeze(1).to(mat.dtype)
        cC = nC.mul_((dC / (p_C.sqrt() + eps)).to(mat.dtype))

        cA = self._limit(cA, state, "phi_A", gamma)
        cB = self._limit(cB, state, "phi_B", gamma)
        cC = self._limit(cC, state, "phi_C", gamma)

        cC.addmm_(cA, U_R.T)
        cC.addmm_(U_L, cB)
        return cC

    @torch.no_grad()
    def _adamw_step(self, p, grad, state, group, beta1, beta2, eps, t):
        if not self._has_m(state):
            self._store("exp_avg", torch.zeros_like(grad), state, group)
            self._store_v(torch.zeros_like(grad), state, group)

        exp_avg = self._get("exp_avg", state, group)
        exp_avg_sq = self._get_v(state, group)
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        self._store("exp_avg", exp_avg, state, group)
        self._store_v(exp_avg_sq, state, group)

        step_size = group["lr"]
        if group["correct_bias"]:
            step_size = step_size * ((1.0 - beta2 ** t) ** 0.5) / (1.0 - beta1 ** t)

        update = exp_avg / (exp_avg_sq.sqrt() + eps)
        if group["normalize_grads"]:
            update = update / (1e-30 + torch.mean(update ** 2) ** 0.5)
        p.add_(update, alpha=-step_size)

        if group["weight_decay"] > 0.0:
            p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))
