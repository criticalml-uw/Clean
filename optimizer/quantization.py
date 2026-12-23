import torch

GROUP_SIZE = 256


def quantize_tensor_stochastic(x: torch.Tensor, n_bit: int = 8):
    orig_shape = x.shape
    n = x.numel()
    max_int = 2 ** n_bit - 1
    gs = GROUP_SIZE if n % GROUP_SIZE == 0 else n
    x_flat = x.detach().float().reshape(-1, gs)

    x_min = x_flat.min(dim=1, keepdim=True).values
    x_max = x_flat.max(dim=1, keepdim=True).values
    scales = (x_max - x_min).clamp(min=1e-5) / max_int
    zeros = (-torch.round(x_min/scales)).clamp_(0, max_int)

    vals = x_flat / scales
    up_round_w = torch.ceil(vals)
    down_round_w = torch.floor(vals)
    probability = vals - down_round_w
    random = torch.rand_like(probability)
    rounded = torch.where(random < probability, up_round_w, down_round_w)
    rounded = torch.clamp(rounded + zeros, 0, max_int)

    x_quant = rounded.to(torch.uint8)
    orig_numel = x_quant.numel()
    scales = scales.to(x.dtype)
    zeros = zeros.to(x.dtype)

    if n_bit == 4:
        flat = x_quant.reshape(-1)
        if flat.numel() % 2 != 0:
            flat = torch.cat([flat, flat.new_zeros(1)])
        packed = (flat[0::2] & 0xF) | ((flat[1::2] & 0xF) << 4)
        return packed, scales, zeros, orig_numel
    else:
        return x_quant.reshape(orig_shape), scales, zeros, orig_numel


def dequantize_tensor(x: torch.Tensor, dtype: torch.dtype,
                      n_bit: int, orig_numel: int, orig_shape: torch.Size,
                      scales: torch.Tensor, zeros: torch.Tensor):
    if n_bit == 4:
        low  = x & 0xF
        high = (x >> 4) & 0xF
        x = torch.stack([low, high], dim=1).reshape(-1)[:orig_numel]

    # TODO: verify
    gs = GROUP_SIZE if orig_numel % GROUP_SIZE == 0 else orig_numel
    x_flat = x.to(dtype).reshape(-1, gs)
    return ((x_flat - zeros.to(dtype)) * scales.to(dtype)).reshape(orig_shape)
