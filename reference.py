import torch


GROUP_SIZE = 128


def _quantize_rows(x):
    """Per-128-group symmetric INT8 quantization (m-group for 1d2d GEMM)."""
    M, hidden_dim = x.shape
    grouped = x.reshape(M, hidden_dim // GROUP_SIZE, GROUP_SIZE)
    absmax = grouped.abs().amax(dim=2)
    scales = torch.clamp(absmax / 127.0, min=1.0e-10)
    x_q = torch.clamp(
        grouped / scales[:, :, None], -127.0, 127.0,
    ).reshape(M, hidden_dim).to(torch.int8)
    return x_q, scales


def _quantize_transposed_k_group(y):
    """Per-128-token-group symmetric INT8 quantization on y.T (K-group for 1d1d GEMM)."""
    M, H = y.shape
    y_t = y.T.contiguous()
    grouped = y_t.reshape(H, M // GROUP_SIZE, GROUP_SIZE)
    absmax = grouped.abs().amax(dim=2)
    scales = torch.clamp(absmax / 127.0, min=1.0e-10)
    y_q_t = torch.clamp(
        grouped / scales[:, :, None], -127.0, 127.0,
    ).reshape(H, M).to(torch.int8)
    return y_q_t, scales


def silu_dot_fwd_bwd_quant_fuse(
    x: torch.Tensor,
    grad_y: torch.Tensor,
    grad_input_q: torch.Tensor,
    grad_input_s: torch.Tensor,
    y_q_t: torch.Tensor,
    y_s_t: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused SiLU-dot recompute, backward, and INT8 quant.

    Targets the MoE training backward path for SwiGLU-style expert FFN blocks.
    Recomputes y = silu(gate) * up, computes grad_input = [d_gate, d_up], then
    quantizes both for downstream INT8 GEMMs.
    """
    assert group_size == 128
    M, two_h = x.shape
    H = two_h // 2

    gate = x[:, :H].to(torch.float32)
    up = x[:, H:].to(torch.float32)
    grad_y_f32 = grad_y.to(torch.float32)

    # Forward recompute
    sigmoid = torch.sigmoid(gate)
    silu = gate * sigmoid
    y = silu * up

    # Backward
    d_up = grad_y_f32 * silu
    d_gate = grad_y_f32 * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    grad_input = torch.cat([d_gate, d_up], dim=1).to(torch.bfloat16)

    # M-group INT8 quantization
    gi_q, gi_s = _quantize_rows(grad_input.to(torch.float32))
    grad_input_q.copy_(gi_q)
    grad_input_s.copy_(gi_s)

    # K-group INT8 quantization
    yq, ys = _quantize_transposed_k_group(y.to(torch.bfloat16).to(torch.float32))
    y_q_t.copy_(yq)
    y_s_t.copy_(ys)

    return grad_input_q, grad_input_s, y_q_t, y_s_t
