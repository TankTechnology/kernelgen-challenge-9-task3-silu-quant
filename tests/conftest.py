"""Shared fixtures for silu_dot_fwd_bwd_quant_fuse tests."""

import pytest
import torch


def generate_test_data(
    num_experts: int,
    tokens_per_expert: int,
    H: int,
    device: str = "cuda",
    seed: int = 42,
):
    """Generate valid test inputs for silu_dot_fwd_bwd_quant_fuse.

    Args:
        num_experts: Number of experts (E)
        tokens_per_expert: Tokens per expert (T)
        H: Hidden dimension (2560 or 4096)
        device: Target device
        seed: Random seed for reproducibility

    Returns:
        dict with x, grad_y, grad_input_q, grad_input_s, y_q_t, y_s_t, group_size
    """
    torch.manual_seed(seed)
    M = num_experts * tokens_per_expert  # flattened expert-token rows
    two_h = 2 * H

    x = torch.randn(M, two_h, dtype=torch.bfloat16, device=device)
    grad_y = torch.randn(M, H, dtype=torch.bfloat16, device=device)

    # Output tensors (pre-allocated as per the interface)
    grad_input_q = torch.zeros(M, two_h, dtype=torch.int8, device=device)
    grad_input_s = torch.zeros(M, two_h // 128, dtype=torch.float32, device=device)
    y_q_t = torch.zeros(H, M, dtype=torch.int8, device=device)
    y_s_t = torch.zeros(H, M // 128, dtype=torch.float32, device=device)

    return dict(
        x=x,
        grad_y=grad_y,
        grad_input_q=grad_input_q.clone(),
        grad_input_s=grad_input_s.clone(),
        y_q_t=y_q_t.clone(),
        y_s_t=y_s_t.clone(),
        group_size=128,
    )


# All 12 benchmark configs
BENCHMARK_CONFIGS = [
    (8, 128, 2560),
    (8, 256, 2560),
    (16, 128, 2560),
    (16, 256, 2560),
    (32, 128, 2560),
    (32, 256, 2560),
    (8, 128, 4096),
    (8, 256, 4096),
    (16, 128, 4096),
    (16, 256, 4096),
    (32, 128, 4096),
    (32, 256, 4096),
]
