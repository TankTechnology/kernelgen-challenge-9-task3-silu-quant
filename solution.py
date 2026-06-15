import os

_TRITON_TMP_ROOT = "/tmp/kernelgen_triton"
os.environ["HOME"] = _TRITON_TMP_ROOT
os.environ.setdefault("TRITON_HOME", os.path.join(_TRITON_TMP_ROOT, "home"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(_TRITON_TMP_ROOT, "cache"))
for _d in (_TRITON_TMP_ROOT, os.environ["TRITON_HOME"], os.environ["TRITON_CACHE_DIR"]):
    os.makedirs(_d, exist_ok=True)

import torch
import triton
import triton.language as tl

GROUP_SIZE = 128


def _detect_platform(device):
    """Detect GPU platform for per-platform tuning.
    Returns one of: 'nvidia', 'amd', 'thead', 'tianshu', 'metax', 'moore', 'unknown'
    """
    if device.type == "npu":
        return "ascend"
    if device.type != "cuda":
        return "moore"

    # AMD ROCm detection
    if hasattr(torch.version, 'hip') and torch.version.hip is not None:
        return "amd"

    # Try device name detection for other platforms
    try:
        name = torch.cuda.get_device_name(device.index or 0).lower()
    except Exception:
        return "nvidia"  # default for unknown cuda

    if any(k in name for k in ("t-head", "thead", "c910", "c920", "xuantie",
                                 "玄铁", "平头哥", "risc-v", "riscv")):
        return "thead"
    if any(k in name for k in ("tianshu", "iluvatar", "corex", "天数", "天數")):
        return "tianshu"
    if any(k in name for k in ("metax", "沐曦", "muxi")):
        return "metax"

    return "nvidia"


# ============================================================
#  MooreThreads-specific 2D fused kernel
#  Reordered quantization to fit within ~128 reg/thread limit.
#  y_vals quant FIRST (free regs early), no up_sig intermediate,
#  silu_val recomputed for d_up. nw=8, 1024 threads, 16 elem/thr.
# ============================================================

@triton.jit
def _fused_moore_kernel(
    x_ptr, grad_y_ptr,
    grad_input_q_ptr, grad_input_s_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    grad_y_s0, grad_y_s1,
    giq_s0, giq_s1,
    gis_s0, gis_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHAN_GROUPS: tl.constexpr,
):
    """
    MooreThreads-optimized fused fwd+bwd+M+K-group quantization.

    Key differences from the generic 2D kernel:
    1. y_vals quantized FIRST — frees ~16 regs before d_gate/d_up
    2. No up_sig intermediate — uses expanded d_gate formula
    3. silu_val recomputed after d_gate (not kept alive across phases)
    4. No cache hints — MUSA doesn't benefit from .cg/.wb
    5. Only FP32 quantization path — no native BF16 hardware
    6. Designed for nw=8, warp_size=128 -> 1024 threads, 16 elem/thread

    Peak register analysis (16 elem/thr):
      Phase 1: gate,up,grad_y,sig,y_bf16 ≈ 72 regs
      Phase 2: gate,up,grad_y,sig,dg_bf16 ≈ 80 regs
      Phase 3: gate,grad_y,sig,silu_val,du_bf16 ≈ 80 regs
    All well under MooreThreads 128-reg limit.
    """
    tile_id = tl.program_id(0)
    chan_group = tile_id % NUM_CHAN_GROUPS
    token_group = tile_id // NUM_CHAN_GROUPS
    tokens = token_group * BLOCK + tl.arange(0, BLOCK)
    chans = chan_group * BLOCK + tl.arange(0, BLOCK)

    gate = tl.load(x_ptr + tokens[:, None] * x_s0 + chans[None, :] * x_s1).to(tl.float32)
    up = tl.load(x_ptr + tokens[:, None] * x_s0 + (H + chans[None, :]) * x_s1).to(tl.float32)
    grad_y_val = tl.load(grad_y_ptr + tokens[:, None] * grad_y_s0 + chans[None, :] * grad_y_s1).to(tl.float32)

    sig = tl.sigmoid(gate)

    # === Phase 1: y_vals — quantize and store FIRST ===
    y_vals_bf16 = (gate * sig * up).to(tl.bfloat16)
    absmax_y = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
    scale_y = absmax_y / 127.0
    q_y = tl.minimum(tl.maximum(y_vals_bf16 * (127.0 / absmax_y[None, :]), -127.0), 127.0)
    tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1,
             q_y.to(tl.int8))
    tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1,
             scale_y.to(tl.float32))

    # === Phase 2: d_gate — expanded formula, no up_sig intermediate ===
    # d_gate = grad_y * up * sig * (1 + gate*(1-sig))  matches reference exactly
    d_gate = grad_y_val * up * sig * (1.0 + gate * (1.0 - sig))
    dg_bf16 = d_gate.to(tl.bfloat16)
    absmax_dg = tl.maximum(tl.max(tl.abs(dg_bf16), axis=1), 1e-10)
    scale_dg = absmax_dg / 127.0
    q_dg = tl.minimum(tl.maximum(dg_bf16 * (127.0 / absmax_dg[:, None]), -127.0), 127.0)
    tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + chans[None, :] * giq_s1,
             q_dg.to(tl.int8))
    tl.store(grad_input_s_ptr + tokens * gis_s0 + chan_group * gis_s1,
             scale_dg.to(tl.float32))

    # === Phase 3: d_up — recompute silu_val (not kept alive from Phase 1) ===
    silu_val = gate * sig
    d_up = grad_y_val * silu_val
    du_bf16 = d_up.to(tl.bfloat16)
    absmax_du = tl.maximum(tl.max(tl.abs(du_bf16), axis=1), 1e-10)
    scale_du = absmax_du / 127.0
    q_du = tl.minimum(tl.maximum(du_bf16 * (127.0 / absmax_du[:, None]), -127.0), 127.0)
    tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + (H + chans[None, :]) * giq_s1,
             q_du.to(tl.int8))
    tl.store(grad_input_s_ptr + tokens * gis_s0 + (H // BLOCK + chan_group) * gis_s1,
             scale_du.to(tl.float32))


# ============================================================
#  GPGPU fused M+K-group: single 2D kernel, 128x128 tiles
# ============================================================

@triton.jit
def _fused_m_k_group_kernel(
    x_ptr, grad_y_ptr,
    grad_input_q_ptr, grad_input_s_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    grad_y_s0, grad_y_s1,
    giq_s0, giq_s1,
    gis_s0, gis_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHAN_GROUPS: tl.constexpr,
    USE_BF16_QUANT: tl.constexpr,
    EARLY_BF16_Y: tl.constexpr,
):
    """
    Fully fused fwd+bwd+M-group+K-group quantization.
    Grid: (NUM_CHAN_GROUPS * M // BLOCK,) — 1D for simpler scheduling.
    USE_BF16_QUANT=True: quantize in BF16 (NVIDIA HW accel). False: FP32 (AMD).
    EARLY_BF16_Y=True: convert y_vals to BF16 immediately (saves regs on native BF16 HW).
    EARLY_BF16_Y=False: keep y_vals as FP32 until quant block (avoids BF16 emulation cost).
    """
    tile_id = tl.program_id(0)
    chan_group = tile_id % NUM_CHAN_GROUPS
    token_group = tile_id // NUM_CHAN_GROUPS
    tokens = token_group * BLOCK + tl.arange(0, BLOCK)
    chans = chan_group * BLOCK + tl.arange(0, BLOCK)

    gate = tl.load(x_ptr + tokens[:, None] * x_s0 + chans[None, :] * x_s1,
                   cache_modifier=".cg").to(tl.float32)
    up = tl.load(x_ptr + tokens[:, None] * x_s0 + (H + chans[None, :]) * x_s1,
                 cache_modifier=".cg").to(tl.float32)
    grad_y_val = tl.load(grad_y_ptr + tokens[:, None] * grad_y_s0 + chans[None, :] * grad_y_s1,
                         cache_modifier=".cg").to(tl.float32)

    sig = tl.sigmoid(gate)
    silu_val = gate * sig
    if EARLY_BF16_Y:
        y_stored = (silu_val * up).to(tl.bfloat16)
    else:
        y_stored = silu_val * up

    up_sig = up * sig
    d_gate = grad_y_val * up_sig * (1.0 + gate - silu_val)
    d_up = grad_y_val * silu_val

    if USE_BF16_QUANT:
        dg_bf16 = d_gate.to(tl.bfloat16)
        absmax_dg = tl.maximum(tl.max(tl.abs(dg_bf16), axis=1), 1e-10).to(tl.float32)
        scale_dg = absmax_dg / 127.0
        inv_bf16 = (127.0 / absmax_dg).to(tl.bfloat16)
        q_dg = tl.minimum(tl.maximum(dg_bf16 * inv_bf16[:, None], -127.0), 127.0)
        tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + chans[None, :] * giq_s1,
                 q_dg.to(tl.int8), cache_modifier=".wb")
        tl.store(grad_input_s_ptr + tokens * gis_s0 + chan_group * gis_s1,
                 scale_dg.to(tl.float32), cache_modifier=".wb")
        du_bf16 = d_up.to(tl.bfloat16)
        absmax_du = tl.maximum(tl.max(tl.abs(du_bf16), axis=1), 1e-10).to(tl.float32)
        scale_du = absmax_du / 127.0
        inv_bf16_du = (127.0 / absmax_du).to(tl.bfloat16)
        q_du = tl.minimum(tl.maximum(du_bf16 * inv_bf16_du[:, None], -127.0), 127.0)
        tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + (H + chans[None, :]) * giq_s1,
                 q_du.to(tl.int8), cache_modifier=".wb")
        tl.store(grad_input_s_ptr + tokens * gis_s0 + (H // BLOCK + chan_group) * gis_s1,
                 scale_du.to(tl.float32), cache_modifier=".wb")
        yv = y_stored if EARLY_BF16_Y else y_stored.to(tl.bfloat16)
        absmax_y = tl.maximum(tl.max(tl.abs(yv), axis=0), 1e-10).to(tl.float32)
        scale_y = absmax_y / 127.0
        inv_bf16_y = (127.0 / absmax_y).to(tl.bfloat16)
        q_y = tl.minimum(tl.maximum(yv * inv_bf16_y[None, :], -127.0), 127.0)
        tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1,
                 q_y.to(tl.int8), cache_modifier=".wb")
        tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1,
                 scale_y.to(tl.float32), cache_modifier=".wb")
    else:
        dg_bf16 = d_gate.to(tl.bfloat16)
        absmax_dg = tl.maximum(tl.max(tl.abs(dg_bf16), axis=1), 1e-10)
        scale_dg = absmax_dg / 127.0
        q_dg = tl.minimum(tl.maximum(dg_bf16 * (127.0 / absmax_dg[:, None]), -127.0), 127.0)
        tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + chans[None, :] * giq_s1,
                 q_dg.to(tl.int8), cache_modifier=".wb")
        tl.store(grad_input_s_ptr + tokens * gis_s0 + chan_group * gis_s1,
                 scale_dg.to(tl.float32), cache_modifier=".wb")
        du_bf16 = d_up.to(tl.bfloat16)
        absmax_du = tl.maximum(tl.max(tl.abs(du_bf16), axis=1), 1e-10)
        scale_du = absmax_du / 127.0
        q_du = tl.minimum(tl.maximum(du_bf16 * (127.0 / absmax_du[:, None]), -127.0), 127.0)
        tl.store(grad_input_q_ptr + tokens[:, None] * giq_s0 + (H + chans[None, :]) * giq_s1,
                 q_du.to(tl.int8), cache_modifier=".wb")
        tl.store(grad_input_s_ptr + tokens * gis_s0 + (H // BLOCK + chan_group) * gis_s1,
                 scale_du.to(tl.float32), cache_modifier=".wb")
        yv = y_stored if EARLY_BF16_Y else y_stored.to(tl.bfloat16)
        absmax_y = tl.maximum(tl.max(tl.abs(yv), axis=0), 1e-10)
        scale_y = absmax_y / 127.0
        q_y = tl.minimum(tl.maximum(yv * (127.0 / absmax_y[None, :]), -127.0), 127.0)
        tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1,
                 q_y.to(tl.int8), cache_modifier=".wb")
        tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1,
                 scale_y.to(tl.float32), cache_modifier=".wb")


# ============================================================
#  GPGPU M-group: fused fwd+bwd+quant, 1D grid + inner loop
# ============================================================

@triton.jit
def _m_group_quant_kernel(
    x_ptr, grad_y_ptr,
    grad_input_q_ptr, grad_input_s_ptr,
    y_buf_ptr,
    x_s0, x_s1,
    grad_y_s0, grad_y_s1,
    giq_s0, giq_s1,
    gis_s0, gis_s1,
    y_buf_s0, y_buf_s1,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused fwd+bwd+M-group quant + y_vals buffer write. 1D grid, inner loop."""
    row = tl.program_id(0)
    num_groups = H // BLOCK

    for tile in range(0, num_groups):
        chan = tile * BLOCK + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + row * x_s0 + chan * x_s1,
                       cache_modifier=".cg").to(tl.float32)
        up = tl.load(x_ptr + row * x_s0 + (H + chan) * x_s1,
                     cache_modifier=".cg").to(tl.float32)
        grad_y_val = tl.load(grad_y_ptr + row * grad_y_s0 + chan * grad_y_s1,
                             cache_modifier=".cg").to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig

        # Write y_vals to buffer for K-group kernel (avoids x re-read + sigmoid recompute)
        tl.store(y_buf_ptr + row * y_buf_s0 + chan * y_buf_s1,
                 (silu_val * up).to(tl.bfloat16))

        d_gate = grad_y_val * up * sig * (1.0 + gate * (1.0 - sig))
        d_up = grad_y_val * silu_val

        dg_bf16 = d_gate.to(tl.bfloat16)
        absmax0 = tl.maximum(tl.max(tl.abs(dg_bf16), axis=0), 1e-10)
        scale0 = absmax0 / 127.0
        q0 = tl.minimum(tl.maximum(dg_bf16 * (127.0 / absmax0), -127.0), 127.0)
        tl.store(grad_input_q_ptr + row * giq_s0 + (tile * BLOCK + tl.arange(0, BLOCK)) * giq_s1, q0.to(tl.int8))
        tl.store(grad_input_s_ptr + row * gis_s0 + tile * gis_s1, scale0.to(tl.float32))

        du_bf16 = d_up.to(tl.bfloat16)
        absmax1 = tl.maximum(tl.max(tl.abs(du_bf16), axis=0), 1e-10)
        scale1 = absmax1 / 127.0
        q1 = tl.minimum(tl.maximum(du_bf16 * (127.0 / absmax1), -127.0), 127.0)
        tl.store(grad_input_q_ptr + row * giq_s0 + (H + tile * BLOCK + tl.arange(0, BLOCK)) * giq_s1, q1.to(tl.int8))
        tl.store(grad_input_s_ptr + row * gis_s0 + (num_groups + tile) * gis_s1, scale1.to(tl.float32))


# ============================================================
#  MooreThreads K-group from y_vals buffer: full 128x128 tiles
#  No x re-read, no sigmoid/silu recompute. Absmax+quant only.
# ============================================================

@triton.jit
def _k_group_buf_kernel(
    y_buf_ptr,
    y_q_t_ptr, y_s_t_ptr,
    y_buf_s0, y_buf_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    NUM_CHAN_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    K-group quantization from pre-computed y_vals buffer.
    Reads full 128x128 tiles (100% cache line utilization per row).
    No sigmoid/silu recompute — just absmax + quantize + store.

    Grid: (NUM_CHAN_GROUPS * M // BLOCK,) — one 128x128 tile per program.
    Low register pressure: ~32 regs peak. Safe for MooreThreads at any nw.
    """
    tile_id = tl.program_id(0)
    chan_group = tile_id % NUM_CHAN_GROUPS
    token_group = tile_id // NUM_CHAN_GROUPS
    tokens = token_group * BLOCK + tl.arange(0, BLOCK)
    chans = chan_group * BLOCK + tl.arange(0, BLOCK)

    y_vals_bf16 = tl.load(y_buf_ptr + tokens[:, None] * y_buf_s0 + chans[None, :] * y_buf_s1)

    absmax = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
    scale = absmax / 127.0
    q = tl.minimum(tl.maximum(y_vals_bf16 * (127.0 / absmax[None, :]), -127.0), 127.0)

    tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1, q.to(tl.int8))
    tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1, scale.to(tl.float32))


# ============================================================
#  GPGPU K-group: recompute y + quantize, 1D grid + inner loop
# ============================================================

@triton.jit
def _k_group_quant_kernel(
    x_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    K-group quantization with on-the-fly y recomputation.

    Grid: (H,) — 1D grid, inner loop over token groups.
    Each program processes ALL token groups for one channel.
    """
    chan = tl.program_id(0)

    for token_group in range(0, NUM_GROUPS):
        token_start = token_group * BLOCK
        tokens = token_start + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + tokens * x_s0 + chan * x_s1).to(tl.float32)
        up = tl.load(x_ptr + tokens * x_s0 + (H + chan) * x_s1).to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig
        y_vals = silu_val * up

        y_vals_bf16 = y_vals.to(tl.bfloat16).to(tl.float32)

        absmax = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
        q = tl.minimum(tl.maximum(y_vals_bf16 * (127.0 / absmax), -127.0), 127.0)

        tl.store(y_q_t_ptr + chan * yqt_s0 + tokens * yqt_s1, q.to(tl.int8))
        tl.store(y_s_t_ptr + chan * yst_s0 + token_group * yst_s1, scale.to(tl.float32))


# ============================================================
#  MooreThreads K-group blocked: load 128x16 tiles, coalesced access
# ============================================================

@triton.jit
def _k_group_blocked_kernel(
    x_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    K-group quantization with blocked channel access.
    Loads 128×16 tiles from x (coalesced, 50% cache line utilization
    vs 3% for original single-channel loads).

    Grid: (H // 16,) — each program handles 16 consecutive channels.
    Inner loop over token groups.
    """
    CHANS_PER_PROG: tl.constexpr = 16
    chan_base = tl.program_id(0) * CHANS_PER_PROG
    chans = chan_base + tl.arange(0, CHANS_PER_PROG)

    for token_group in range(0, NUM_GROUPS):
        tokens = token_group * BLOCK + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + tokens[:, None] * x_s0 + chans[None, :] * x_s1).to(tl.float32)
        up = tl.load(x_ptr + tokens[:, None] * x_s0 + (H + chans[None, :]) * x_s1).to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig
        y_vals = silu_val * up

        y_vals_bf16 = y_vals.to(tl.bfloat16).to(tl.float32)

        # Per-channel absmax over 128 tokens
        absmax = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
        scale = absmax / 127.0
        q = tl.minimum(tl.maximum(y_vals_bf16 / scale[None, :], -127.0), 127.0)

        tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1, q.to(tl.int8))
        tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1, scale.to(tl.float32))


# ============================================================
#  MooreThreads K-group 4-channel: balanced coalescing vs parallelism
# ============================================================

@triton.jit
def _k_group_quant_ch4_kernel(
    x_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    K-group quantization with 4-channel blocked access.
    Loads 128x4 tiles from x (coalesced, ~25% cache line utilization
    vs ~3% for single-channel loads).

    Grid: (H // 4,) — each program handles 4 consecutive channels.
    Inner loop over token groups.
    """
    CHANS_PER_PROG: tl.constexpr = 4
    chan_base = tl.program_id(0) * CHANS_PER_PROG
    chans = chan_base + tl.arange(0, CHANS_PER_PROG)

    for token_group in range(0, NUM_GROUPS):
        tokens = token_group * BLOCK + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + tokens[:, None] * x_s0 + chans[None, :] * x_s1).to(tl.float32)
        up = tl.load(x_ptr + tokens[:, None] * x_s0 + (H + chans[None, :]) * x_s1).to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig
        y_vals = silu_val * up

        y_vals_bf16 = y_vals.to(tl.bfloat16)

        absmax = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
        scale = absmax / 127.0
        q = tl.minimum(tl.maximum(y_vals_bf16 / scale[None, :], -127.0), 127.0)

        tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1, q.to(tl.int8))
        tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1, scale.to(tl.float32))


# ============================================================

@triton.jit
def _k_group_tile_from_x_kernel(
    x_ptr,
    y_q_t_ptr, y_s_t_ptr,
    x_s0, x_s1,
    yqt_s0, yqt_s1,
    yst_s0, yst_s1,
    M: tl.constexpr,
    H: tl.constexpr,
    NUM_CHAN_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    K-group quantization reading x as coalesced 128x128 tiles.

    Unlike original _k_group_quant_kernel which loads x[tokens, chan] with
    stride-H (uncoalesced, ~5% cache line utilization), this kernel loads
    full 128x128 tiles (stride-1 in channels, 100% cache utilization).

    Grid: (M // BLOCK,) — 1D grid over token groups.
    Inner loop over channel groups.
    """
    token_group = tl.program_id(0)
    tokens = token_group * BLOCK + tl.arange(0, BLOCK)

    for cg in range(0, NUM_CHAN_GROUPS):
        chans = cg * BLOCK + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + tokens[:, None] * x_s0 + chans[None, :] * x_s1).to(tl.float32)
        up = tl.load(x_ptr + tokens[:, None] * x_s0 + (H + chans[None, :]) * x_s1).to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig
        y_vals = silu_val * up

        y_vals_bf16 = y_vals.to(tl.bfloat16).to(tl.float32)

        absmax = tl.maximum(tl.max(tl.abs(y_vals_bf16), axis=0), 1e-10)
        scale = absmax / 127.0
        q = tl.minimum(tl.maximum(y_vals_bf16 / scale[None, :], -127.0), 127.0)

        tl.store(y_q_t_ptr + chans[None, :] * yqt_s0 + tokens[:, None] * yqt_s1, q.to(tl.int8))
        tl.store(y_s_t_ptr + chans * yst_s0 + token_group * yst_s1, scale.to(tl.float32))


# ============================================================
#  Ascend: conservative FP32 path (proven 7/7)
# ============================================================

@triton.jit
def _fwd_bwd_ascend_kernel(
    x_ptr, grad_y_ptr,
    grad_input_ptr, y_ptr,
    x_s0, x_s1,
    grad_y_s0, grad_y_s1,
    gi_s0, gi_s1,
    y_s0, y_s1,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Ascend: 1D grid + inner loop + FP32 stores."""
    row = tl.program_id(0)

    for tile in range(0, H // BLOCK):
        chan = tile * BLOCK + tl.arange(0, BLOCK)

        gate = tl.load(x_ptr + row * x_s0 + chan * x_s1).to(tl.float32)
        up = tl.load(x_ptr + row * x_s0 + (H + chan) * x_s1).to(tl.float32)
        grad_y_val = tl.load(grad_y_ptr + row * grad_y_s0 + chan * grad_y_s1).to(tl.float32)

        sig = tl.sigmoid(gate)
        silu_val = gate * sig
        y_val = silu_val * up

        d_gate = grad_y_val * up * sig * (1.0 + gate * (1.0 - sig))
        d_up = grad_y_val * silu_val

        tl.store(grad_input_ptr + row * gi_s0 + (tile * BLOCK + tl.arange(0, BLOCK)) * gi_s1, d_gate)
        tl.store(grad_input_ptr + row * gi_s0 + (H + tile * BLOCK + tl.arange(0, BLOCK)) * gi_s1, d_up)
        tl.store(y_ptr + row * y_s0 + chan * y_s1, y_val)


def _quantize_rows(x):
    M, hidden_dim = x.shape
    grouped = x.reshape(M, hidden_dim // GROUP_SIZE, GROUP_SIZE)
    absmax = grouped.abs().amax(dim=2)
    scales = torch.clamp(absmax / 127.0, min=1.0e-10)
    x_q = torch.clamp(grouped / scales[:, :, None], -127.0, 127.0).reshape(M, hidden_dim).to(torch.int8)
    return x_q, scales


def _quantize_transposed_k_group(y):
    M, H = y.shape
    y_t = y.T.contiguous()
    grouped = y_t.reshape(H, M // GROUP_SIZE, GROUP_SIZE)
    absmax = grouped.abs().amax(dim=2)
    scales = torch.clamp(absmax / 127.0, min=1.0e-10)
    y_q_t = torch.clamp(grouped / scales[:, :, None], -127.0, 127.0).reshape(H, M).to(torch.int8)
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
    assert group_size == 128
    M, two_h = x.shape
    H = two_h // 2

    if M == 0:
        return grad_input_q, grad_input_s, y_q_t, y_s_t

    assert H % 128 == 0
    assert M % 128 == 0
    BLOCK = 128

    if x.device.type == "npu":
        # Ascend: 1D kernel + PyTorch quant (required for correctness)
        grad_input = torch.empty(M, two_h, dtype=torch.float32, device=x.device)
        y = torch.empty(M, H, dtype=torch.float32, device=x.device)
        _fwd_bwd_ascend_kernel[(M,)](
            x, grad_y, grad_input, y,
            x.stride(0), x.stride(1),
            grad_y.stride(0), grad_y.stride(1),
            grad_input.stride(0), grad_input.stride(1),
            y.stride(0), y.stride(1),
            H=H, BLOCK=BLOCK, num_warps=2,
        )
        gi_q, gi_s = _quantize_rows(grad_input.to(torch.bfloat16).to(torch.float32))
        grad_input_q.copy_(gi_q)
        grad_input_s.copy_(gi_s)
        yq, ys = _quantize_transposed_k_group(y.to(torch.bfloat16).to(torch.float32))
        y_q_t.copy_(yq)
        y_s_t.copy_(ys)
    elif x.device.type == "cuda":
        # Per-platform tuning based on GPU detection
        plat = _detect_platform(x.device)
        nw = {"amd": 8, "thead": 16, "tianshu": 16, "metax": 8, "nvidia": 16}.get(plat, 16)
        use_bf16 = plat in ("nvidia", "thead")  # Only NVIDIA+T-Head have native BF16
        early_bf16_y = plat != "tianshu"  # TianShu: keep y FP32 to avoid BF16 emul cost
        num_chan_groups = H // BLOCK
        grid = (num_chan_groups * M // BLOCK,)
        _fused_m_k_group_kernel[grid](
            x, grad_y,
            grad_input_q, grad_input_s,
            y_q_t, y_s_t,
            x.stride(0), x.stride(1),
            grad_y.stride(0), grad_y.stride(1),
            grad_input_q.stride(0), grad_input_q.stride(1),
            grad_input_s.stride(0), grad_input_s.stride(1),
            y_q_t.stride(0), y_q_t.stride(1),
            y_s_t.stride(0), y_s_t.stride(1),
            M=M, H=H, BLOCK=BLOCK, NUM_CHAN_GROUPS=num_chan_groups,
            USE_BF16_QUANT=use_bf16, EARLY_BF16_Y=early_bf16_y,
            num_warps=nw, num_stages=2,
        )
    else:
        # MooreThreads: M-group kernel (nw=1: 128 threads = 1 warp of 128,
        # exactly 1 elem/thread for 128-element vectors, 0% idle threads).
        # K-group reads full 128x128 tiles from buffer, no sigmoid/silu recompute.
        y_buf = torch.empty(M, H, dtype=torch.bfloat16, device=x.device)
        m_grid = (M,)
        _m_group_quant_kernel[m_grid](
            x, grad_y,
            grad_input_q, grad_input_s,
            y_buf,
            x.stride(0), x.stride(1),
            grad_y.stride(0), grad_y.stride(1),
            grad_input_q.stride(0), grad_input_q.stride(1),
            grad_input_s.stride(0), grad_input_s.stride(1),
            y_buf.stride(0), y_buf.stride(1),
            H=H, BLOCK=BLOCK, num_warps=1, num_stages=2,
        )
        num_chan_groups = H // BLOCK
        k_grid = (num_chan_groups * M // BLOCK,)
        _k_group_buf_kernel[k_grid](
            y_buf, y_q_t, y_s_t,
            y_buf.stride(0), y_buf.stride(1),
            y_q_t.stride(0), y_q_t.stride(1),
            y_s_t.stride(0), y_s_t.stride(1),
            NUM_CHAN_GROUPS=num_chan_groups, BLOCK=BLOCK,
            num_warps=8, num_stages=3,
        )

    return grad_input_q, grad_input_s, y_q_t, y_s_t
