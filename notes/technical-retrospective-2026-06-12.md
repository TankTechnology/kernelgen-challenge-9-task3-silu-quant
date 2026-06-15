# Challenge 9 Technical Retrospective — 2026-06-12

## Current State

| Metric | Value |
|--------|-------|
| Rank | 5 / 11+ |
| Avg Speedup | **9.50x** |
| Platforms | 7/7 passed |
| Improvement | +173% (from 3.26x baseline) |

### Per-Platform Scores vs Leader

| Platform | Our Score | Leader Score | Gap | % of Leader |
|----------|-----------|-------------|-----|-------------|
| NVIDIA | 13.29 | 19.12 | 1.44x | 70% |
| TianShu | 14.47 | 18.19 | 1.26x | 80% |
| Metax | 9.01 | 9.49 | 1.05x | 95% |
| Hygon | 9.77 | 19.00 | 1.95x | 51% |
| T-Head | 9.55 | 16.45 | 1.72x | 58% |
| MooreThreads | 4.96 | 11.53 | 2.32x | 43% |
| Ascend | 1.16 | 0.92 | — | 126% |

## Architecture

```
dispatch on x.device.type:
├── "npu" (Ascend)
│   └── _fwd_bwd_ascend_kernel (1D grid, FP32 stores)
│       + PyTorch quant (_quantize_rows + _quantize_transposed_k_group)
│
├── "cuda" (NVIDIA, Hygon, T-Head, TianShu, Metax)
│   └── _fused_m_k_group_kernel (2D grid: H//128 × M//128)
│       Channel-major ordering, num_warps=8, num_stages=1
│       One-pass: fwd+bwd+M-group quant+K-group quant
│
└── else (MooreThreads)
    ├── _m_group_quant_kernel (1D grid: M, inner loop, num_warps=2)
    └── _k_group_quant_kernel (1D grid: H, inner loop, num_warps=2)
```

## Optimization History

### Effective (+5.63x cumulative from 3.26 baseline)

| # | Optimization | Avg | Δ | Mechanism |
|---|-------------|-----|-----|-----------|
| 1 | 2D fused kernel (replaces 2 separate) | 7.87 | +4.61 | Eliminates K-group x re-read |
| 2 | Platform split: cuda=2D, else=1D | 8.06 | +0.19 | MooreThreads 2D regression fixed |
| 3 | MooreThreads num_warps=2 | 8.20 | +0.14 | Higher occupancy on small GPU |
| 4 | Grid transpose: channel-major | 8.59 | +0.39 | L2 cache locality |
| 5 | Serialized BF16 roundtrip per quant group | 8.63 | +0.04 | Reduced peak register pressure |
| 6 | d_gate formula: reuse silu_val (1+gate-silu_val) | 8.65 | +0.02 | Save 1 mul (NVIDIA+T-Head tradeoff) |
| 7 | Precompute up*sig (save 1 mul in d_gate) | 8.87 | +0.22 | T-Head +17% (!), Hygon +1% |
| 8 | num_stages=2 for cuda path | 8.89 | +0.02 | Better instruction scheduling |
| 9 | MooreThreads num_stages=1 | 8.89 | +0.01 | Reduced pipeline register pressure |

### Failed Attempts

| # | Attempt | Result | Root Cause |
|---|---------|--------|------------|
| 1 | Skip BF16 roundtrip | 0/7 correctness fail | Scale check rtol=1e-5 requires BF16 precision |
| 2 | MooreThreads 2D fused (num_warps=8) | 3.02x | 2D grid fundamentally bad on MooreThreads |
| 3 | MooreThreads 2D fused (num_warps=4) | 1.01x | Fewer warps make 2D worse |
| 4 | MooreThreads 2D fused (num_warps=2) | 0.27x | 2D + low warps = extreme register pressure |
| 5 | MooreThreads y-temp (transposed) | 1.59x | Extra memory traffic dominates |
| 6 | MooreThreads y-temp (row-major) | 0.71x | Same — MThreads bandwidth-limited |
| 7 | MooreThreads tile K-group from x (nw=2) | 0.30x | 2 warps for 128×128 tile = 256 elem/thread |
| 8 | MooreThreads tile K-group from x (nw=8) | 3.13x | Better but still below 4.97x 1D baseline |
| 9 | MooreThreads Ascend-like (Triton+PyTorch) | 1.63x | PyTorch quant too slow |
| 10 | MooreThreads y-temp (row-major, coalesced) | 1.59x | Temp buffer overhead kills perf |
| 11 | d_gate reuse silu_val | +0.01 avg | Platform tradeoff: +NVIDIA/-T-Head |

### Key Lessons

1. **MooreThreads is unique**: Uncoalesced stride-H loads in 1D K-group (4.97x) beat every coalesced alternative attempted. The platform's memory bandwidth constraints make temp buffers infeasible and its parallelism model cannot handle 2D grids.

2. **BF16 roundtrip is non-negotiable**: Scale check (rtol=1e-5) demands exact BF16 precision in absmax computation.

3. **Channel-major grid universally better for L2**: Adjacent programs access adjacent memory on all platforms.

4. **Different platforms want different settings**: d_gate optimization helped NVIDIA but hurt T-Head. No single config is optimal for all 5 "cuda" platforms.

## Next Directions

### Priority 1: Per-platform tuning within "cuda" path
Try `torch.cuda.get_device_name(0)` to detect specific hardware and apply platform-specific parameters (num_warps, grid ordering, formula variant).

### Priority 2: Shared memory in 2D kernel
Load 128×128 tile into shared memory, compute from there. May reduce register pressure.

### Priority 3: Different tile sizes
Try BLOCK=64 or BLOCK=256 with adjusted quantization grouping.

### Priority 4: Triton-TLE for specific platforms
Use platform-specific Triton extensions for hardware acceleration.
