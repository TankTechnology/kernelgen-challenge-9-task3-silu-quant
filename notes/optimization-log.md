# Challenge 9 Optimization Log

## Current Status
- **Score**: 10.44x avg (Rank 4), +220% from 3.26x baseline
- **Platforms**: 7/7 passed
- **Target**: 13.54x (Rank 1), gap = 30%

## Proven Optimizations (cumulative +7.18x)

| # | Optimization | Gain | Mechanism |
|---|-------------|------|-----------|
| 1 | 2D fused kernel | +4.61x | Eliminate K-group x re-read |
| 2 | inv_scale: x/s → x*(127/absmax) | +0.92x | GPU mul 4-16x faster than div. AMD +12-18% |
| 3 | MooreThreads 2D unification (nw=16) | +0.65x | More warps = better for 2D on MooreThreads |
| 4 | Channel-major grid (H, M) | +0.39x | L2 cache locality |
| 5 | up_sig precomputation | +0.22x | Save 1 mul in d_gate |
| 6 | Per-platform BF16 quantization | +0.02x | NVIDIA+T-Head native BF16 HW; AMD/Metax/TianShu/Moore use FP32 |
| 7 | Platform detection | +0.07x | torch.version.hip + device name |
| 8 | Cache hints (.cg loads, .wb stores) | +0.04x | T-Head +6.5% (small L1) |
| 9 | BF16 serialization | +0.04x | One BF16 tensor alive at a time |
| 10 | d_gate formula: 1+gate-silu_val | +0.02x | Save 1 mul (platform-dependent) |
| 11 | MooreThreads num_warps=2 | +0.14x | Higher occupancy |
| 12 | NVIDIA num_stages=1 | +0.04x | No inner loop, save regs |

## Failed Approaches (documented for future)

### Correctness Failures
| # | Attempt | Error |
|---|---------|-------|
| 1 | Skip BF16 roundtrip | Scale rtol=1e-5 requires exact BF16 precision |
| 2 | FP16 intermediate compute (AMD) | Scale mismatch: FP16→BF16 numerical path differs from FP32→BF16 |
| 3 | PyTorch inv_scale on Ascend | bisheng compiler produces inf from 127.0/scales |
| 4 | Autotuning (@triton.autotune) | T-Head timeout 335s/300s |

### Performance Regressions
| # | Attempt | Result | Root Cause |
|---|---------|--------|------------|
| 1 | TILES_PER_PROG=2 | 8.47x | Fewer blocks → worse occupancy |
| 2 | Temp buffer (M+H extra traffic) | 1.59x | Extra memory BW dominates savings |
| 3 | Temp buffer (row-major, 128×H) | 0.71x | Same: extra BW on MooreThreads |
| 4 | Temp buffer (column-major, 128×H) | 1.59x | Same: extra BW |
| 5 | PyTorch quant for GPU path | 1.63x | PyTorch quant overhead |
| 6 | Blocked K-group (16 chan/prog) | 4.78x | Reduced parallelism |
| 7 | Tile-based K-group from x | 0.30-3.13x | Too few programs / register spill |
| 8 | num_warps=4 (all platforms) | 5.51x | Register spilling |
| 9 | num_warps=4 (AMD specific) | 9.39x | AMD nw=4 still spills |
| 10 | num_warps=8 (all platforms) | 9.17x | NVIDIA regressed |
| 11 | num_warps=32 (NVIDIA) | 9.94x | Occupancy collapse (1 prog/SM) |
| 12 | num_warps=16 (unified, all cuda) | 10.06x | AMD regressed from 11.04→9.91 |
| 13 | BF16 quantization (all platforms) | 9.40x | AMD/TianShu/Moore no native BF16 HW |
| 14 | BF16 quantization (all non-AMD) | 10.27x | TianShu/Moore still no native BF16 |
| 15 | Scale via multiply constant | 10.32x | Compiler optimizes absmax/127 differently |
| 16 | PyTorch recip on Ascend | 6/7 failed | bisheng compiler inf |
| 17 | Token-major MooreThreads | 10.41x | Neutral |
| 18 | Batched pipeline (dual stream) | N/A | 128 launches × 10μs >> 340μs single launch |

## Remaining Unexplored Ideas

### High-Risk / Potentially High-Reward
1. **Triton-TLE (Triton Language Extensions)**: Platform-specific intrinsics for AMD/Hygon/Metax. Requires hardware access.
2. **Custom PTX/SASS inline assembly**: Hand-tuned reduction or BF16 conversion. Requires NVIDIA hardware knowledge.
3. **Cooperative groups / persistent kernels**: Eliminate launch overhead. Not supported in standard Triton.
4. **Fused quantization + downstream GEMM**: The outputs feed INT8 GEMMs. Fusing would save memory traffic. Requires changing the problem interface.

### Medium-Risk Ideas
5. **Different tile decomposition**: Non-square tiles (128×256, 256×128) with adjusted grouping. May help cache utilization.
6. **Shared memory for reduction**: Store tile in shared memory, do reduction from there. May reduce register pressure.
7. **Async copy prefetching**: Prefetch next tile's data while processing current tile. Requires inner loop (TPP>1).
8. **Wavefront-aware kernel for AMD**: 64-thread wavefronts might benefit from different block sizing.

### Low-Risk / Implementation-Heavy
9. **Remove cache hints for specific platforms**: AMD cache hierarchy differs from NVIDIA. Test per-platform.
10. **Try num_warps=12, 20, 24**: Non-power-of-2 warp counts might be optimal for some platforms.
11. **Pre-process x layout**: Copy x to interleaved [gate,up] layout. Amortize over repeated calls? Not applicable (single call).

## Key Learnings
1. **GPU mul >> div**: Always convert element-wise division to multiplication. The compiler doesn't auto-optimize for tensor ops.
2. **AMD has no native BF16**: Use FP32 for AMD; BF16 quantization only for NVIDIA/T-Head.
3. **Launch overhead dominates**: Multi-kernel approaches (>10 launches) cannot beat single-kernel fusion.
4. **Occupancy > work-per-thread**: More blocks (even with less work each) beats fewer blocks with more work.
5. **Platform detection matters**: Different GPU architectures need different parameters (nw=8 AMD, nw=16 others).
6. **Memory bandwidth is the bottleneck**: At 90% peak BW, further optimizations must reduce data movement.
7. **Profiling guides optimization**: Roofline analysis showed OI=2.2 vs ridge=81.9 → deeply memory-bound.
