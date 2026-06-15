# Challenge 9 Success Patterns

## Proven High-Impact Optimizations (ranked by effect)

### 1. inv_scale: Division to Multiplication (+0.92x avg)
**The single biggest breakthrough.**
- Replace: `x / (absmax / 127.0)` → `x * (127.0 / absmax)`
- GPU division is 4-16x slower than multiplication
- Triton compiler does NOT auto-optimize this for tensor operations
- AMD platforms benefit most (+12-18%): slower division hardware

### 2. 2D Fused Kernel (+4.61x)
- Merge M-group and K-group quantization into single 128x128 tile kernel
- Eliminates redundant x reads

### 3. MooreThreads 2D Unification (+0.65x)
- Discovery: num_warps trend (2→0.27, 4→1.01, 8→3.02, 16→7.26)
- More warps = better for 2D grid on MooreThreads

### 4. Channel-Major Grid (+0.39x)
- Grid: (H//128, M//128) for L2 cache locality

### 5. up_sig Precomputation (+0.22x)
- Save 1 multiply in d_gate, T-Head +17%

### 6. Platform Detection (+0.07x)
- torch.version.hip for AMD, device name for Metax/T-Head/TianShu

### 7. Cache Hints (+0.04x)
- .cg on loads, .wb on stores

### 8. BF16 Serialization (+0.04x)
- One BF16 tensor live at a time

## Failed Approaches
- Skip BF16 roundtrip (scale rtol=1e-5)
- Autotuning (T-Head timeout 335s/300s)
- TILES_PER_PROG > 1 (fewer blocks = worse occupancy)
- Temp buffer approaches (extra memory traffic)
- num_warps=4 (register spilling)
- PyTorch inv_scale on Ascend (bisheng compiler inf)
- Scale via multiply constant (compiler-specific regression)
