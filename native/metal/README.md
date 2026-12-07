# tinyNeDO Native Apple Metal (`MSL`)

Native Apple Silicon Metal Shading Language backend (`threadgroup` SRAM `< 16 KB` + `simdgroup_half8x8 -> float8x8` hardware matrix multiply + `simd_sum`/`simd_max` + C API).

## Build & Benchmark (macOS)

```bash
cd native/metal
make run
```

Uses runtime `newLibraryWithSource:` (no full Xcode installation required — Apple CommandLineTools is enough).
