#!/usr/bin/env bash
set -euo pipefail
# Compile single-source Slang Tiny-NeDO v3 shaders (13 kernels x 5 targets = 65 GPU artifacts):
#   SPIR-V (Godot 4 / Vulkan), HLSL (Unity / UE5), MSL (Apple Metal), WGSL (WebGPU), CUDA.
SLANGC="${SLANGC:-slangc}"
OUT_DIR="${1:-build_shaders}"
mkdir -p "$OUT_DIR"/{spirv,hlsl,msl,wgsl,cuda}

V2_ENTRIES=(nedo_reduce nedo_encode nedo_restrict nedo_coarse1 nedo_coarse2 nedo_prolong nedo_update nedo_finish)
V3_ENTRIES=(super_clear super_restrict super_hop1 super_hop2 super_prolong)

echo "Compiling Tiny-NeDO v3 Slang shaders with $($SLANGC -v 2>&1 | head -n1)"
for ep in "${V2_ENTRIES[@]}"; do
  "$SLANGC" tiny_nedo_v2.slang -target spirv -profile glsl_460 -entry "$ep" -o "$OUT_DIR/spirv/${ep}.spv"
  "$SLANGC" tiny_nedo_v2.slang -target hlsl  -profile cs_6_2   -entry "$ep" -o "$OUT_DIR/hlsl/${ep}.hlsl"
  "$SLANGC" tiny_nedo_v2.slang -target metal                   -entry "$ep" -o "$OUT_DIR/msl/${ep}.metal"
  "$SLANGC" tiny_nedo_v2.slang -target wgsl                    -entry "$ep" -o "$OUT_DIR/wgsl/${ep}.wgsl"
  "$SLANGC" tiny_nedo_v2.slang -target cuda                    -entry "$ep" -o "$OUT_DIR/cuda/${ep}.cu"
done
for ep in "${V3_ENTRIES[@]}"; do
  "$SLANGC" tiny_nedo_v3_super.slang -target spirv -profile glsl_460 -entry "$ep" -o "$OUT_DIR/spirv/${ep}.spv"
  "$SLANGC" tiny_nedo_v3_super.slang -target hlsl  -profile cs_6_2   -entry "$ep" -o "$OUT_DIR/hlsl/${ep}.hlsl"
  "$SLANGC" tiny_nedo_v3_super.slang -target metal                   -entry "$ep" -o "$OUT_DIR/msl/${ep}.metal"
  "$SLANGC" tiny_nedo_v3_super.slang -target wgsl                    -entry "$ep" -o "$OUT_DIR/wgsl/${ep}.wgsl"
  "$SLANGC" tiny_nedo_v3_super.slang -target cuda                    -entry "$ep" -o "$OUT_DIR/cuda/${ep}.cu"
done
echo "All 13 Tiny-NeDO v3 entry points compiled cleanly to 65 targets (SPIR-V, HLSL, MSL, WGSL, CUDA)!"
