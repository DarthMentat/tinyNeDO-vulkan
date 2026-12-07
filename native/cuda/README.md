# tinyNeDO Native NVIDIA CUDA (`wmma` FP16 Tensor Cores + CUDA Graphs)

Native CUDA + PyTorch C++ extension with `16×16×16` FP16 Tensor Core (`nvcuda::wmma`) MLP kernels (`45.6 KB` static SM shared memory), warp-shuffle reductions, and zero-overhead CUDA Graph capture.

## Build & Benchmark

```bash
cd native/cuda
pip install --no-build-isolation -e .
python3 bench_cuda.py ../../weights/tiny_nedo_v2_w32.f16.bin ../../weights/tiny_nedo_v2_w32.f32.bin cuda_benchmark.json
```
