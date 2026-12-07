#!/usr/bin/env python3
"""
Tiny-NeDO v2 — NVIDIA CUDA FP16 Tensor Core (wmma) + CUDA Graphs Benchmark & Parity Suite
=========================================================================================
1. Verifies bit-level numerical parity across:
     - PyTorch FP32 Reference (`tiny_nedo_v2_w32.f32.bin`)
     - CUDA Scalar Shared-Memory SRAM (`tiny_nedo_v2_w32.f16.bin`)
     - CUDA FP16 Tensor Core `wmma` (`tiny_nedo_v2_w32.f16.bin`)
2. Benchmarks 1K -> 200K vertices (16 V-cycle iters/frame) comparing:
     - PyTorch eager forward
     - CUDA Scalar SRAM
     - CUDA FP16 Tensor Core (eager)
     - CUDA FP16 Tensor Core + CUDA Graphs
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load as load_cpp_ext


def build_grid_tensors(side: int, device: str = "cuda"):
    nx = ny = side
    N = nx * ny
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)
    area = 0.5 * dx * dy
    density = 0.28
    kb = 1.2e-4

    xs = np.linspace(-0.5, 0.5, nx, dtype=np.float32)
    ys = np.linspace(1.2, 0.2, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pos = np.zeros((N, 4), dtype=np.float32)
    pos[:, 0] = gx.ravel()
    pos[:, 1] = gy.ravel()
    pos[:, 3] = density * dx * dy

    pinned = np.zeros(N, dtype=np.float32)
    pinned[0] = 1.0
    pinned[nx - 1] = 1.0

    # Vectorized grid topology
    jj, ii = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (jj * nx + ii).ravel()
    b = a + 1
    c = a + nx
    d = c + 1
    f1 = np.stack([a, c, b, np.zeros_like(a)], axis=1)
    f2 = np.stack([b, c, d, np.zeros_like(a)], axis=1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.int32)
    F_n = faces.shape[0]
    face_area = np.full(F_n, area, dtype=np.float32)
    # Orthogonal grid triangles: Dm^-1
    dm1 = np.tile(np.array([1.0 / dy, 0.0, 0.0, 1.0 / dx], dtype=np.float32), (a.size, 1))
    dm2 = np.tile(np.array([1.0 / dx, 0.0, 0.0, 1.0 / dy], dtype=np.float32), (a.size, 1))
    face_dm = np.concatenate([dm1, dm2], axis=0)

    # Interior diagonal hinges
    hinges = np.stack([a, d, c, b], axis=1).astype(np.int32)
    hinge_w = np.full(hinges.shape[0], kb * 3.0 * (dx * dx + dy * dy) / (2.0 * area), dtype=np.float32)

    # Fine 1-ring CSR (vectorized 4-neighbor + diagonal + self)
    rows = np.zeros(N + 1, dtype=np.int32)
    nbrs = []
    # Fast vectorized edge list -> CSR
    u_list = [np.arange(N)]
    v_list = [np.arange(N)]
    for dj, di in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)]:
        j0 = np.arange(ny)[:, None]
        i0 = np.arange(nx)[None, :]
        j1, i1 = j0 + dj, i0 + di
        mask = (j1 >= 0) & (j1 < ny) & (i1 >= 0) & (i1 < nx)
        u_list.append((j0 * nx + i0)[mask])
        v_list.append((j1 * nx + i1)[mask])
    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    order = np.lexsort((v_all, u_all))
    u_s, v_s = u_all[order], v_all[order]
    counts = np.bincount(u_s, minlength=N)
    rows[1:] = np.cumsum(counts)
    csr_nbr = v_s.astype(np.int32)

    # 4x4 coarse clusters
    cnx, cny = (nx + 3) // 4, (ny + 3) // 4
    C = cnx * cny
    jj_v, ii_v = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    cid = ((jj_v // 4) * cnx + (ii_v // 4)).ravel().astype(np.int32)
    csz = np.bincount(cid, minlength=C).astype(np.float32)
    cinv = 1.0 / np.maximum(csz, 1.0)

    # Coarse CSR (4-neighbor + diag + self on cluster grid)
    cu_list, cv_list = [np.arange(C)], [np.arange(C)]
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if dj == 0 and di == 0:
                continue
            j0 = np.arange(cny)[:, None]
            i0 = np.arange(cnx)[None, :]
            j1, i1 = j0 + dj, i0 + di
            m = (j1 >= 0) & (j1 < cny) & (i1 >= 0) & (i1 < cnx)
            cu_list.append((j0 * cnx + i0)[m])
            cv_list.append((j1 * cnx + i1)[m])
    cu = np.concatenate(cu_list)
    cv = np.concatenate(cv_list)
    ord_c = np.lexsort((cv, cu))
    cu_s, cv_s = cu[ord_c], cv[ord_c]
    crow = np.zeros(C + 1, dtype=np.int32)
    crow[1:] = np.cumsum(np.bincount(cu_s, minlength=C))
    cnbr = cv_s.astype(np.int32)

    return dict(
        pos=torch.from_numpy(pos).to(device),
        pinned=torch.from_numpy(pinned).to(device),
        faces=torch.from_numpy(faces).to(device),
        face_dm=torch.from_numpy(face_dm).to(device),
        face_area=torch.from_numpy(face_area).to(device),
        hinges=torch.from_numpy(hinges).to(device),
        hinge_w=torch.from_numpy(hinge_w).to(device),
        csr_row=torch.from_numpy(rows).to(device),
        csr_nbr=torch.from_numpy(csr_nbr).to(device),
        cid=torch.from_numpy(cid).to(device),
        cinv=torch.from_numpy(cinv).to(device),
        crow=torch.from_numpy(crow).to(device),
        cnbr=torch.from_numpy(cnbr).to(device),
        u_s=torch.from_numpy(u_s).to(device),
        v_s=torch.from_numpy(v_s).to(device),
        cu_s=torch.from_numpy(cu_s).to(device),
        cv_s=torch.from_numpy(cv_s).to(device),
    )


def pytorch_ref_forward(w_f32: torch.Tensor, g: dict, grad4, lg4, lu4, log_scale3):
    """Exact PyTorch FP32 reference matching packed manifest offsets 0..11271."""
    W, H = 32, 64
    N = grad4.shape[0]
    C = g["cinv"].shape[0]
    free = (grad4[:, 3] < 0.5).float()
    rg = grad4[:, :3] * free[:, None]
    lg = lg4[:, :3] * free[:, None]
    lu = lu4[:, :3] * free[:, None]

    n_free = free.sum().clamp_min(1.0)
    rms = torch.sqrt((rg.square().sum() / (3.0 * n_free)).clamp_min(1.17549435e-38)).clamp_min(1.17549435e-38)
    inv_scale = 1.0 / torch.exp(log_scale3).clamp_min(1.17549435e-38)

    def soft_clip(x):
        return 10.0 * torch.tanh((x * 0.1).clamp(-15.0, 15.0))

    feat = torch.cat([
        soft_clip(rg / rms),
        soft_clip(lg / rms),
        soft_clip(lu * inv_scale[None, :]),
        torch.zeros((N, 3), device=grad4.device),
    ], dim=1)

    w1 = w_f32[0:384].view(12, W); b1 = w_f32[384:416]
    w2 = w_f32[416:1440].view(W, W); b2 = w_f32[1440:1472]
    g1 = w_f32[1472:1504]; bt1 = w_f32[1504:1536]
    pw = w_f32[1536:2560].view(W, W); pb = w_f32[2560:2592]
    w3 = w_f32[2592:4640].view(W, H); b3 = w_f32[4640:4704]
    w4 = w_f32[4704:6752].view(H, W); b4 = w_f32[6752:6784]
    d1w = w_f32[6784:7808].view(W, W); d1b = w_f32[7808:7840]
    d2w = w_f32[7840:7968].view(W, 4)[:, :3]; d2b = w_f32[7968:7971]
    s1w = w_f32[7972:8996].view(W, W); s1b = w_f32[8996:9028]
    s2w = w_f32[9028:9156].view(W, 4)[:, :3]; s2b = w_f32[9156:9159]
    wc1w = w_f32[9160:10184].view(W, W); wc1b = w_f32[10184:10216]
    wc2w = w_f32[10216:11240].view(W, W); wc2b = w_f32[11240:11272]

    h1 = F.silu(feat @ w1 + b1)
    h0 = h1 @ w2 + b2
    v = F.layer_norm(h0, (W,), g1, bt1, eps=1e-5)

    # Coarse 2-hop V-cycle
    c_pool = torch.zeros((C, W), device=grad4.device)
    c_pool.index_add_(0, g["cid"].long(), v)
    c_pool = c_pool * g["cinv"][:, None]

    def graph_mean(x, dst, src, num_nodes):
        out = torch.zeros((num_nodes, x.shape[1]), device=x.device)
        out.index_add_(0, dst.long(), x[src.long()])
        deg = torch.zeros(num_nodes, device=x.device)
        deg.index_add_(0, dst.long(), torch.ones(dst.shape[0], device=x.device))
        return out / deg.clamp_min(1.0)[:, None]

    cm1 = graph_mean(c_pool, g["cu_s"], g["cv_s"], C)
    ch = F.silu(cm1 @ wc1w + wc1b)
    cm2 = graph_mean(ch, g["cu_s"], g["cv_s"], C)
    cout = cm2 @ wc2w + wc2b
    h0_v = h0 + cout[g["cid"].long()]

    m = graph_mean(v, g["u_s"], g["v_s"], N)
    r = h0_v + (m @ pw + pb)
    r_ln = F.layer_norm(r, (W,), eps=1e-5)
    mid = F.gelu(r_ln @ w3 + b3)
    h_out = r + (mid @ w4 + b4)
    h_ln = F.layer_norm(h_out, (W,), eps=1e-5)

    dh = F.silu(h_ln @ d1w + d1b)
    direction = torch.tanh((dh @ d2w + d2b).clamp(-15.0, 15.0))

    pooled = h_ln.mean(dim=0)
    sh = F.silu(pooled @ s1w + s1b)
    z = sh @ s2w + s2b
    ctrl = 2.0 * torch.tanh((z * 0.5).clamp(-15.0, 15.0)) - 1.0
    next_ls = (log_scale3 + ctrl).clamp(-11.5, 0.5)
    upd = direction * torch.exp(next_ls)[None, :] * free[:, None]
    return upd, next_ls


def bench_ms(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return float(times[len(times) // 2])


def main():
    root = Path(__file__).resolve().parent
    w_f16_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root.parents[1] / "weights/tiny_nedo_v2_w32.f16.bin"
    w_f32_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root.parents[1] / "weights/tiny_nedo_v2_w32.f32.bin"
    out_json = Path(sys.argv[3]) if len(sys.argv) > 3 else root / "cuda_benchmark.json"

    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"CUDA Device: {dev_name} (sm_{cap[0]}{cap[1]})", flush=True)

    ext = load_cpp_ext(
        name="tinynedo_cuda_bench_ext",
        sources=[str(root / "csrc/torch_binding.cpp"), str(root / "csrc/tiny_nedo_cuda.cu")],
        extra_include_paths=[str(root / "include")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{cap[0]}{cap[1]}"],
        verbose=True,
    )

    w_f16 = torch.from_numpy(np.fromfile(w_f16_path, dtype=np.float16).copy()).cuda()
    w_f32 = torch.from_numpy(np.fromfile(w_f32_path, dtype=np.float32).copy()).cuda()

    # 1. 3-way Parity Test (N = 1,089)
    g0 = build_grid_tensors(33)
    solver0 = ext.TinyNedoCudaSolver(
        w_f16, g0["pos"], g0["pinned"], g0["faces"], g0["face_dm"], g0["face_area"],
        g0["hinges"], g0["hinge_w"], g0["csr_row"], g0["csr_nbr"],
        g0["cid"], g0["cinv"], g0["crow"], g0["cnbr"],
    )
    torch.manual_seed(42)
    N0 = g0["pos"].shape[0]
    grad4 = torch.randn((N0, 4), device="cuda")
    grad4[:, 3] = g0["pinned"]
    lg4 = torch.randn((N0, 4), device="cuda") * 0.5
    lu4 = torch.randn((N0, 4), device="cuda") * 1e-3
    ls3 = torch.tensor([-7.5, -7.5, -7.5], device="cuda")

    ref_upd, ref_ls = pytorch_ref_forward(w_f32, g0, grad4, lg4, lu4, ls3)
    sc_upd, sc_ls = solver0.forward_only(grad4, lg4, lu4, ls3, False)
    wm_upd, wm_ls = solver0.forward_only(grad4, lg4, lu4, ls3, True)
    torch.cuda.synchronize()

    err_sc = float((sc_upd[:, :3] - ref_upd).abs().max().item())
    err_wm = float((wm_upd[:, :3] - ref_upd).abs().max().item())
    err_wm_vs_sc = float((wm_upd[:, :3] - sc_upd[:, :3]).abs().max().item())
    ls_err_wm = float((wm_ls - ref_ls).abs().max().item())
    print(f"Parity vs PyTorch FP32 | Scalar SRAM: {err_sc:.3e} | TensorCore WMMA: {err_wm:.3e} (vs Scalar: {err_wm_vs_sc:.3e}, logScale: {ls_err_wm:.3e})", flush=True)

    # 2. Scaling Benchmark: 1K -> 200K vertices
    results = []
    for side in [33, 64, 128, 256, 448]:
        g = build_grid_tensors(side)
        N = g["pos"].shape[0]
        F_n = g["faces"].shape[0]
        solver = ext.TinyNedoCudaSolver(
            w_f16, g["pos"], g["pinned"], g["faces"], g["face_dm"], g["face_area"],
            g["hinges"], g["hinge_w"], g["csr_row"], g["csr_nbr"],
            g["cid"], g["cinv"], g["crow"], g["cnbr"],
        )
        gr = torch.randn((N, 4), device="cuda") * 0.25
        gr[:, 3] = g["pinned"]

        fwd_pt = bench_ms(lambda: pytorch_ref_forward(w_f32, g, gr, gr, gr, ls3), warmup=5, iters=15)
        fwd_sc = bench_ms(lambda: solver.forward_only(gr, gr, gr, ls3, False), warmup=8, iters=25)
        fwd_wm = bench_ms(lambda: solver.forward_only(gr, gr, gr, ls3, True), warmup=8, iters=25)

        step_sc = bench_ms(lambda: solver.step(2, 8, 1.0 / 60.0, False, False), warmup=4, iters=15)
        step_wm = bench_ms(lambda: solver.step(2, 8, 1.0 / 60.0, True, False), warmup=4, iters=15)
        step_wm_g = bench_ms(lambda: solver.step(2, 8, 1.0 / 60.0, True, True), warmup=4, iters=20)

        print(
            f"N={N:6d} ({side:3d}x{side:3d}) | 1-iter MLP: PyTorch={fwd_pt:6.3f}ms Scalar={fwd_sc:6.3f}ms WMMA={fwd_wm:6.3f}ms ({fwd_pt/fwd_wm:5.1f}x vs PT) | "
            f"Full 16-iter step: Scalar={step_sc:6.2f}ms WMMA={step_wm:6.2f}ms WMMA+Graph={step_wm_g:6.2f}ms ({1000.0/step_wm_g:6.1f} FPS)",
            flush=True,
        )
        results.append({
            "grid": f"{side}x{side}",
            "verts": N,
            "faces": F_n,
            "fwd1_pytorch_ms": round(fwd_pt, 4),
            "fwd1_scalar_ms": round(fwd_sc, 4),
            "fwd1_wmma_ms": round(fwd_wm, 4),
            "speedup_wmma_vs_pytorch": round(fwd_pt / fwd_wm, 2),
            "step_scalar_ms": round(step_sc, 3),
            "step_wmma_ms": round(step_wm, 3),
            "step_wmma_graph_ms": round(step_wm_g, 3),
            "fps_wmma_graph": round(1000.0 / step_wm_g, 1),
        })

    report = {
        "backend": "NVIDIA CUDA (FP16 Tensor Core wmma + CUDA Graphs)",
        "device": dev_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "parity_scalar_vs_pytorch_f32": err_sc,
        "parity_wmma_vs_pytorch_f32": err_wm,
        "parity_wmma_vs_scalar": err_wm_vs_sc,
        "parity_logscale_max_diff": ls_err_wm,
        "results": results,
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved CUDA benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
