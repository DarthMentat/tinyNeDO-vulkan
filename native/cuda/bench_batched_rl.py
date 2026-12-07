#!/usr/bin/env python3
"""
Tiny-NeDO v3 — Batched Multi-Environment CUDA Tensor-Core RL Benchmark (B = 1..1024)
====================================================================================
Benchmarks parallel deformable cloth-folding RL environments inside ONE CUDA Graph:
  - Grid sizes: 16x16 (256 verts/env, standard SoftGym/Isaac cloth-folding grid)
                and 24x24 (576 verts/env)
  - Batch sizes: B = 1, 16, 64, 128, 256, 512, 1024 parallel environments
  - Verifies strict per-environment isolation (action in env 0 causes 0.0 change in env 1)
  - Reports real GPU wall time (ms) and deformable env-steps / second!
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load as load_cpp_ext


def build_3level_grid(side: int, device="cuda"):
    nx = ny = side
    N = nx * ny
    dx = 0.6 / (nx - 1)
    dy = 0.6 / (ny - 1)
    area = 0.5 * dx * dy
    density = 0.28
    kb = 1.2e-4

    xs = np.linspace(-0.3, 0.3, nx, dtype=np.float32)
    zs = np.linspace(-0.3, 0.3, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pos = np.zeros((N, 4), dtype=np.float32)
    pos[:, 0] = gx.ravel()
    pos[:, 1] = 0.03  # resting flat on manipulation table (y = 0)
    pos[:, 2] = gz.ravel()
    pos[:, 3] = density * dx * dy

    grip_v0, grip_v1 = 0, nx - 1
    target_v0, target_v1 = (ny - 1) * nx, ny * nx - 1
    pinned = np.zeros(N, dtype=np.float32)
    pinned[grip_v0] = 1.0
    pinned[grip_v1] = 1.0

    jj, ii = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (jj * nx + ii).ravel()
    b, c, d = a + 1, a + nx, a + nx + 1
    # Both right-angle triangles have orthogonal edges of length (dy, dx) -> exact zero rest stress!
    # Tri 1: [a, c, b] => ea = (0,0,+dy), eb = (+dx,0,0)
    # Tri 2: [d, b, c] => ea = (0,0,-dy), eb = (-dx,0,0)
    faces = np.concatenate([
        np.stack([a, c, b, np.zeros_like(a)], axis=1),
        np.stack([d, b, c, np.zeros_like(a)], axis=1),
    ], axis=0).astype(np.int32)
    face_area = np.full(faces.shape[0], area, dtype=np.float32)
    face_dm = np.tile(np.array([1.0 / dy, 0.0, 0.0, 1.0 / dx], dtype=np.float32), (faces.shape[0], 1))
    hinges = np.stack([a, d, c, b], axis=1).astype(np.int32)
    hinge_w = np.full(hinges.shape[0], kb * 3.0 * (dx * dx + dy * dy) / (2.0 * area), dtype=np.float32)

    def grid_csr(gx_n, gy_n, diag=True):
        M = gx_n * gy_n
        ul, vl = [np.arange(M)], [np.arange(M)]
        offsets = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        if diag:
            offsets += [(1, -1), (-1, 1), (1, 1), (-1, -1)]
        j0, i0 = np.arange(gy_n)[:, None], np.arange(gx_n)[None, :]
        for dj, di in offsets:
            j1, i1 = j0 + dj, i0 + di
            m = (j1 >= 0) & (j1 < gy_n) & (i1 >= 0) & (i1 < gx_n)
            ul.append((j0 * gx_n + i0)[m])
            vl.append((j1 * gx_n + i1)[m])
        u, v = np.concatenate(ul), np.concatenate(vl)
        ord_i = np.lexsort((v, u))
        u, v = u[ord_i], v[ord_i]
        row = np.zeros(M + 1, dtype=np.int32)
        row[1:] = np.cumsum(np.bincount(u, minlength=M))
        return row, v.astype(np.int32)

    csr_row, csr_nbr = grid_csr(nx, ny, diag=True)
    cnx, cny = (nx + 3) // 4, (ny + 3) // 4
    C1 = cnx * cny
    jv, iv = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    cid = ((jv // 4) * cnx + (iv // 4)).ravel().astype(np.int32)
    cinv = 1.0 / np.maximum(np.bincount(cid, minlength=C1).astype(np.float32), 1.0)
    crow, cnbr = grid_csr(cnx, cny, diag=True)

    snx, sny = (cnx + 3) // 4, (cny + 3) // 4
    C2 = snx * sny
    jc, ic = np.meshgrid(np.arange(cny), np.arange(cnx), indexing="ij")
    sid = ((jc // 4) * snx + (ic // 4)).ravel().astype(np.int32)
    sinv = 1.0 / np.maximum(np.bincount(sid, minlength=C2).astype(np.float32), 1.0)
    srow, snbr = grid_csr(snx, sny, diag=True)

    to_t = lambda arr: torch.from_numpy(arr).to(device)
    return dict(
        rest_pos=to_t(pos), rest_pinned=to_t(pinned), faces=to_t(faces), face_dm=to_t(face_dm),
        face_area=to_t(face_area), hinges=to_t(hinges), hinge_w=to_t(hinge_w),
        csr_row=to_t(csr_row), csr_nbr=to_t(csr_nbr),
        cid=to_t(cid), cinv=to_t(cinv), crow=to_t(crow), cnbr=to_t(cnbr),
        sid=to_t(sid), sinv=to_t(sinv), srow=to_t(srow), snbr=to_t(snbr),
        grip_v0=grip_v0, grip_v1=grip_v1, target_v0=target_v0, target_v1=target_v1,
    )


def main():
    root = Path(__file__).resolve().parent
    w_path = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    cap = torch.cuda.get_device_capability(0)
    dev_name = torch.cuda.get_device_name(0)
    print(f"Batched RL CUDA Device: {dev_name} (sm_{cap[0]}{cap[1]})", flush=True)

    ext = load_cpp_ext(
        name="tinynedo_batched_rl_ext",
        sources=[str(root / "csrc/torch_binding_batched.cpp"), str(root / "csrc/tiny_nedo_batched_cuda.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{cap[0]}{cap[1]}"],
        verbose=False,
    )

    w_f16 = torch.from_numpy(np.fromfile(w_path, dtype=np.float16).copy()).cuda()
    use_l2 = w_f16.numel() == 13384
    print(f"Loaded weights: {w_path.name} ({w_f16.numel()} half, 3-level={use_l2})", flush=True)

    # 1. Isolation & Reward Sanity Check (B=4)
    g16 = build_3level_grid(16)
    env4 = ext.BatchedTinyNedoEnv(
        4, w_f16, g16["rest_pos"], g16["rest_pinned"], g16["faces"], g16["face_dm"], g16["face_area"],
        g16["hinges"], g16["hinge_w"], g16["csr_row"], g16["csr_nbr"],
        g16["cid"], g16["cinv"], g16["crow"], g16["cnbr"],
        g16["sid"], g16["sinv"], g16["srow"], g16["snbr"],
        g16["grip_v0"], g16["grip_v1"], g16["target_v0"], g16["target_v1"],
        1, 6, 1.0 / 60.0, use_l2,
    )
    act = torch.zeros((4, 6), device="cuda")
    act[0] = torch.tensor([0.0, 0.02, 0.03, 0.0, 0.02, 0.03], device="cuda")  # fold cloth forward in env 0 ONLY
    pos4_s1, _ = env4.step(act, True)
    torch.cuda.synchronize()
    bleed_s1 = float((pos4_s1[1] - pos4_s1[2]).abs().max().item())
    for _ in range(9):
        pos4, rew4 = env4.step(act, True)
    torch.cuda.synchronize()
    bleed_rew = abs(float(rew4[1]) - float(rew4[2]))
    moved = float((pos4[0] - pos4[1]).abs().max().item())
    print(f"Isolation check: step1_pos_diff={bleed_s1:.3e}, step10_rew_diff={bleed_rew:.3e}, env0_fold_disp={moved:.4f}m, rewards={[round(float(r), 4) for r in rew4]}", flush=True)
    assert bleed_s1 < 1e-6 and bleed_rew < 1e-4 and moved > 0.05 and float(rew4[0]) > float(rew4[1]), "Isolation or fold reward failed!"

    # 2. Batched Throughput Scaling: B = 1 .. 1024 on 16x16 (256v) & 24x24 (576v)
    results = []
    for side in (16, 24):
        g = build_3level_grid(side)
        for B in (1, 16, 64, 128, 256, 512, 1024):
            if side == 24 and B > 512:
                continue
            env = ext.BatchedTinyNedoEnv(
                B, w_f16, g["rest_pos"], g["rest_pinned"], g["faces"], g["face_dm"], g["face_area"],
                g["hinges"], g["hinge_w"], g["csr_row"], g["csr_nbr"],
                g["cid"], g["cinv"], g["crow"], g["cnbr"],
                g["sid"], g["sinv"], g["srow"], g["snbr"],
                g["grip_v0"], g["grip_v1"], g["target_v0"], g["target_v1"],
                1, 6, 1.0 / 60.0, use_l2,
            )
            acts = torch.randn((B, 6), device="cuda") * 0.015
            # Warmup + CUDA Graph capture
            for _ in range(8):
                env.step(acts, True)
            torch.cuda.synchronize()

            times = []
            for _ in range(30):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                env.step(acts, True)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            times.sort()
            med_ms = float(times[len(times) // 2])
            env_steps_per_sec = (B * 1000.0) / med_ms
            total_verts = B * side * side
            print(
                f"Grid={side:2d}x{side:2d} ({side*side:3d}v) | B={B:4d} ({total_verts:7d} total v) | "
                f"CUDA Graph={med_ms:6.2f} ms | Throughput={env_steps_per_sec:10,.0f} env-steps/s",
                flush=True,
            )
            results.append({
                "grid": f"{side}x{side}",
                "verts_per_env": side * side,
                "num_envs": B,
                "total_verts": total_verts,
                "step_ms": round(med_ms, 3),
                "env_steps_per_sec": round(env_steps_per_sec, 1),
            })

    report = {
        "backend": "NVIDIA CUDA Batched Multi-Env RL (Tiny-NeDO v3 3-Level + FP16 WMMA + CUDA Graphs)",
        "device": dev_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "isolation_diff": bleed_s1,
        "isolation_reward_diff": bleed_rew,
        "results": results,
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved Batched RL benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
