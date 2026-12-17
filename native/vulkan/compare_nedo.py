"""Replay test_parity_vulkan --nedo-scenes launches with upstream NeDO on CUDA."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch
import trimesh

from nedo.config import PhysicsConfig, SolverConfig, TetMaterial, load_checkpoint
from nedo.energy import TetEnergy
from nedo.model import TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver import Solver
from nedo.state import Control, History, State

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
from finetune_smoke import load_from_v3_f32_bin
from train_tiny_nedo_v2 import TwoLevelGraph
from train_tiny_nedo_v3 import ThreeLevelGraph, TinyNeDOv3


class Launch:
    def __init__(self, path):
        with path.open("rb") as f:
            def read(*shape, dtype="<f4"):
                return np.fromfile(f, dtype, int(np.prod(shape))).reshape(shape)

            if f.read(8) != b"TNJELLY1":
                raise ValueError(f"Invalid playground snapshot: {path}")
            n, t, c = map(int, read(3, dtype="<u4"))
            self.gravity, self.damping, self.radius, self.contact, self.floor, self.friction, self.query = (
                map(float, read(7)))
            self.x = read(n, 4)
            self.v = read(n, 4)[:, :3]
            rest = read(n, 4)
            np.testing.assert_array_equal(rest[:, 3], np.arange(n) // 64)
            self.rest = rest[:, :3]
            self.tets = read(t, 4, dtype="<i4")
            self.mat = read(t, 4)
            self.dm = read(t, 3, 4)[:, :, :3]
            self.cluster = read(n, dtype="<i4")
            self.super_id = read(c, dtype="<i4")
            self.native = {}
            for i in range(5):
                hz, iters = map(int, read(2, dtype="<u4"))
                key = ("warm" if i == 0 else "native", hz, iters)
                self.native[key] = read(3 * hz // 2, n, 4)[:, :, :3]
            if f.read(1):
                raise ValueError(f"Unexpected trailing bytes: {path}")

    def model(self, physics):
        builder = TetModelBuilder(cuda(self.rest), cuda(self.tets))
        model = builder.build(TetMaterial(friction=self.friction), physics)
        torch.testing.assert_close(model.tet_volume, cuda(self.mat[:, 0]), rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(model.tet_dm_inverse, cuda(self.dm), rtol=1e-5, atol=1e-5)
        model.vertex_mass = cuda(self.x[:, 3])
        model.tet_volume = cuda(self.mat[:, 0])
        model.tet_dm_inverse = cuda(self.dm)
        # The projectile template is centered at the origin. Keep it clear of
        # the grid when NeDO computes its optional rest-space contact exclusions.
        model.rest[-64:] = cuda(self.x[-64:, :3])
        return model

    def elasticity(self, solver):
        # NeDO supports one Poisson ratio per TetEnergy. Compose its gradient
        # twice, with the same inertia/contact term and disjoint tet sets.
        model = solver.model
        energy = solver.energy.base
        shot = self.tets[:, 0] >= len(self.x) - 64
        for mask, nu in ((~shot, .37), (shot, .36)):
            material = TetMaterial(young_modulus=4800, poisson_ratio=nu, lame_shift=False)
            mu, lam = material.lame
            scale = self.mat[mask, 1] / mu
            np.testing.assert_allclose(scale * lam, self.mat[mask, 2], rtol=1e-6)
            ids = cuda(mask)
            energy.model = replace(model, tet_material=material, tets=model.tets[ids],
                                   tet_volume=model.tet_volume[ids], tet_dm_inverse=model.tet_dm_inverse[ids],
                                   tet_stiffness_scale=cuda(scale))
            layer = TetEnergy(energy)
            energy.model = model
            energy = layer
        solver.energy = energy


def cuda(array):
    return torch.as_tensor(np.ascontiguousarray(array), device="cuda")


class TinyAdapter(torch.nn.Module):
    """Use v3 in NeDO's iteration loop, including NeDO's projected update history."""

    width = 32

    def __init__(self, launch, model, local):
        super().__init__()
        self.local = local
        self.net = TinyNeDOv3()
        load_from_v3_f32_bin(self.net, ROOT / "weights/tiny_nedo_v3_w32.f32.bin")
        fine = TwoLevelGraph(model.graph_edges, len(launch.x), cuda(launch.cluster))
        self.graph = ThreeLevelGraph(fine, cuda(launch.super_id), int(launch.super_id.max()) + 1)

    def initial_history(self, positions):
        history = History.zeros(positions, self.net.initial_scale)
        if self.local:
            history.log_scale = history.log_scale.repeat(1, positions.size(1) // 64, 1)
        return history

    def forward(self, *, gradient, history, pinned, graph):
        dx, raw, scale, _ = self.net(gradient, history.last_gradient, history.last_update,
                                     history.log_scale, (~pinned)[None, :, None].float(), self.graph)
        return dx, History(raw, dx, scale)


def replay(launch, network, hz, iters, example=False, local=False):
    if example:
        physics = PhysicsConfig(dt=1 / hz)
        config = SolverConfig(iterations=iters, dat=True, reuse_contacts=True, query_radius=.005,
                              rest_exclusion_radius=.0025, collision_backend="counting")
    else:
        # NeDO uses k * penetration^2 / radius; Vulkan uses 3*k * penetration^2.
        r = launch.radius
        physics = PhysicsConfig(dt=1 / hz, gravity=launch.gravity, damping_rate=launch.damping,
                                body_contact_radius=r, body_contact_stiffness=3 * r * launch.floor,
                                cloth_contact_radius=r, cloth_contact_stiffness=3 * r * launch.contact)
        config = SolverConfig(iterations=iters, dat=True, reuse_contacts=True, query_radius=launch.query,
                              initialization="gravity", collision_backend="counting")
    model = launch.model(physics)
    if network is None:
        network = TinyAdapter(launch, model, local).cuda().eval()
    ground = trimesh.creation.box(extents=[40, 2, 40])
    ground.apply_translation([0, -1, 0])
    floor = cuda(ground.vertices.astype(np.float32))
    control = Control(floor, floor)
    solver = Solver(model, network, cuda(ground.faces), config=config)
    launch.elasticity(solver)
    state = State(cuda(launch.x[:, :3]), cuda(launch.v))
    frames = []
    scales = []
    for _ in range(3 * hz // 2):
        solver.step(state, control, compute_energy=False)
        frames.append(state.positions.clone())
        scales.append(state.history.log_scale.clone())
    return torch.stack(frames).cpu().numpy(), torch.stack(scales).exp().cpu().numpy()


def measure(launch, frames, hz, damping):
    if not np.isfinite(frames).all():
        raise FloatingPointError("Non-finite trajectory")
    mass = launch.x[:, 3].astype(np.float64).reshape(-1, 64)
    mass /= mass.sum(axis=1, keepdims=True)
    centers = np.einsum("fbvc,bv->fbc", frames.reshape(len(frames), -1, 64, 3), mass)
    late = 2 * hz // 3 - 1
    velocity = np.diff(centers, axis=0) * hz
    speed = np.linalg.norm(velocity, axis=2)
    peak = late + speed[late:, -1].argmax()
    # Check vertical momentum balance only when the shot clears the entire grid.
    gap = frames[:, -64:, 1].min(1) - frames[:, :-64, 1].max(1)
    airborne = (gap > .02) & (frames[:, -64:, 1].min(1) > .02)
    free = airborne[1:-1] & airborne[2:] & (np.arange(3, len(frames) + 1) > 2 * hz // 3)
    vy = velocity[:, -1, 1]
    excess = (vy[1:] - np.exp(-damping / hz) * vy[:-1]) * hz + launch.gravity
    return dict(shot_mps=speed[peak, -1], peak_s=(peak + 2) / hz,
                grid_mps=speed[late:, :-1].max(),
                drift_m=np.linalg.norm(centers[:, :-1] - centers[0, :-1], axis=2).max(),
                late_height_m=centers[late + 1:, -1, 1].max(),
                free_steps=free.sum(), excess_up_mps2=excess[free].max() if free.any() else None,
                min_y=frames[:, :, 1].min(), end_mps=speed[-hz // 6:, -1].mean())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    cases = ["light", "heavy", "grid9", "grid10"]
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    parser.add_argument("--trials", type=int, default=1, help="CUDA trials at 180 Hz / 6 iterations")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    weights = load_checkpoint(args.checkpoint)
    network = LearnedOptimizer(**weights["config"]["network"]).cuda().eval()
    network.load_state_dict(weights["network"])
    for name in args.cases:
        launch = Launch(args.directory / f"{name}.bin")
        rows = []

        def record(engine, hz, iters, frames, scales=None, trial=1):
            damping = 0 if engine.endswith("example") else launch.damping
            row = dict(case=name, trial=trial, engine=engine, hz=hz, iterations=iters,
                       **measure(launch, frames, hz, damping))
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            rows.append(row)
            if scales is not None and trial == 1:
                np.savez(args.directory / f"{name}-{engine}-{hz}-{iters}.npz", positions=frames, scales=scales)

        for key, frames in launch.native.items():
            record(*key, frames)
        for trial in range(1, args.trials + 1):
            for engine, net, local in (("nedo", network, False), ("v3-fp32", None, False), ("v3-local", None, True)):
                record(engine, 180, 6, *replay(launch, net, 180, 6, local=local), trial=trial)
        for hz, iters in ((180, 15), (300, 6), (300, 15)):
            record("nedo", hz, iters, *replay(launch, network, hz, iters))
        record("example", 300, 15, *replay(launch, network, 300, 15, example=True))
        record("v3-fp32", 300, 15, *replay(launch, None, 300, 15))
        record("v3-example", 300, 15, *replay(launch, None, 300, 15, example=True))
        with (args.directory / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
