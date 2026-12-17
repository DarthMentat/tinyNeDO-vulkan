"""Train a v3-layout candidate on Vulkan trajectories and live cloth/tet replay."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import finetune_impact as impact
import train_tiny_nedo_v2 as v2
import train_tiny_nedo_v3 as v3

STEM = "tiny_nedo_v4_w32"


def read_replay(path, device, local=False):
    """Read fixed-topology segments. Never include dormant projectile slots in pooling."""
    graphs = {}
    with path.open("rb") as f:
        def read(count, dtype="<u4"):
            a = np.fromfile(f, dtype=dtype, count=count)
            if a.size != count:
                raise ValueError("Truncated Vulkan replay")
            return a

        magic = b"TNREPL05" if local else b"TNREPL04"
        if f.read(8) != magic:
            raise ValueError(f"Expected a {magic.decode()} Vulkan replay")
        while True:
            tag = f.read(4)
            if tag == b"DONE":
                if f.read(1):
                    raise ValueError("Unexpected data after Vulkan replay")
                return
            if len(tag) != 4:
                raise ValueError("Missing Vulkan replay trailer")
            case = int.from_bytes(tag, "little")
            stage, n, c, edges, steps, iters = read(6).tolist()
            scales = int(read(1)[0]) if local else 1
            # Mixed cloth/solid captures keep one scene controller; every
            # playground segment must contain a history for each active solid.
            mixed = case % 8 == 7
            if local and ((mixed and (iters != 10 or scales != 1)) or (not mixed and scales * 64 != n)):
                raise ValueError(f"Invalid body scale count in case {case}, stage {stage}")
            if not (0 < c <= n <= 10000 and 0 < steps <= 270 and n <= edges <= n*64 and iters in (6, 10)):
                raise ValueError(f"Invalid dimensions in case {case}, stage {stage}")
            rows, neighbors, clusters, supers = read(n+1), read(edges), read(n), read(c)
            if (rows[0] or rows[-1] != edges or (rows[1:] <= rows[:-1]).any() or neighbors.max() >= n
                    or clusters.max() != c - 1 or supers.max() >= c or (iters == 6 and n % 64)):
                raise ValueError(f"Invalid graph in case {case}, stage {stage}")
            key = tuple(a.tobytes() for a in (rows, neighbors, clusters, supers))
            if key not in graphs:
                src = np.repeat(np.arange(n), np.diff(rows).astype(np.int64))
                pairs = torch.as_tensor(np.stack((src, neighbors), axis=1), device=device)
                graph = v2.TwoLevelGraph(pairs, n, torch.tensor(clusters, dtype=torch.long, device=device))
                graphs[key] = v3.ThreeLevelGraph(graph, torch.tensor(supers), int(supers.max()) + 1)
            start = 1 + 3 * scales
            data = read(steps * (start + n*20), "<f4").reshape(steps, -1)
            iteration = data[:, 0].view("<u4").copy()
            mass = data[:, start:].reshape(steps, 5, n, 4)[:, -1, :, 3]
            if not np.isfinite(data[:, 1:]).all() or (iteration >= iters).any() or (mass <= 0).any():
                raise ValueError(f"Invalid state in case {case}, stage {stage}")
            data[:, 0] = iteration
            yield graphs[key], torch.from_numpy(data).to(device), iters


def momentum_loss(update, gradient, mass, scale):
    # Internal forces cancel in the sum over a solid. With external forces
    # frozen, -dt^2 * sum(g) / M is the missing center-of-mass displacement.
    # Bound contact outliers rather than copying an unstable v3 trajectory.
    def sum_body(x):
        return x.reshape(x.size(0), -1, 64, x.size(-1)).sum(2)

    residual = (sum_body(mass * update) + sum_body(gradient) / 180**2) / sum_body(mass)
    error = F.smooth_l1_loss(residual / scale, torch.zeros_like(residual), beta=.1, reduction="none")
    return error.mean() + error[:, -1].mean()


class NativeReplay:
    def __init__(self, path, device, local=False):
        self.local = local
        self.segments = list(read_replay(path, device, local))
        if not self.segments:
            raise ValueError("Empty Vulkan replay")
        self.batches = []
        print(f"Loaded {len(self.segments)} segments, {sum(len(d) for _, d, _ in self.segments)} native states",
              flush=True)

    def loss(self, model, reference):
        if not self.batches:
            for graph, data, iters in self.segments:
                for indices in torch.randperm(len(data), device=data.device).split(8):
                    self.batches.append((graph, data, iters, indices))
            random.shuffle(self.batches)
        graph, data, iters, indices = self.batches.pop()
        batch = data[indices]
        start = batch.size(1) - graph.fine.num_verts * 20
        ls = batch[:, 1:start].reshape(len(batch), -1, 3)
        grad, last, prev, x, end = batch[:, start:].reshape(len(batch), 5, -1, 4).unbind(1)
        free = 1 - grad[..., 3:]
        state = grad[..., :3], last[..., :3], prev[..., :3], ls, free, graph
        update, g, next_ls, _ = model(*state)
        original, _, ref_ls, _ = reference(*state)
        scale = ref_ls.exp()
        vertex_scale = scale.repeat_interleave(64, dim=1) if scale.size(1) > 1 else scale
        anchor = (next_ls - ref_ls).square().mean() + ((update - original) / vertex_scale).square().mean()
        if iters == 6:
            return anchor + momentum_loss(update, g, end[..., 3:], scale)
        # Distill the remaining projected, ten-iteration displacement, including
        # the playground guard. Mixed cloth/tet scenes use the normal integrator.
        delta = (end[..., :3] - x[..., :3]) * free
        error = F.smooth_l1_loss(update / vertex_scale, delta / vertex_scale, beta=.25, reduction="none")
        return anchor + .5 * (error.mean() + error[:, -64:].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--steps", type=int, default=12168)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=4319)
    parser.add_argument("--local", action="store_true", help="Train the v5 experiment with body-local RMS and step sizes")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    label = "v5" if args.local else "v4"
    stem = "tiny_nedo_v5_w32" if args.local else STEM
    if args.out is None:
        args.out = Path(f"tiny_nedo_{label}_out")
    if not args.evaluate_only:
        if args.replay is None or args.steps < 1 or not 0 < args.lr < 1:
            parser.error("require --replay, positive steps and 0 < lr < 1")
        impact.train(args, NativeReplay(args.replay, v3.DEVICE, args.local), stem)
    impact.evaluate(args.out, stem, label)
