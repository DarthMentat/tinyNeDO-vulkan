"""Fine-tune Tiny-NeDO v3 on soft-body impacts without changing its packed layout."""
import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

import train_tiny_nedo_v2 as v2
import train_tiny_nedo_v3 as v3
from finetune_smoke import export_named_v3_weights, load_from_v3_f32_bin


ROOT = Path(__file__).resolve().parents[1]
STEM = "tiny_nedo_v3_impact_w32"


class ImpactPool:
    """Independent lattices sharing one optimizer scale per scene, as in the playground."""

    def __init__(self, grid, batch, device, local=False):
        self.grid, self.batch, self.device = grid, batch, device
        self.bodies = grid * grid + 1
        self.controllers = self.bodies if local else 1
        self.dt = 1 / 180
        rest, tet, graph = v2.make_tet_topology(4, 4, 4, device=device)
        self.rest = rest - rest.new_tensor([0, 0.5, 0])
        ids = torch.arange(self.bodies, device=device)
        self.tets = (tet + 64 * ids[:, None, None]).reshape(-1, 4)
        edges = self.tets[:, torch.combinations(torch.arange(4, device=device))].reshape(-1, 2)
        clusters = (graph.cluster_id + 8 * ids[:, None]).flatten()
        self.graph = v3.ThreeLevelGraph(v2.TwoLevelGraph(edges, 64 * self.bodies, clusters),
                                        ids.repeat_interleave(8), self.bodies)
        faces = tet[:, torch.combinations(torch.arange(4, device=device), 3)].reshape(-1, 3)
        faces, counts = torch.unique(faces.sort(dim=1).values, dim=0, return_counts=True)
        self.faces = (faces[counts == 1] + 64 * ids[:, None, None]).reshape(-1, 3)
        self.free = rest.new_ones(batch, self.bodies * 64, 1)
        self.reset()

    @torch.no_grad()
    def reset(self):
        B, n = self.batch, self.grid

        def rand(lo, hi):
            return self.rest.new_empty(B).uniform_(lo, hi)

        shapes = self.rest.new_tensor([[.19, .19, .19], [.15, .15, .15], [.24, .11, .13]])
        shape = torch.randint(3, (B,), device=self.device)
        sizes = self.rest.new_full((B, self.bodies, 3), .17)
        sizes[:, -1] = shapes[shape]
        local = self.rest * sizes[:, :, None, :]
        ball = torch.nn.functional.normalize(self.rest, dim=-1) * self.rest.abs().amax(-1, keepdim=True)
        local[shape == 0, -1] = .19 * ball
        corners = local.flatten(1, 2)[:, self.tets]
        dm = (corners[:, :, 1:] - corners[:, :, :1]).transpose(-1, -2)
        self.inv = torch.linalg.inv(dm)
        self.vol = torch.linalg.det(dm).abs() / 6
        core = (corners.mean(2).view(B, self.bodies, -1, 3) * 2 / sizes[:, :, None]).norm(dim=-1) < .52
        young = torch.where(core, 18000., 4800.)
        young[:, -1] = torch.where(core[:, -1], 44000., 22000.)
        nu = torch.full_like(young, .37)
        nu[:, -1] = .36
        self.mu = (young / (2 * (1 + nu))).flatten(1)
        self.lam = (young * nu / ((1 + nu) * (1 - 2 * nu))).flatten(1)
        self.mass = self.rest.new_zeros(B, self.bodies * 64)
        shares = (220 * self.vol / 4).repeat_interleave(4, 1)
        self.mass.scatter_add_(1, self.tets.flatten().expand(B, -1), shares)
        # Deliberately include the minimum mass; a uniform draw rarely hits this regime.
        masses = rand(.25, 3)
        masses[::3] = .25
        self.mass[:, -64:] *= (masses / self.mass[:, -64:].sum(1))[:, None]

        grid = torch.arange(n * n, device=self.device)
        centers = local.new_zeros(B, self.bodies, 3)
        centers[:, :-1, 0] = (grid % n - n // 2) * .24
        centers[:, :-1, 1] = .092
        centers[:, :-1, 2] = (grid // n - n // 2) * .24
        centers[:, -1, 0] = rand(-.09, .09)
        centers[:, -1, 1] = .177 + sizes[:, -1, 1] / 2 + rand(.005, .06)
        centers[:, -1, 2] = rand(-.05, .15)
        self.x = (local + centers[:, :, None]).flatten(1, 2)
        self.v = torch.zeros_like(self.x)
        self.v[:, -64:] = torch.stack([rand(-1, 1), rand(-6, -2), rand(-5, 1)], 1)[:, None]
        self.lg, self.lu = torch.zeros_like(self.x), torch.zeros_like(self.x)
        self.ls = self.rest.new_full((B, self.controllers, 3), math.log(1e-4))
        self.age = 0
        self.prepare()

    @torch.no_grad()
    def contacts(self):
        # Cull whole bodies first. Freeze the closest barycentric coordinates for
        # one substep so forces on the vertex and triangle are equal and opposite.
        x = self.x.view(self.batch, self.bodies, 64, 3)
        lo, hi = x.amin(2), x.amax(2)
        near = (lo[:, :, None] - hi[:, None, :] < .07).all(-1)
        near = near & near.transpose(1, 2)
        near.diagonal(dim1=1, dim2=2).zero_()
        b, u, w = near.nonzero(as_tuple=True)
        tri = self.faces.view(self.bodies, -1, 3)[w]
        p = x[b, u, :, None, :]
        v0, v1, v2_ = self.x[b[:, None, None], tri].unbind(2)
        v0, v1, v2_ = v0[:, None], v1[:, None], v2_[:, None]

        def dot(i, j):
            return (i * j).sum(-1)

        e, f, r = v1 - v0, v2_ - v0, p - v0
        ee, ff, ef = dot(e, e), dot(f, f), dot(e, f)
        er, fr = dot(e, r), dot(f, r)
        det = (ee * ff - ef.square()).clamp_min(1e-16)
        s, t = (ff * er - ef * fr) / det, (ee * fr - ef * er) / det
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
        # Also consider edge/vertex contacts outside the triangle interior.
        best = torch.where(inside, (r - s[..., None] * e - t[..., None] * f).square().sum(-1), torch.inf)
        weights = torch.stack([1 - s - t, s, t], -1)
        for k, (i, j) in enumerate(((v0, v1), (v1, v2_), (v2_, v0))):
            h = j - i
            q = (dot(p - i, h) / dot(h, h).clamp_min(1e-16)).clamp(0, 1)
            dist = (p - i - q[..., None] * h).square().sum(-1)
            edge = torch.stack([1 - q, q, torch.zeros_like(q)], -1).roll(k, -1)
            weights = torch.where((dist < best)[..., None], edge, weights)
            best = torch.minimum(best, dist)
        pair, vertex, face = (best < .07 ** 2).nonzero(as_tuple=True)
        self.batch_id = b[pair]
        self.indices = torch.cat([(64 * u[pair] + vertex)[:, None], tri[pair, face]], 1)
        self.coeff = torch.cat([best.new_ones(len(pair), 1), -weights[pair, vertex, face]], 1)
        delta = self.relative(self.x)
        self.gap = delta.norm(dim=-1)
        self.normal = delta / self.gap.clamp_min(1e-8)[:, None]

    def relative(self, x):
        return (x[self.batch_id[:, None], self.indices] * self.coeff[..., None]).sum(1)

    def project(self, raw):
        disp = raw - self.x
        approach = -(self.relative(disp) * self.normal).sum(-1)
        # Conservative fraction for approaching vertex/triangle pairs, relative
        # to the start of the substep. Vulkan additionally handles edge pairs.
        frac = (.85 * self.gap / approach.clamp_min(1e-12)).clamp(max=1)
        limit = torch.ones_like(self.mass)
        index = self.batch_id[:, None] * limit.size(1) + self.indices
        limit.view(-1).scatter_reduce_(0, index.flatten(), frac.repeat_interleave(4), "amin")
        out = self.x + disp * limit[..., None]
        out[..., 1].clamp_(min=0)
        return out

    @torch.no_grad()
    def prepare(self):
        self.contacts()
        self.pred = self.x + self.dt * math.exp(-.26 * self.dt) * self.v
        self.pred[..., 1] -= 9.81 * self.dt ** 2
        self.candidate = self.project(self.pred)

    def energies(self, x):
        energy = (.5 / self.dt**2 * self.mass * (x - self.pred).square().sum(-1)).sum(1)
        energy += v2.batched_tet_elastic(x, self.tets, self.inv, self.vol, self.mu, self.lam)
        floor, load = v2.batched_contact_potential(x[..., 1], .009, 28000.)
        floor += v2.batched_friction(x - self.x, x.new_tensor([0, 1, 0]), .65 * load.detach(), .01 * self.dt)
        return (energy + floor.sum(1)).scatter_add(0, self.batch_id, self.pair_energy(x))

    def pair_energy(self, x):
        rel = self.relative(x - self.x)
        gap = self.gap + (self.normal * rel).sum(-1)
        contact, load = v2.batched_contact_potential(gap, .009, 18000.)
        contact += v2.batched_friction(rel, self.normal, .65 * load.detach(), .01 * self.dt)
        return contact

    def flight_loss(self, raw):
        # A shot clear of all contacts should track the damped ballistic center,
        # even when the rest of the scene is moving or its own shape oscillates.
        with torch.no_grad():
            clearance = self.pred[:, -64:, 1].amin(1)
            gap = self.gap + (self.normal * self.relative(self.pred - self.x)).sum(-1)
            shot = (self.indices >= self.grid**2 * 64).any(1)
            clearance.scatter_reduce_(0, self.batch_id[shot], gap[shot], "amin")
        mass = self.mass[:, -64:, None]
        shift = (mass * (raw[:, -64:] - self.pred[:, -64:])).sum(1) / mass.sum(1)
        return (shift.square().sum(1) * (clearance > .012)).mean() / self.dt**2

    @torch.no_grad()
    def advance(self, raw, iterations):
        projected = self.project(raw)
        self.lu = projected - self.candidate
        self.candidate = projected
        self.age += 1
        if self.age == 32 * iterations:
            self.reset()
        elif self.age % iterations == 0:
            self.v = (self.candidate - self.x) / self.dt
            self.x = self.candidate
            self.prepare()


@torch.no_grad()
def evaluate(out, stem=STEM, label="impact"):
    """Compare first-substep residuals on identical, independently seeded problems."""
    torch.manual_seed(5801)
    random.seed(5801)
    dev = v3.DEVICE
    models = {}
    for name, path in (("v3", ROOT / "weights/tiny_nedo_v3_w32.f32.bin"), (label, out / f"{stem}.f32.bin")):
        models[name] = v3.TinyNeDOv3().to(dev).eval()
        load_from_v3_f32_bin(models[name], path)
    report = {}
    for kind, n, depth, box in (("cloth", 40, 1, False), ("cloth", 64, 1, False),
                                ("cloth", 20, 2, False), ("cloth", 32, 1, True), ("tet", 7, 7, False)):
        pool = v3.upgrade_pool_graph_to_v3(v2.BatchedSimPool(kind, 8, n, n, depth, box, dev), depth)
        name = f"{kind}_{n}x{n}x{depth}" + ("_box" if box else "")
        row = {}
        initial = (pool.cached_grad * pool.free_f).norm(dim=(1, 2)).clamp_min(1e-12)
        for model_name, net in models.items():
            x, lg, lu, ls = pool.candidate, pool.last_grad, pool.last_update, pool.log_scale
            g = pool.cached_grad
            for it in range(1, 7):
                upd, lg, ls, _ = net(g, lg, lu, ls, pool.free_f, pool.graph)
                nxt = pool.dat_and_sdf_project(x, x + upd)
                lu, x = nxt - x, nxt
                g = pool.compute_grads(x)
                if it in (4, 6):
                    ratio = (g * pool.free_f).norm(dim=(1, 2)) / initial
                    row[f"{model_name}_it{it}"] = round(ratio.mean().item(), 6)
        report[name] = row
        print(name, row, flush=True)
    (out / f"benchmark_{label}_residuals.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def train(args, native=None, stem=STEM):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = v3.DEVICE
    model = v3.TinyNeDOv3().to(dev)
    load_from_v3_f32_bin(model, ROOT / "weights/tiny_nedo_v3_w32.f32.bin")
    # Adapt the shared step size and local directions without changing the
    # mesh encoder or multigrid block.
    model.requires_grad_(False)
    reference = copy.deepcopy(model)
    model.scale_head.requires_grad_(True)
    model.direction_head.requires_grad_(True)
    opt = torch.optim.AdamW([
        {"params": model.scale_head.parameters(), "lr": args.lr},
        {"params": model.direction_head.parameters(), "lr": args.lr / 4},
    ], weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 10)
    impacts = [ImpactPool(n, 6, dev, local=native is not None and native.local) for n in (2, 4, 6)]
    replay = [v3.upgrade_pool_graph_to_v3(v2.BatchedSimPool(kind, batch, n, n, depth, box, dev), depth)
              for kind, batch, n, depth, box in (("cloth", 2, 48, 1, False), ("cloth", 4, 24, 2, False),
                                                 ("cloth", 4, 28, 1, True), ("tet", 6, 6, 6, False))]
    print(f"Training on {dev}, {args.steps} updates", flush=True)
    for step in range(1, args.steps + 1):
        impact = step % 3 != 0
        recorded = native is not None and step % 3 == 1
        if recorded:
            loss = native.loss(model, reference)
        elif impact:
            pool = random.choice(impacts)
            x = pool.candidate.detach().requires_grad_()
            grad, = torch.autograd.grad(pool.energies(x).sum(), x)
            update, lg, ls, rms = model(grad, pool.lg, pool.lu, pool.ls, pool.free, pool.graph)
            raw = pool.candidate + update
            norm = (x.size(1) * rms.squeeze(-1) * ls.exp().mean(-1)).mean(1).detach()
            loss = (pool.energies(raw) / norm.clamp_min(1e-12)).mean() + 20 * pool.flight_loss(raw)
        else:
            pool = random.choice(replay)
            state = (pool.cached_grad, pool.last_grad, pool.last_update, pool.log_scale, pool.free_f, pool.graph)
            update, lg, ls, rms = model(*state)
            n_free = pool.free_f.sum((1, 2))
            raw = pool.candidate + update
            norm = (n_free * rms.flatten() * ls.exp().mean(-1).flatten()).detach()
            loss = (pool.energies(raw) / norm.clamp_min(1e-12)).mean()
            target, _, target_ls, _ = reference(*state)
            anchor = 50 if native is not None else 10
            loss += anchor * (ls - target_ls).square().mean()
            loss += anchor * ((update - target) / target_ls.exp()).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            if impact and not recorded:
                pool.lg, pool.ls = lg, ls.detach()
                pool.advance(raw, 4 if pool.grid == 2 else 6)
            elif not impact:
                result = pool.dat_and_sdf_project(pool.candidate, raw)
                pool.last_grad, pool.last_update, pool.log_scale = lg, result - pool.candidate, ls.detach()
                pool.candidate = result
                pool.iter_idx[0] += 1
                if pool.iter_idx[0] == 6:
                    pool.step_idx[0] += 1
                    slots = list(range(pool.B))
                    if pool.step_idx[0] == 12:
                        pool.reset_slots(slots, max_horizon=1)
                    else:
                        pool.v = (result - pool.x) / pool.dt.unsqueeze(-1)
                        pool.x = result.clone()
                        pool.prepare_slots(slots)
                else:
                    pool.cached_grad = pool.compute_grads(result)
        if step % 100 == 0 or step == args.steps:
            print(f"step {step}: loss {loss.item():.5g}", flush=True)
    export_named_v3_weights(model, args.out, stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4800)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, default=Path("tiny_nedo_impact_out"))
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate an existing export in --out")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.lr < 1:
        parser.error("require positive steps and 0 < lr < 1")
    if not args.evaluate_only:
        train(args)
    evaluate(args.out)
