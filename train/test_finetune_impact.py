import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import train_tiny_nedo_v2 as v2
import train_tiny_nedo_v3 as v3
from finetune_impact import ImpactPool
from train_tiny_nedo_v4 import momentum_loss, read_replay


class ImpactTests(unittest.TestCase):
    def setUp(self):
        self.pool = ImpactPool(1, 1, torch.device("cpu"))
        self.pool.x[..., 1] += .4
        self.pool.v.zero_()

    def test_contact_transfers_force_and_truncates_motion(self):
        p = self.pool
        p.x[:, 64:] = p.x[:, :64] + torch.tensor([0, .175, 0])
        p.contacts()
        p.pred = p.x.clone()
        x = p.x.clone().requires_grad_()
        grad, = torch.autograd.grad(p.pair_energy(x).sum(), x)
        lower, upper = grad.view(2, 64, 3).sum(1)
        self.assertGreater(lower[1].item(), 1)
        torch.testing.assert_close(lower, -upper, atol=1e-4, rtol=1e-5)
        raw = p.x.clone()
        raw[:, 64:, 1] -= .05
        out = p.project(raw)
        self.assertGreater(out[0, 64:, 1].min(), out[0, :64, 1].max())
        self.assertEqual(p.flight_loss(raw).item(), 0)

    def test_free_flight_penalizes_translation_not_deformation(self):
        p = self.pool
        p.x[:, 64:, 1] += 1
        p.prepare()
        raw = p.pred.clone()
        raw[:, 64:, 0] += p.dt
        torch.testing.assert_close(p.flight_loss(raw), torch.tensor(1.))
        torch.testing.assert_close(p.project(raw), raw)
        raw = p.pred.clone()
        raw[:, 64, 0] += .01
        raw[:, 65, 0] -= .01 * p.mass[:, 64] / p.mass[:, 65]
        self.assertLess(p.flight_loss(raw).item(), 1e-10)


class NativeReplayTests(unittest.TestCase):
    def test_local_forward_matches_independent_solids(self):
        torch.manual_seed(41)
        model = v3.TinyNeDOv3()
        pool = ImpactPool(1, 2, "cpu", local=True)
        _, _, graph = v2.make_tet_topology(4, 4, 4, device="cpu")
        single = v3.ThreeLevelGraph(graph, torch.zeros(8, dtype=torch.long), 1)
        grad = torch.randn_like(pool.x)
        grad[:, 64:] *= 100
        pool.free[:, 65] = 0
        pool.ls[:, 1, :] += 1
        last = torch.randn_like(grad)
        prev = torch.randn_like(grad) * 1e-4
        together = model(grad, last, prev, pool.ls, pool.free, pool.graph)
        apart = model(grad.reshape(4, 64, 3), last.reshape(4, 64, 3), prev.reshape(4, 64, 3),
                      pool.ls.reshape(4, 1, 3), pool.free.reshape(4, 64, 1), single)
        for grouped, individual in zip(together, apart):
            torch.testing.assert_close(grouped.reshape_as(individual), individual, atol=1e-7, rtol=1e-5)

    def test_local_replay_requires_all_active_scales(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "local.bin"
            header = np.array([0, 0, 128, 2, 128, 1, 6, 1], "<u4")
            path.write_bytes(b"TNREPL05" + header.tobytes())
            with self.assertRaisesRegex(ValueError, "scale count"):
                list(read_replay(path, "cpu", local=True))
            with self.assertRaisesRegex(ValueError, "TNREPL04"):
                list(read_replay(path, "cpu"))

    def test_body_momentum_cannot_cancel_across_solids(self):
        mass = torch.ones(1, 128, 1)
        mass[:, 0] = 2
        update = torch.zeros(1, 128, 3)
        update[:, 0, 0] = 1
        update[:, 64, 0] = -2
        grad = torch.zeros_like(update)
        self.assertGreater(momentum_loss(update, grad, mass, 1).item(), 0)
        grad[:, 1, 0] = -2 * 180**2
        grad[:, 65, 0] = 2 * 180**2
        self.assertEqual(momentum_loss(update, grad, mass, 1).item(), 0)

    def test_replay_graph_history_and_truncated_capture(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.bin"
            graph = [0, 2, 4, 0, 1, 0, 1, 0, 0, 0]
            header = np.array([7, 0, 2, 1, 4, 1, 10, *graph, 3], "<u4")
            state = np.array([-10, -9, -8, *range(40)], "<f4")
            record = b"TNREPL04" + header.tobytes() + state.tobytes()
            path.write_bytes(record + b"DONE")
            (g, batch, _), = read_replay(path, "cpu")
            self.assertEqual(batch[0, :4].tolist(), [3, -10, -9, -8])
            torch.testing.assert_close(g.fine.neighbor_mean(torch.tensor([[[1.], [3.]]])), torch.full((1, 2, 1), 2.))
            path.write_bytes(record[:-4])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                list(read_replay(path, "cpu"))


if __name__ == "__main__":
    unittest.main()
