import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from layerrelay import StreamingModel, write_layer
from layerrelay.scheduler import schedule_nodes


class NodePoolTests(unittest.TestCase):
    def test_partition_and_ranking(self):
        sizes = [32, 32, 32, 32, 32]
        for budget, expected in ((32, ()), (64, (1,)), (128, (1, 3)),
                                 (160, (1, 3, 0, 2, 4))):
            plan, retained = schedule_nodes(sizes, budget, [1, 6, 1, 3, 1], True)
            self.assertEqual(retained, expected)
            self.assertLessEqual(plan.slots * plan.slot_bytes, budget)

    def check_recycling(self, device, host_budget=None):
        with tempfile.TemporaryDirectory() as tmp:
            layers = [nn.Linear(4, 4, bias=False).eval() for _ in range(8)]
            x = torch.randn(3, 4, device=device)
            paths = [Path(tmp) / str(i) for i in range(len(layers))]
            for path, layer in zip(paths, layers):
                write_layer(path, layer)
            with torch.no_grad():
                expected = nn.Sequential(*layers).to(device)(x)
            runner = StreamingModel(nn.Identity(), nn.Identity(), [m.to("meta") for m in layers],
                                    paths, 384, device, pool_policy="nodes", reader_workers=3,
                                    reuse_counts=[1, 8, 1, 7, 1, 6, 1, 5], host_budget=host_budget)
            if host_budget:
                self.assertLessEqual(runner.host.numel(), host_budget)
            self.assertEqual(set(runner.node_slots), {1, 3, 5, 7})
            for amount in (512, 256, 256):
                torch.testing.assert_close(runner(x), expected)
                self.assertEqual(runner.last_transfer_bytes, amount)
            runner.invalidate_weights()
            torch.testing.assert_close(runner(x), expected)
            self.assertEqual(runner.last_transfer_bytes, 512)

    def test_cpu(self):
        self.check_recycling("cpu")
        self.check_recycling("cpu", 21)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_recycling("cuda")
        self.check_recycling("cuda", 21)
