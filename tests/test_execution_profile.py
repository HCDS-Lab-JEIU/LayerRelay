import unittest

import torch
from torch import nn

from layerrelay.execution_profile import block_call_counts
from layerrelay.streaming import StreamingModel


class Pipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(2, 2, bias=False)
        self.denoise = nn.Linear(2, 2, bias=False)
        self.shared = self.denoise
        self.decode = nn.Linear(2, 2, bias=False)

    def forward(self, x, steps):
        x = self.encode(x)
        for _ in range(steps):
            x = self.shared(self.denoise(x))
        return self.decode(x)


class ProfileTests(unittest.TestCase):
    def test_static_loop_and_alias(self):
        with torch.device("meta"):
            pipeline = Pipeline()
        layers = [pipeline.encode, pipeline.denoise, pipeline.decode]
        runner = StreamingModel(nn.Identity(), nn.Identity(), layers, ["unused"] * 3,
                                32, "cpu", execution_model=pipeline,
                                concrete_args={"steps": 4})
        self.assertEqual(runner.expected_calls, (1, 8, 1))
        self.assertEqual(runner.preferred, 1)
        self.assertTrue(runner.reuse_declared)
        self.assertEqual(block_call_counts(pipeline, layers, concrete_args={"steps": 0}),
                         (1, 0, 1))
        with self.assertRaisesRegex(ValueError, "Could not trace"):
            block_call_counts(pipeline, layers)

    def test_input_dependent_condition(self):
        class Conditional(Pipeline):
            def forward(self, x):
                return self.denoise(x) if x.sum() > 0 else self.decode(x)

        with torch.device("meta"):
            pipeline = Conditional()
        with self.assertRaisesRegex(ValueError, "Data-dependent"):
            block_call_counts(pipeline, [pipeline.denoise])


if __name__ == "__main__":
    unittest.main()
