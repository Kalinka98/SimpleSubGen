"""Opt-in GPU test: SIMPLESUBGEN_GPU_TESTS=1 python -m unittest discover -s tests/gpu."""

import os
import unittest

from benchmarks.inspection import doctor


@unittest.skipUnless(os.environ.get("SIMPLESUBGEN_GPU_TESTS") == "1", "GPU tests are opt-in")
class GPUSmokeTests(unittest.TestCase):
    def test_torch_cuda_tensor(self):
        report = doctor(gpu_smoke=True, model_paths=[])
        self.assertIsNone(report["gpu_smoke"]["error"], report["gpu_smoke"])
        self.assertTrue(report["gpu_smoke"]["result"]["success"])
