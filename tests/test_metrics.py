import unittest
import numpy as np
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import compute_all_metrics

class TestMetrics(unittest.TestCase):
    def test_identical_arrays_psnr(self):
        gt = np.ones((256, 256), dtype=np.float32) * 0.5
        pred = gt.copy()
        metrics = compute_all_metrics(gt, pred)
        self.assertGreater(metrics["psnr"], 99.0)
        self.assertAlmostEqual(metrics["ssim"], 1.0, places=3)
        self.assertAlmostEqual(metrics["lpips"], 0.0, places=3)

    def test_noisy_array_psnr(self):
        gt = np.random.rand(256, 256).astype(np.float32)
        pred = np.clip(gt + 0.05, 0, 1).astype(np.float32)
        metrics = compute_all_metrics(gt, pred)
        self.assertGreater(metrics["psnr"], 20.0)
        self.assertLess(metrics["psnr"], 35.0)

if __name__ == "__main__":
    unittest.main()
