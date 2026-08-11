import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.degradation import generate_synthetic_degradation

class TestDegradation(unittest.TestCase):
    def test_synthetic_degradation_shape(self):
        gt = np.random.rand(256, 256).astype(np.float32)
        lr = generate_synthetic_degradation(gt, order="speckle_gauss_down")
        self.assertEqual(lr.shape, (128, 128))
        self.assertEqual(lr.dtype, np.float32)

if __name__ == "__main__":
    unittest.main()
