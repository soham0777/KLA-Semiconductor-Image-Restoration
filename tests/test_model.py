import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models_phase3 import MultiScaleDetailNetModel

class TestModel(unittest.TestCase):
    def test_forward_pass_dimensions(self):
        model = MultiScaleDetailNetModel(seed=42)
        dummy_lr = np.zeros((1, 1, 128, 128), dtype=np.float32)
        out = model.forward(dummy_lr)
        self.assertEqual(out.shape, (1, 1, 256, 256))
        self.assertEqual(out.dtype, np.float32)

    def test_state_dict_integrity(self):
        model = MultiScaleDetailNetModel(seed=42)
        s_dict = model.state_dict()
        self.assertIn("detail_weight", s_dict)
        self.assertIn("W_head", s_dict)

if __name__ == "__main__":
    unittest.main()
