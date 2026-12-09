import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class TestInferenceCLI(unittest.TestCase):
    def run_cli(self, shapes):
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d, "in"), Path(d, "out")
            inp.mkdir()
            for i, shape in enumerate(shapes):
                np.save(inp / f"{i:06d}.npy", np.full(shape, 0.4, dtype=np.float32))
            res = subprocess.run([sys.executable, str(ROOT / "inference.py"), "--input_dir", str(inp),
                                  "--output_dir", str(out), "--device", "cpu"],
                                 cwd=ROOT, capture_output=True, text=True)
            outs = [np.load(p) for p in sorted(out.glob("*.npy"))]
            return res.returncode, outs

    def test_all_input_layouts_restore_to_256(self):
        code, outs = self.run_cli([(128, 128), (1, 128, 128), (128, 128, 1)])
        self.assertEqual(code, 0)
        self.assertEqual(len(outs), 3)
        for o in outs:
            self.assertEqual(o.shape, (256, 256))
            self.assertEqual(o.dtype, np.float32)
            self.assertTrue(0.0 <= o.min() and o.max() <= 1.0)

    def test_bad_input_fails_loudly(self):
        code, outs = self.run_cli([(128, 128), (64, 64)])
        self.assertEqual(code, 1)
        self.assertEqual(len(outs), 1)


if __name__ == "__main__":
    unittest.main()
