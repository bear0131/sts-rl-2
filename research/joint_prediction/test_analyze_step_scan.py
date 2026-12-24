import unittest
import numpy as np
from analyze_step_scan import geometry, compare_grid, losses, analyze


class TestGeometry(unittest.TestCase):
    def test_alternating(self):
        steps = [1,-1,1,-1]
        rows = [dict(geometry={"fc13":[1, (0 if not i else -1), (i+1)%2, -1, 1]}) for i,d in enumerate(steps)]
        g = geometry(rows,"head")
        self.assertEqual((g["net"],g["fraction"],g["n_negative"],g["pair_retained"]),(0,0,3,0))
        for i,row in enumerate(rows):
            row["geometry"]["fc13"] = [1, (1 if i else 0), (i+1)**2, -1, 1]
        g = geometry(rows,"head")
        self.assertEqual((g["net"],g["fraction"],g["n_negative"],g["pair_retained"]),(4,1,0,1))

    def test_strict(self):
        q = compare_grid([0,.5,1,2], np.array([[1,.8,1.1,2],[1,.5,.6,.9],[1,.9,.8,.7],
                                                 [1,1.1,1.2,1.3],[1,.999,1.001,1]]),.01)
        self.assertEqual((q["strict"],q["half_beats_full"],q["double_beats_full"]),(1,3,1))
        self.assertEqual((q["improved"],q["worsened"]),(2,2))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            analyze([dict(kind="real")])
        with self.assertRaises(ValueError):
            losses(dict(loss=[1,2,3,4,30]))
        with self.assertRaises(ValueError):
            compare_grid([0,.5,1,1], np.ones((2,4)),.001)


if __name__ == "__main__":
    unittest.main()
