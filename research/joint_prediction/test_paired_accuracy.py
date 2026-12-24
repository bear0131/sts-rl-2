import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prediction_panel import pack_panel, unpack_panel
from paired_accuracy import compare, count_games, summarize


class TestPair(unittest.TestCase):
    def setUp(self):
        self.names = ["p_block", "p_dex", "p_frail", "sum_enemy_hp",
                      "e0_hp", "e1_hp", "e2_hp", "e3_hp", "e4_hp"]
        self.cur = np.zeros((3, len(self.names)), dtype=np.float32)
        self.cur[0, 1] = -1
        self.cur[:, 3:5] = 220
        self.cur[2, 3] = 225
        self.cur[2, 5] = 5
        self.y = self.cur.copy()
        self.y[:, 0] = [3, 4, 5]
        self.y[:2, 3:5] -= 7
        self.mask = np.ones_like(self.y, dtype=bool)
        self.mask[2, 0] = False
        self.a = self.y.copy()
        self.b = self.y.copy()
        self.a[:, 0] -= 0.51
        self.b[1, 3] += 1.0
        self.ids = np.array([0, 1, 1])

    def test_counts(self):
        c = count_games(self.cur, self.y, self.mask, self.ids, 2, self.names, self.a, self.b)
        self.assertEqual(c["changed"][:, 0].tolist(), [3, 3])
        r = summarize(c, draws=100)
        self.assertEqual(r["all"]["n"], 26)
        self.assertEqual(r["changed"]["fixed"], 2)
        self.assertEqual(r["changed"]["broken"], 1)
        self.assertEqual(r["changed/p_block"]["ci95_pp"], [100., 100.])
        self.assertEqual(r["changed/block_dex_or_frail"]["n"], 1)
        self.assertNotIn("ci95_pp", r["changed/block_dex_or_frail"])
        self.assertEqual(r["changed/single_ge200"]["diff_pp"], -50.)
        self.assertEqual(r["unchanged/multiple"]["n"], 1)
        self.assertEqual(r["changed/multiple"], dict(n=0, games=0))
        self.assertAlmostEqual(r["changed"]["diff_pp"], 100/6)
        self.assertEqual(r, summarize(c, draws=100))

    def test_invalid(self):
        for ids in (np.array([0, 0, 2]), np.array([-1, 1, 1]), np.ones(3)):
            with self.assertRaises(ValueError):
                count_games(self.cur, self.y, self.mask, ids, 2, self.names, self.a, self.b)
        self.b[0, 1] = np.nan
        with self.assertRaises(ValueError):
            count_games(self.cur, self.y, self.mask, self.ids, 2, self.names, self.a, self.b)

    def test_panel(self):
        ds = dict(n_rows=2, act_idx=np.array([0, 1]), pref_idx=np.array([0, 0]),
                  prefixes={"prefix": np.array([[1, 2]])},
                  obs={"n_legal": np.array([1, 2])})
        pack = dict(exec_ds=ds, cf_ds=ds, truncations=0)
        with tempfile.TemporaryDirectory() as tmp:
            panel = Path(tmp) / "games.npz"
            np.savez(panel, **pack_panel(pack))
            for arm in ("ex", "cf"):
                restored = unpack_panel(panel, arm)
                self.assertEqual(restored["n_rows"], 2)
                np.testing.assert_array_equal(restored["act_idx"], ds["act_idx"])
                np.testing.assert_array_equal(restored["prefixes"]["prefix"], [[1, 2]])
            ds["act_idx"][1] = 2
            np.savez(panel, **pack_panel(pack))
            with self.assertRaisesRegex(ValueError, "action reference"):
                unpack_panel(panel, "cf")
        with self.assertRaisesRegex(ValueError, "truncated"):
            pack_panel(pack | {"truncations": 1})

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel = root / "games.npz"
            np.savez(panel, first_seed=10, games=2, truncations=0, ex_cur=self.cur,
                     ex_nxt=self.y, ex_mask=self.mask, ex_game_id=self.ids)
            h = hashlib.sha256(panel.read_bytes()).hexdigest()
            for path, value in [("a", self.a), ("b", self.b)]:
                (root / path).mkdir()
                np.savez(root / path / "games_ex_raw_fp32.npz", pred=value, panel_sha=h,
                         model_sha=path, arm="ex", model="raw", precision="fp32", names=self.names)
            args = (root/"a", root/"b", "raw", "fp32")
            r = compare([panel], "ex", *args)
            self.assertEqual(r["metrics"]["changed"]["n"], 6)
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                compare([panel, panel], "ex", *args)
            with panel.open("ab") as stream:
                stream.write(b"unpaired")
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                compare([panel], "ex", *args)


if __name__ == "__main__":
    unittest.main()
