"""Read-only joint prediction response regressions. No simulator or model import."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    import block_response as br
finally:
    sys.path.pop(0)


class BlockResponseTests(unittest.TestCase):
    def test_continuous_slope_can_be_integer_exact(self):
        base = np.array([5, 8])
        totals = base[:, None] + np.arange(5)
        true = br.grant(base[:, None], np.arange(5))
        np.testing.assert_array_equal(true, [[3, 4, 5, 6, 6], [6, 6, 7, 8, 9]])
        exact = br.phase(true, base)
        np.testing.assert_allclose(exact["flat"], 0)
        np.testing.assert_allclose(exact["rise"], 1)
        smooth = br.phase(.75 * totals - .375, base)
        np.testing.assert_allclose(smooth["flat"], .75)
        np.testing.assert_allclose(smooth["rise"], .75)
        self.assertTrue(smooth["sequence"].all())
        biased = br.phase(.75 * totals - .6, base)
        self.assertFalse(biased["sequence"].any())
        with self.assertRaises(ValueError):
            br.phase(true[:, :4], base)

    def test_only_played_card_and_public_status(self):
        obs = dict(legal_verb=np.array([[0, 1], [0, 2], [0, 1]]),
                   legal_src=np.array([[-1, 1], [-1, 1], [-1, 0]]),
                   n_hand=np.array([2, 2, 1]),
                   player_flt=np.zeros((3, 228), np.float32),
                   hand_id=np.array([[18, 104], [104, 301], [104, 104]]),
                   hand_flt=np.zeros((3, 2, 17)))
        obs["player_flt"][:, 30] = .1
        obs["hand_flt"][0, 1, 7] = .16
        ds = dict(obs=obs, act_idx=np.array([1, 1, 0]))
        idx, base = br.indices(ds, 104)
        np.testing.assert_array_equal(idx, [0])
        np.testing.assert_array_equal(base, [8])
        obs["legal_src"][1, 1] = -1
        with self.assertRaises(ValueError):
            br.indices(ds, 104)

    def test_perturbation_is_local_and_preview_is_a_negative_control(self):
        obs = {k: np.zeros((2, 2, n)) for k, n in [
            ("enemy_flt", 63), ("hand_flt", 17), ("select_flt", 7), ("legal_act_flt", 6)]}
        obs["player_flt"] = np.zeros((2, 228))
        obs["player_flt"][:, 30] = [.1, .3]
        obs["player_flt"][:, 111] = [-.1, .2]
        ds = dict(obs=obs, n_rows=2)
        before = {k: v.copy() for k, v in obs.items()}
        def simple(data):
            p = data["obs"]["player_flt"]
            np.testing.assert_allclose(p[:, 1] * 5, np.log1p(p[:, 0] * 50))
            return p[:, 0] * 50 + p[:, 111] * 10 + p[:, 30]
        out = br.edits(ds, simple)
        np.testing.assert_allclose(out["block1"] - out["ref"], 1)
        np.testing.assert_allclose(out["dex1"] - out["ref"], 1)
        np.testing.assert_allclose(out["frail1"] - out["ref"], .1)
        np.testing.assert_allclose(out["d0"], [.1, .3])
        for k, v in obs.items():
            np.testing.assert_array_equal(v, before[k])
        with self.assertRaisesRegex(ValueError, "preview"):
            br.edits(ds, lambda z: z["obs"]["player_flt"][:, 225])

    def test_truth_is_separate_from_interventions(self):
        base = np.array([8, 5, 5, 8])
        dex = np.array([0, 0, 0, 0])
        valid = np.array([True, True, True, False])
        same = np.array([True, True, False, True])
        target = np.array([6, 4, 3, 6])
        pred = br.grant(base[:, None], np.arange(5))
        z = dict(base=base, dex=dex, valid=valid, cur=dex, game=np.arange(4),
                 same_turn=same, target=target, ref=pred[:, 0], block1=pred[:, 0]+1,
                 dex1=pred[:, 1], frail1=pred[:, 0])
        z.update(dict(zip(br.range_names(), pred.T)))
        r = br.summary(z)
        self.assertEqual(r["all_inputs"]["n"], 4)
        self.assertNotIn("natural_exact", r["all_inputs"])
        self.assertEqual(r["same_turn"]["n"], 2)
        self.assertEqual(r["same_turn"]["natural_exact"], .5)
        self.assertEqual(r["grant_matches"]["n"], 1)
        self.assertEqual(r["base5_dex0"]["n"], 0)
        self.assertEqual(r["base8_dex0"]["n"], 1)
        self.assertEqual(r["all_inputs"]["contrast_ci95"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
