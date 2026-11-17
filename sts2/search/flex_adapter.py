"""Native collector result boundary and full-Transformer CPU fallback."""

from .run_device import artifact_directory
from pathlib import Path
import sys, time

P = artifact_directory()
from .flex_stream import *
import slaythespire as sts
from .run_device import cpu_bridge


P = artifact_directory()


class CollectionPool(StreamingPool):
    def reap(self):
        out = super().reap()
        if out:
            slots = self.upload([r["root_slot"] for r in out.values()], np.int64)
            depths = (
                self.stats.view(self.m, self.budget_cap, STAT)[slots, :, 7]
                .cpu()
                .numpy()
            )
            for k, r in enumerate(out.values()):
                d = depths[k, : r["simulations"]]
                assert (d >= 0).all() and (d <= 200).all()
                r["playout_lengths"] = np.bincount(d, minlength=201)
                assert (
                    r["playout_lengths"].sum() == r["simulations"]
                    and np.dot(r["playout_lengths"], np.arange(201))
                    == r["statistics"][7]
                )
        return out


def native_result(features, result, turn_limit, seconds):
    np.testing.assert_array_equal(features["action_bits"], result["action_bits"])
    s = result["statistics"]
    n = result["simulations"]
    hist = np.asarray(result["playout_lengths"], np.int64)
    assert (
        hist.shape == (201,)
        and hist.sum() == n
        and np.dot(hist, np.arange(201)) == s[0]
    )
    z = dict(
        features,
        action=int(result["action_bits"][0]),
        visits=result["visits"],
        terminal_visits=result["terminal_visits"],
        values=result["values"],
        value_statistic="terminal-return-lower-bound",
    )
    z["stats"] = dict(
        simulations=n,
        tree_transitions=0,
        playout_transitions=result["actual_transitions"],
        terminal_wins=int(s[3]),
        terminal_losses=int(s[4]),
        terminal_escapes=int(s[9]),
        depth_cuts=result["depth_cuts"],
        tree_cuts=0,
        chance_replays=0,
        nodes=0,
        policy_calls=result["nonforced_decisions"],
        action_scores=int(s[10]),
        forced_policy_skips=result["forced_actions"],
        prior_calls=0,
        draw_edges=0,
        guard_transitions=0,
        turn_card_limit_decisions=int(turn_limit),
        turn_card_limit_simulated=0,
        playout_lengths=hist,
        search_seconds=float(seconds),
    )
    assert (
        z["stats"]["terminal_wins"]
        + z["stats"]["terminal_losses"]
        + z["stats"]["terminal_escapes"]
        + z["stats"]["depth_cuts"]
        == n
    )
    return z
