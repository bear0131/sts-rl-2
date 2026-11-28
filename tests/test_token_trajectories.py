import json
import tempfile
import unittest
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

from tools.token_trajectories import (
    decode,
    terminal_row,
    token_feed,
    validate_bundles,
    write_json,
)


class TokenTrajectories(unittest.TestCase):
    def test_terminal_outcome_and_inventory(self):
        last = dict(
            schema_version=1,
            terminated=True,
            truncated=False,
            seed="17499999999999999999",
            act=3,
            floor=50,
            hp=0,
            max_hp=80,
            gold=87,
            deck=[["Strike_R", 0], ["Strike_R", 1]],
            relics=["Burning Blood", "Anchor"],
            phase="combat",
            actions=332,
            finished_at=18.0,
            run_stats={"act": 3, "outcome": "PLAYER_LOSS"},
        )
        row = terminal_row(last, 1, 255)
        self.assertEqual(
            (row["rank"], row["slot"], row["result"], row["seed"]),
            (1, 255, "lost", last["seed"]),
        )
        self.assertEqual((row["deck"], row["relics"]), (last["deck"], last["relics"]))
        self.assertEqual(
            terminal_row(dict(last, run_stats={"act": 4}), 1, 255)["result"], "won"
        )
        self.assertEqual(
            terminal_row(dict(last, terminated=False, truncated=True), 1, 255)[
                "result"
            ],
            "truncated",
        )
        self.assertIsNone(terminal_row(None, 1, 255))

    def test_one_common_generation(self):
        cfg = {"run_id": "run", "ports": [1, 2]}
        a = dict(run="run", round=42, rank=0, weights="abc", games=[{}])
        b = dict(a, rank=1)
        validate_bundles([a, b], cfg, 42)
        for other in (
            dict(b, weights="xyz"),
            dict(b, round=41),
            dict(b, rank=0),
            dict(b, run="parent"),
        ):
            with self.assertRaises(ValueError):
                validate_bundles([a, other], cfg, 42)

    def test_journal_pending_target_and_rng_arrays_keep_their_types(self):
        import numpy as np

        result = decode(
            {
                "pending": {"$tuple": ["play", 4]},
                "state": {"$array": [2**63 + 1], "dtype": "<u8"},
            }
        )
        self.assertEqual(result["pending"], ("play", 4))
        np.testing.assert_array_equal(
            result["state"], np.asarray([2**63 + 1], dtype=np.uint64)
        )

    def test_failed_refresh_preserves_last_page_and_retries_the_same_round(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            write_json(
                folder / "state.json",
                {"run_id": "r", "rollout_round": 5, "rows": [{"seed": "old"}]},
            )

            class Base:
                config = {
                    "kind": "token_checkpoints",
                    "collect": True,
                    "python": "python",
                }
                directory = folder

            class Stop(Event):
                times = 0

                def wait(self, timeout=None):
                    self.times += 1
                    if self.times == 2:
                        self.set()

            monitor = SimpleNamespace(
                config={"run_id": "r", "ports": [1, 2]},
                lock=Lock(),
                stop=Stop(),
                state={
                    "ranks": [
                        {"rank": 0, "saved_round": 7},
                        {"rank": 1, "saved_round": 6},
                    ]
                },
            )
            with patch(
                "tools.token_trajectories.subprocess.run",
                return_value=SimpleNamespace(returncode=1, stderr=b"failed"),
            ) as call:
                token_feed(Base)().watch(monitor)
            self.assertEqual([c.args[0][-1] for c in call.call_args_list], ["6", "6"])
            self.assertEqual(
                json.loads((folder / "state.json").read_bytes())["rows"],
                [{"seed": "old"}],
            )
            self.assertTrue(json.loads((folder / "status.json").read_bytes())["error"])


if __name__ == "__main__":
    unittest.main()
