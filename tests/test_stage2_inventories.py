from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.stage2_inventories import attach_inventory_means, inventory_means, read_checkpoint_inventories, publish_inventory
from tools.v2_trajectories import RELIC_CATALOG_VERSION, catalog


class Stage2InventoriesTest(unittest.TestCase):
    def test_snapshot_means_only_belong_to_the_observed_run_round_and_live_population(self):
        live = dict(terminal=False, deck=[["Strike", 0], ["Strike", 1]], relics=[], current_return=0)
        means = inventory_means([live, dict(live, terminal=True, current_return=8)])
        self.assertEqual((means["current_return"], means["upgraded"], means["slots"]), (0, 1, 1))
        self.assertNotIn("hp", means)
        state = dict(run_id="pure", rows=[dict(rollout_round=i) for i in (1,2,3)])
        snapshot = dict(run_id="prior", checkpoints={"2":means})
        attach_inventory_means(state, snapshot)
        self.assertNotIn("v2/inventory_slots", state["rows"][1])
        attach_inventory_means(state, dict(snapshot, run_id="pure"))
        self.assertEqual([r.get("v2/inventory_slots") for r in state["rows"]], [None,1,None])

    def test_cached_apparition_art_is_repaired_even_when_absent_from_latest_decks(self):
        previous = dict(cards={"Ghostly": {"name": "灵体", "image": None}},
                        relics={}, relic_art_version=RELIC_CATALOG_VERSION)
        output = b'{"cards":{"Ghostly":{"image":"/trajectory-assets/art.png"}},"relics":{},"relic_art_version":1}'
        with patch("tools.v2_trajectories.subprocess.run", return_value=SimpleNamespace(stdout=output)) as worker:
            new = catalog({"game_jar": "desktop.jar", "directory": "."}, [], previous)
        self.assertIn(b'Ghostly', worker.call_args.kwargs["input"])
        self.assertEqual(new["cards"]["Ghostly"]["image"], "/trajectory-assets/art.png")

    def test_committed_live_and_terminal_rows_preserve_seed_and_slot(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rank0" / "stage2_r010.pt"
            path.parent.mkdir()
            path.touch()
            live = dict(slot=0, seed="18446744073709551301", terminal=False, actions=5,
                        deck=[["Strike_R", 1]], relics=["Burning Blood"])
            ended = dict(live, seed="7", terminal=True, finished_at=42)
            replay = dict(num_envs=1, episode_seeds=[int(live["seed"])], action_offsets=[0, 5])
            ck = dict(round=10, world_size=1, obs_version=22, env_replay=replay, inventory_rows=[live, ended])
            torch = SimpleNamespace(set_num_threads=lambda _: None, load=lambda *a, **kw: ck)
            native = SimpleNamespace(OBS_VERSION=22)
            with patch.dict("sys.modules", torch=torch, sts_v2_native=native):
                result = read_checkpoint_inventories(tmp, 10, 1)
                self.assertEqual(result["rows"], [dict(live, rank=0), dict(ended, rank=0)])
                replay["action_offsets"][-1] = 6
                with self.assertRaisesRegex(ValueError, "action count"):
                    read_checkpoint_inventories(tmp, 10, 1)

    def test_same_manifest_uses_existing_snapshot(self):
        state = dict(run_id="pure", ranks=[dict(saved_round=10)] * 4)
        previous = dict(run_id="pure", rollout_round=10, checkpoints={"10":{"slots":3072}})
        self.assertIs(publish_inventory({"v2_comparison": {}}, state, previous), previous)
