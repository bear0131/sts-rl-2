"""Compare the native CPU serialization with the reference supplied to the GPU."""
import json
from pathlib import Path

import gpu_search_bridge
import slaythespire as sts


def main():
    spec = json.loads(Path(__file__).with_name("warcry_gpu.json").read_text())
    game = sts.GameContext(sts.CharacterClass.IRONCLAD, 3, 20)
    game.floor_num = 1
    deck = [(c["id"], c["upgrades"]) for c in game.deck_state()]
    game.set_deck([*deck, ("WARCRY", 1)])
    combat = sts.create_battle(game, "Jaw Worm")
    for turn, expected in enumerate(spec["states"]):
        state = gpu_search_bridge.State(combat)
        snapshot = state.snapshot()
        assert snapshot["words"].tolist() == expected["words"], turn
        assert snapshot["queue_size"] == expected["queue"], turn
        assert state.actions() == expected["legal"], turn
        decoded = gpu_search_bridge.State(snapshot["words"]).battle_copy()
        assert gpu_search_bridge.State(decoded).snapshot()["words"].tolist() == expected["words"], turn
        plan = state.root_plan(3, 256, 1.0, 16, False)
        assert plan["action_bits"] == expected["legal"]
        assert plan["eligible"] and len(plan["semantic"]) == len(expected["legal"])
        if turn < len(spec["actions"]):
            decoded.execute(sts.Action(spec["actions"][turn]))
            assert gpu_search_bridge.State(combat).snapshot()["words"].tolist() == expected["words"], turn
            combat.execute(sts.Action(spec["actions"][turn]))


if __name__ == "__main__":
    main()
