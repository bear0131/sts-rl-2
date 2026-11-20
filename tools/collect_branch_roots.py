"""Sample one searched decision per fresh game, without using its value or outcome."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def collect_roots(args):
    from sts2 import evaluate, session
    from sts2.checkpoint import observation_digest

    results, active_nonces, streams = {}, {}, []

    class RecordingStreams(evaluate.FrozenStreams):
        def __init__(self, *values):
            super().__init__(*values)
            streams.append(self)

        def nonce(self, index):
            if index in active_nonces:
                raise ValueError("unconsumed search nonce")
            active_nonces[index] = super().nonce(index)
            return active_nonces[index]

    class RecordingSession(session.Session):
        def reset(self, seed):
            obs = super().reset(seed)
            self.slot = seed - args.seed
            self.picker = np.random.default_rng([args.selection_seed, seed])
            self.decisions, self.sample, self.total = 0, None, 0.
            return obs

        def step(self, action):
            nonce = active_nonces.pop(self.slot, None)
            if nonce is not None:
                self.decisions += 1
                if self.picker.integers(self.decisions) == 0:
                    legal = np.flatnonzero(self.env.action_masks()).tolist()
                    others = [a for a in legal if a != action]
                    rng = np.random.default_rng([args.selection_seed, self.slot + args.seed, self.steps, 1])
                    obs = self.env._obs()
                    boss = bool(obs["combat_is_boss"].any())
                    worlds = max(1, (1024 if boss else 256) // len(legal))
                    self.sample = dict(slot=self.slot, seed=self.slot + args.seed, engine_seed=str(self.env.thick.gc.seed),
                        root_step=self.steps, nonce=str(nonce), legal=legal, chosen=int(action),
                        alternate=int(rng.choice(others)), world=int(rng.integers(worlds)), worlds=worlds,
                        act=int(self.env.thick.gc.act), floor=int(self.env.thick.gc.floor_num), boss=boss,
                        encounter=self.env.thick._encounter_name(), root_total=self.total,
                        root_digest=observation_digest({k: obs[k] for k in self.keys}),
                        policy_rng=deepcopy(streams[0].upper[self.slot].bit_generator.state),
                        search_rng=deepcopy(streams[0].search[self.slot].bit_generator.state))
            obs, reward, terminated, truncated, info = super().step(action)
            self.total += reward
            row = self.sample
            if row is not None and "exit_step" not in row and obs["combat_exit_anchor"].any():
                row.update(exit_step=self.steps, exit_total=self.total, exit_digest=observation_digest(obs))
            if terminated or truncated:
                if self.slot in results:
                    raise ValueError(f"repeated game at slot {self.slot}")
                if row is None or truncated:
                    results[self.slot] = dict(slot=self.slot, seed=self.slot + args.seed,
                        searched_decisions=self.decisions, game_steps=self.steps,
                        exclusion="truncated" if truncated else "no searched decision")
                    return obs, reward, terminated, truncated, info
                end = row.get("exit_step", self.steps)
                journal = self.env._episode_action_journal[:end]
                if (len(journal) != end or journal[row["root_step"]]["action"] != row["chosen"]
                        or any(a["kind"] != "thin" for a in journal)):
                    raise ValueError("sampled decision does not match the factual journal")
                row.update(journal=[[a["action"], a.get("native_pending")] for a in journal],
                           searched_decisions=self.decisions, game_return=self.total,
                           game_steps=self.steps, game_win=self.previous["act"] > 3 or
                           self.previous["outcome"] == "PLAYER_VICTORY")
                results[self.slot] = row
            return obs, reward, terminated, truncated, info

    with patch.object(session, "Session", RecordingSession), patch.object(evaluate, "FrozenStreams", RecordingStreams):
        result = evaluate.evaluate_search(args.checkpoint, args.kernels, seed=args.seed, policy_seed=args.policy_seed,
            games=args.games, rank=0, max_actions=3000, seconds=1800, upper_temperature=1., action_value_tolerance=.005)
    if (len(results) != args.games or result["unfinished"] or active_nonces
            or sum(r["game_steps"] for r in results.values()) != result["environment_actions"]):
        raise ValueError("root sampling did not cover every natural game")
    return dict(rollout=result, selection_seed=args.selection_seed, roots=[results[i] for i in range(args.games)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "kernels", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, default=128)
    p.add_argument("--policy-seed", type=int, default=2035321117)
    p.add_argument("--selection-seed", type=int, default=2035321151)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    panel = collect_roots(a)
    tmp = a.output.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(panel, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(a.output)
