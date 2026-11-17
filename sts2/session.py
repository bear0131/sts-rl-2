"""Create and recover the supported whole-run environment and its episode clock."""

from .game.outer_return import strategic_reward
from .game.run_env import SlayTheSpireEnv


class Session:
    def __init__(self, model_state, *, ascension=0):
        keys = model_state["_last_obs"]
        self.env = SlayTheSpireEnv(ascension=ascension, global_map_view="map_full_rooms" in keys,
            upper_public_context="upper_public_context" in keys, card_language="draw_card_ids" in keys,
            combat_language="player_status_language" in keys, deck_size_observation="deck_size" in keys,
            neow_observation="neow_bonus_ids" in keys, event_option_observation="event_option_ids" in keys,
            combat_action_contract="autoregressive-v2", combat_exit_anchor=True,
            deck_latent_context=True, combat_rules="heavenly-punishment-v1", reward_flow="sequential-v1")
        self.max_steps = 6000
        self.steps = 0
        self.previous = None
        self.keys = keys.keys()

    def _position(self):
        game = self.env.thick.gc
        return dict(act=game.act, floor=game.floor_num, hp=game.cur_hp, outcome=game.outcome.name)

    def reset(self, seed):
        obs, _ = self.env.reset(seed=seed)
        self.steps = 0
        self.previous = self._position()
        return {key: obs[key] for key in self.keys}

    def restore(self, record):
        obs, _ = self.env.restore_training_state(record["base"])
        wrappers = {item["kind"]: item["state"] for item in record["wrappers"]}
        if set(wrappers) != {"time_limit", "strategic_reward", "observation_compat"}:
            raise ValueError("unsupported wrapper state")
        clock = wrappers["time_limit"]
        self.steps, self.max_steps = clock["elapsed_steps"], clock["max_episode_steps"]
        self.previous = dict(wrappers["strategic_reward"]["previous"])
        self.previous.pop("$type", None)
        return {key: obs[key] for key in self.keys}

    def step(self, action):
        obs, raw, terminated, truncated, info = self.env.step(int(action))
        now = self._position()
        reward = strategic_reward(self.previous["act"], self.previous["floor"], now,
            done=terminated, censored=bool(truncated or info.get("dead_screen")))
        self.steps += 1
        self.previous = now
        return {k: obs[k] for k in self.keys}, reward, terminated, truncated or self.steps >= self.max_steps, info

    def close(self):
        self.env.close()
