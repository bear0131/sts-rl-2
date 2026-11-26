"""Create and recover the supported whole-run environment and its episode clock."""

from copy import deepcopy
import time
from .checkpoint import observation_digest
from .game.outer_return import strategic_reward
from .game.run_env import SlayTheSpireEnv


class Session:
    def __init__(self, model_state, *, ascension=0, split_targets=False):
        fresh = model_state is None
        keys = {} if fresh else model_state["_last_obs"]
        self.env = SlayTheSpireEnv(
            ascension=ascension,
            global_map_view=fresh or "map_full_rooms" in keys,
            upper_public_context=fresh or "upper_public_context" in keys,
            card_language="draw_card_ids" in keys,
            combat_language="player_status_language" in keys,
            deck_size_observation="deck_size" in keys,
            neow_observation=fresh or "neow_bonus_ids" in keys,
            event_option_observation=fresh or "event_option_ids" in keys,
            combat_action_contract="autoregressive-v2",
            split_targets=split_targets,
            combat_exit_anchor=True,
            deck_latent_context=True,
            combat_rules="heavenly-punishment-v1",
            reward_flow="sequential-v1",
        )
        self.max_steps = 6000
        self.steps = 0
        self.previous = None
        self.last_completed = None
        self.keys = self.env.observation_space.spaces.keys() if fresh else keys.keys()
        self.can_batch_combat = (self.keys == self.env.observation_space.spaces.keys()
                                 and not self.env._combat_language and not self.env._card_language
                                 and not self.env.outer_return_context)

    def _position(self):
        game = self.env.thick.gc
        return dict(
            act=game.act,
            floor=game.floor_num,
            hp=game.cur_hp,
            outcome=game.outcome.name,
        )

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
        self.last_completed = deepcopy(record.get("last_completed_trajectory"))
        self.previous = dict(wrappers["strategic_reward"]["previous"])
        self.previous.pop("$type", None)
        return {key: obs[key] for key in self.keys}

    def step(self, action, *, previous_observation=None, batch_combat=False):
        # Token PPO consumes its own value labels. The standalone environment
        # also exports an end-turn preview for older value learners.
        if batch_combat:
            from sts2.decision.upper_tokens import EXIT
            preview = self.env._emit_nosl_value_observations
            self.env._emit_nosl_value_observations = False
            self.env._token_rollout_info = True
            self.env._defer_normal_for_batch = (
                previous_observation is not None and previous_observation["phase"][0] == EXIT
                and not previous_observation["combat_exit_anchor"].any()
                and self.env.thick.bc is not None and int(self.env.thick.bc.input_state) == 1
                and self.steps + 1 < self.max_steps)
        try:
            if previous_observation is None:
                transition = self.env.step(int(action))
            else:
                transition = self.env.step(int(action), previous_observation=previous_observation)
        finally:
            if batch_combat:
                self.env._defer_normal_for_batch = False
                self.env._token_rollout_info = False
                self.env._emit_nosl_value_observations = preview
        obs, raw, terminated, truncated, info = transition
        now = self._position()
        reward = strategic_reward(
            self.previous["act"],
            self.previous["floor"],
            now,
            done=terminated,
            censored=bool(truncated or info.get("dead_screen")),
        )
        # Preserve the episode time limit in the original clock units. A pending
        # target is a PPO decision but has not yet played the card or potion.
        self.steps += int(not info.get("target_prefix", False))
        self.previous = now
        if terminated or truncated or self.steps >= self.max_steps:
            if batch_combat:
                info["run_stats"] = self.env.thick.run_stats()
            canonical = self.env.thick.obs_canonical()
            current = canonical.get("global", canonical)
            self.last_completed = deepcopy(
                dict(
                    schema_version=1,
                    seed=str(self.env._episode_backend_seed),
                    finished_at=time.time(),
                    terminated=bool(terminated),
                    truncated=bool(truncated or self.steps >= self.max_steps),
                    run_stats=info.get("run_stats"),
                    phase=canonical.get("phase"),
                    actions=len(self.env._episode_action_journal),
                    **{
                        key: current.get(key)
                        for key in (
                            "act",
                            "floor",
                            "hp",
                            "max_hp",
                            "gold",
                            "deck",
                            "relics",
                        )
                    },
                )
            )
        return (
            None if obs is None else {k: obs[k] for k in self.keys},
            reward,
            terminated,
            truncated or self.steps >= self.max_steps,
            info,
        )

    def snapshot(self, observation):
        return dict(
            schema_version=1,
            base=self.env.export_training_state(),
            wrappers=[
                dict(kind="observation_compat", state={}),
                dict(
                    kind="time_limit",
                    state=dict(
                        max_episode_steps=self.max_steps, elapsed_steps=self.steps
                    ),
                ),
                dict(
                    kind="strategic_reward",
                    state=dict(previous={"$type": "reward", **self.previous}),
                ),
            ],
            visible_observation_sha256=observation_digest(observation),
            last_completed_trajectory=deepcopy(self.last_completed),
        )

    def close(self):
        self.env.close()
