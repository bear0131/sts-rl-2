from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2.learning.native_update import episode_results, observation_space, training_batch


def record_layout(columns):
    dtype = np.dtype([(key, kind, shape) for key, (kind, shape) in columns.items()], align=True)
    schema = {
        key: [np.dtype(kind).str, dtype.fields[key][1], list(shape)] for key, (kind, shape) in columns.items()
    }
    return dtype, schema


def test_native_target_clocks_and_end_of_window(tmp_path):
    inputs = {key: (space.dtype, space.shape) for key, space in observation_space().spaces.items()}
    inputs.update(search_mean=(np.float32, (198,)), search_seen=(np.bool_, (198,)))
    outputs = dict(
        actions=(np.int64, ()),
        behavior=(np.float32, (198,)),
        rewards=(np.float32, ()),
        environment_reward=(np.float64, ()),
        values=(np.float32, ()),
        logp=(np.float32, ()),
        starts=(np.bool_, ()),
        ending=(np.uint8, ()),
        end_act=(np.int16, ()),
        end_floor=(np.int16, ()),
    )
    obs_type, obs_schema = record_layout(inputs)
    target_type, target_schema = record_layout(outputs)
    observations = np.zeros((5, 2), dtype=obs_type)
    observations["phase"][..., 0] = [[2, 2], [1, 2], [1, 2], [3, 2], [2, 2]]
    observations["combat_exit_anchor"][2, 0, 0] = 1
    observations.tofile(tmp_path / "observations.bin")
    targets = np.zeros((4, 2), dtype=target_type)
    targets["values"][:, 0] = [0.2, 0.4, 0.5, 0.6]
    targets["rewards"] = [[0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]
    targets["environment_reward"] = [[0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]
    targets["starts"][2, 1] = True
    targets["ending"][1, 1] = 1
    targets["end_act"][1, 1] = 4
    targets["end_floor"][1, 1] = 51
    targets["ending"][3, 1] = 3
    targets.tofile(tmp_path / "targets.bin")
    np.array([False, True], dtype=bool).tofile(tmp_path / "tail-starts.bin")
    schema = dict(
        format="sts-native-rollout-v2",
        observations=obs_schema,
        targets=target_schema,
        observation_bytes=obs_type.itemsize,
        target_bytes=target_type.itemsize,
    )

    def value(obs):
        assert len(obs["phase"]) == 2
        return torch.tensor([0.6, 0.9])

    agent = SimpleNamespace(teacher=SimpleNamespace(value=value))
    cfg = SimpleNamespace(horizon=4, slots=2, microbatch=2, room_lambda=0.95)
    buf, done = training_batch(tmp_path, schema, agent, cfg, "cpu")
    np.testing.assert_array_equal(done, [False, True])
    np.testing.assert_allclose(buf.returns[:, 0], [1.2, 1.185, 1.1, 0.9], atol=1e-6)
    np.testing.assert_allclose(buf.returns[:, 1], [0.3, 0.2, 0.7, 0.4], atol=1e-6)
    np.testing.assert_allclose(buf.advantages + buf.values, buf.returns, atol=1e-6)
    historical, _ = training_batch(tmp_path, schema, agent, cfg, "cpu", outer_lam=None)
    assert historical.returns[0, 0] != buf.returns[0, 0]
    assert historical.returns[1, 0] == buf.returns[1, 0]
    balances, endings = episode_results(buf, done, [0.0, 0.0])
    assert endings == [(1, 51, 0.1 + 0.2, 4, 1)]
    assert balances.tolist() == [0.1 + 0.2 + 0.3, 0.0]
    cfg.upper_smooth_hot = True
    with pytest.raises(ValueError, match="selected upper temperature"):
        training_batch(tmp_path, schema, agent, cfg, "cpu")
