"""Replay a fixed search from the round-501 checkpoint and compare with the original runtime."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from sts2.checkpoint import load_rank
from sts2.policy import restore_policy
from sts2.session import Session


def check(generation, kernels):
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(kernels.resolve())
    from sts2.search.service import GpuService
    from sts2.search.support import state_digest
    from sts2.search.decision import root_request

    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/round501/search.json").read_text()
    )
    rank = load_rank(generation, 0)
    core, _ = restore_policy(generation, optimizer=False)
    policy = torch.nn.Module()
    policy.core = core
    session = Session(rank["model"])
    service = None
    try:
        obs = session.restore(rank["environment"]["states"][expected["slot"]])
        row = root_request(session.env, obs, 20261111, 256)
        service = GpuService(
            1,
            generation,
            expected_digest=state_digest(policy.state_dict()),
            prototypes=obs,
            budget_cap=256,
            frame=256,
            tile=256,
        )
        row["mirror"] = (0, *service.arena.load({0: row["snapshot"]})[0])
        service.submit({0: row})
        end = time.monotonic() + 180
        while time.monotonic() < end:
            answers = service.receive(0.1)
            if answers:
                result = answers[0]
                break
        else:
            raise TimeoutError("fixed search exceeded 180 seconds")
        np.testing.assert_array_equal(result["action_bits"], expected["actions"])
        np.testing.assert_array_equal(result["visits"], expected["visits"])
        np.testing.assert_array_equal(result["values"], expected["values"])
        if result["simulations"] != expected["simulations"]:
            raise ValueError("wrong search work")
        service.arena.drop([0])
        service.close()
        return expected
    finally:
        session.close()
        if service is not None and not service.closed:
            service.close(cancel="fixed replay interrupted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("generation", type=Path)
    p.add_argument("kernels", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.generation, a.kernels)))
