"""An interrupted save must leave its input readable and its destination absent."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sts2.checkpoint import Generation, load_rank, observation_digest, read_generation, sha256
from sts2.learning.save import publish, retire_oldest


class GenerationTest(unittest.TestCase):
    def test_averaged_policy_can_be_evaluated_and_cannot_resume_parent_adam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("policy.pt", "adam.pt", "rank0.pt", "variables.pt"):
                torch.save({"weight": torch.tensor(1)}, root / name)
            meta = dict(format="sts2.checkpoint/1", ranks=[0],
                        files={p.name: sha256(p) for p in root.iterdir()},
                        derivation={"use": "frozen-evaluation-only"})
            (root / "manifest.json").write_text(json.dumps(meta))
            generation = Generation(root)
            policy, adam = generation.parameters(optimizer=False)
            self.assertEqual(policy["weight"].item(), 1)
            self.assertIsNone(adam)
            with self.assertRaisesRegex(ValueError, "frozen evaluation only"):
                generation.parameters()

    def test_retention_keeps_the_input_other_runs_and_newest_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = [
                root / name
                for name in ("input", "unrelated", "round-1", "round-2", "round-3")
            ]
            for path in existing:
                path.mkdir()
                (path / "manifest.json").write_text("{}")
            created = existing[2:].copy()
            retire_oldest(created)
            self.assertEqual(created, existing[3:])
            self.assertEqual(set(root.iterdir()), set(existing) - {existing[2]})

    def test_failed_write_leaves_previous_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "source"
            parent.mkdir()
            (parent / "manifest.json").write_text("{}")
            torch.save({}, parent / "variables.pt")
            core = torch.nn.Linear(2, 1)
            adam = torch.optim.Adam(core.parameters())
            observation = {"phase": np.array([[1]], dtype=np.int64)}
            state = dict(
                model={"_last_obs": observation},
                environment={
                    "last_observation_sha256": observation_digest(observation)
                },
            )
            first = root / "round-1"
            publish(
                parent,
                first,
                core,
                adam,
                state,
                rank=0,
                world=1,
                slots=1,
                round_number=1,
                step=1,
            )
            original = read_generation(first)
            save = torch.save
            with patch("sts2.checkpoint.sha256", wraps=sha256) as hashed, patch(
                "sts2.checkpoint.torch.load", wraps=torch.load
            ) as loaded:
                generation = Generation(first)
                generation.rank(0)
                weights, moment = generation.parameters(optimizer=False)
                self.assertIsNone(moment)
                torch.testing.assert_close(weights["core.weight"], core.weight.detach())
                self.assertEqual(hashed.call_count, len(original["files"]))
                self.assertEqual([call.args[0].name for call in loaded.call_args_list],
                                 ["rank0.pt", "policy.pt"])

            def fail(value, path, *args, **kw):
                if isinstance(path, Path) and path.name == "adam.pt":
                    raise OSError("injected interrupted write")
                return save(value, path, *args, **kw)

            next_gen = root / "round-2"
            with patch("torch.save", side_effect=fail), self.assertRaises(OSError):
                publish(
                    first,
                    next_gen,
                    core,
                    adam,
                    state,
                    rank=0,
                    world=1,
                    slots=1,
                    round_number=2,
                    step=2,
                )
            self.assertFalse(next_gen.exists())
            self.assertEqual(original, read_generation(first))
            np.testing.assert_array_equal(
                load_rank(first, 0)["model"]["_last_obs"]["phase"], observation["phase"]
            )
            # Even a policy-only consumer rejects an incomplete/corrupt generation.
            with (first / "adam.pt").open("ab") as damaged:
                damaged.write(b"x")
            with self.assertRaisesRegex(ValueError, "checksum mismatch: adam.pt"):
                Generation(first)


if __name__ == "__main__":
    unittest.main()
