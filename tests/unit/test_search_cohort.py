from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.search import cohort


class NativeGameCohortTests(unittest.TestCase):
    def test_finish_first_games_across_windows_and_preserve_truncations(self):
        windows = {
            0: "0,1,0,0,7\n0,2,1,0,52\n",
            2: "1,4,0,1,36\n",
        }
        selected = []

        def simulate(sampler, cp, boundary, modules, preset, directory, offset, steps):
            (directory / f"{offset}.csv").write_text("slot,ordinal,win,truncated,floor\n" + windows[offset])
            return directory / f"{offset}.stsbat"

        def select(args, **kwargs):
            selected.append(json.loads(args[3].read_text()))

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as contexts:
            contexts.enter_context(patch.object(cohort, "simulate_window", simulate))
            contexts.enter_context(patch.object(cohort.subprocess, "run", select))
            args = ("audit", "sampler", "checkpoint", "boundary", Path(tmp), "off", Path(tmp), 200, 2, 2)
            with self.assertRaisesRegex(RuntimeError, "1 games have no ending"):
                cohort.finish_games(*args, 2)
            games = cohort.finish_games(*args, 4)
            self.assertEqual(selected, [[1]])
            self.assertEqual([(g["id"], g["steps"], g["win"], g["truncated"]) for g in games],
                             [(200, 1, 0, 0), (201, 4, 0, 1)])
