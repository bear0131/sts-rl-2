import argparse
from contextlib import chdir, redirect_stdout
from io import StringIO
from itertools import islice
import json
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sts2.learning.budget import run_budget
from tools import run_cluster


class RunBudgetTest(unittest.TestCase):
    def test_rounds_resume_after_the_checkpoint_and_honor_explicit_time(self):
        rounds, seconds = run_budget(515, 2, None)
        self.assertEqual((list(rounds), seconds), ([516, 517], 2400))
        for limit in (None, 900):
            rounds, seconds = run_budget(515, 0, limit)
            self.assertEqual(list(islice(rounds, 1000)), list(range(516, 1516)))
            self.assertEqual(seconds, limit)
        self.assertEqual(run_budget(515, 3, 900)[1], 900)
        for count, seconds in ((-1, None), (0, 0), (2, -1)):
            with self.assertRaises(ValueError):
                run_budget(515, count, seconds)

    def test_launcher_forwards_each_budget_to_all_four_ranks(self):
        def finish_two_rounds(command, *, stdout, **kwargs):
            rank = int(command[-2][-1])
            events = [dict(event="start", rank=rank)]
            for number in (516, 517):
                events.append(dict(round=number, global_step=number * 64, rows=64,
                                   adam_steps=8, search_rows=1, collection_seconds=1,
                                   update_seconds=1, save_seconds=1, round_seconds=3))
            stdout.write("\n".join(map(json.dumps, events)).encode())
            return subprocess.CompletedProcess(command, 0)

        hosts = ["rank0", "rank1", "rank2", "rank3"]
        cases = [
            ([], 2, 1600),
            (["--rounds", "0"], 0, None),
            (["--rounds", "0", "--seconds", "900"], 0, 900),
        ]
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--rounds", type=int)
        parser.add_argument("--seconds", type=int)
        for flags, rounds, seconds in cases:
            with self.subTest(flags=flags), TemporaryDirectory() as temp, chdir(temp):
                argv = ["run_cluster", "/checkpoints/round-515", "resume", *hosts, *flags]
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    with patch.object(subprocess, "run", side_effect=finish_two_rounds) as ssh:
                        self.assertEqual(run_cluster.main(), 0)
                self.assertCountEqual([call.args[0][-2] for call in ssh.call_args_list], hosts)
                for call in ssh.call_args_list:
                    remote, _ = parser.parse_known_args(shlex.split(call.args[0][-1]))
                    self.assertEqual((remote.rounds, remote.seconds), (rounds, seconds))
