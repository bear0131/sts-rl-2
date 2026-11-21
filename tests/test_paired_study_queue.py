import unittest
from unittest.mock import call, patch

from tools import paired_study_queue as queue
from tools.paired_study_queue import evaluation_finished, ordered_host_responses, resume_arguments


class PairedStudyQueue(unittest.TestCase):
    def test_failed_trainer_releases_only_its_session_and_a_clean_exit_needs_no_signal(self):
        with patch.object(queue.os, "killpg", create=True) as kill, patch.object(queue.time, "sleep"), \
                patch.object(queue.signal, "SIGKILL", 9, create=True):
            queue.cleanup_failed_session(37, 0)
            kill.assert_not_called()
            queue.cleanup_failed_session(37, 124)
            self.assertEqual(kill.call_args_list, [call(37, queue.signal.SIGTERM), call(37, 9)])
            kill.side_effect = ProcessLookupError
            queue.cleanup_failed_session(37, 1)

    def test_resume_preserves_training_options_and_counts_only_remaining_rounds(self):
        original = ["native", "--fork-state", "/parent", "--updates", "25", "--n-envs", "256",
                    "--checkpoint", "/parent/model.zip", "--batch-size", "1024"]
        result = resume_arguments(original, "/saved", 503, 526)
        self.assertEqual(result, ["native", "--resume-state", "/saved", "--updates", "23", "--n-envs", "256",
                                  "--checkpoint", "/saved/model.zip", "--batch-size", "1024"])
        self.assertIn("--fork-state", original)
        self.assertEqual(resume_arguments(result, "/saved2", 508, 526)[4], "18")
        with self.assertRaises(ValueError):
            resume_arguments(original, "/saved", 526, 526)

    def test_status_read_can_retry_transport_loss_without_treating_failures_as_disconnects(self):
        success = {"rank": 3, "port": 12, "exit": None}
        lost = {"error": "", "transport_error": True}
        with self.assertRaisesRegex(ConnectionError, r"ranks \[2\]"):
            ordered_host_responses([lost, success], [2, 3])
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            ordered_host_responses([lost, {"error": "incorrect checkpoint"}], [2, 3])
        with self.assertRaises(ValueError):
            ordered_host_responses([success, success], [2, 3])
        self.assertEqual(ordered_host_responses([{"rank": 2}, success], [2, 3]),
                         [{"rank": 2}, {"rank": 3, "exit": None}])
        payload = {"rank": 2, "error": "worker-reported diagnostic"}
        self.assertEqual(ordered_host_responses([payload], [2]), [payload])

    def test_each_pair_can_release_before_the_other_finishes(self):
        good = dict(code=0, complete=8)
        first = [dict(rank=1, exit=good), dict(rank=0, exit=good)]
        second = [dict(rank=2, exit=good), dict(rank=3, exit=None)]
        self.assertTrue(evaluation_finished(first, [0, 1], 8))
        self.assertFalse(evaluation_finished(second, [2, 3], 8))
        second[1]["exit"] = dict(code=0, complete=7)
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            evaluation_finished(second, [2, 3], 8)
        second[1]["exit"] = dict(code=1, complete=8)
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            evaluation_finished(second, [2, 3], 8)
        with self.assertRaises(ValueError):
            evaluation_finished([first[1], second[0]], [0, 1], 8)
