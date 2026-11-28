from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
import unittest

from tests.integration.ready_real_actions import advance


class ReadyRealActions(unittest.TestCase):
    def test_issued_once_per_slot_and_owners_can_run_at_the_same_time(self):
        cpu_started, device_started = Event(), Event()

        def host(action, *, previous_observation, batch_combat):
            self.assertEqual((action, previous_observation, batch_combat), (11, "next", True))
            cpu_started.set()
            self.assertTrue(device_started.wait(5))
            return "host output"

        def device(actions, observations):
            device_started.set()
            self.assertTrue(cpu_started.wait(5))
            return {2: "device output"}

        resident = SimpleNamespace(
            slots={2: object()}, games=[None, SimpleNamespace(step=host), None], advance=device
        )
        stats = []
        with ThreadPoolExecutor(1) as executor:
            result = advance(
                executor, stats, resident, [5, 11, 3], [None, "next", None], {0: "already done"}
            )
        self.assertEqual(result, {1: "host output", 2: "device output"})
        self.assertEqual((stats[0]["host"], stats[0]["device"]), (1, 1))
        self.assertGreater(stats[0]["concurrent_ms"], 0)

    def test_all_remaining_work_has_one_owner(self):
        for slots, completed in (({}, {0: 1}), ({1: 1}, {0: 1})):
            resident = SimpleNamespace(slots=slots, advance=lambda *a: dict(slots))
            stats = []
            self.assertEqual(advance(None, stats, resident, [0, 0], [{}, {}], completed), slots)
            self.assertEqual(stats[0]["concurrent_ms"], 0)
        with self.assertRaisesRegex(ValueError, "already advanced"):
            advance(None, [], resident, [0, 0], [{}, {}], {1: 1})
