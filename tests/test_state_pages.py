import unittest
import weakref

from sts2.search.state_pages import DevicePages, SlotPages


class DevicePageLifetime(unittest.TestCase):
    def test_turn_record_follows_each_native_branch_in_the_slot_address_table(self):
        import torch
        from types import SimpleNamespace
        from sts2.search.flex_stream import StreamingPool

        pool = StreamingPool.__new__(StreamingPool)
        pool.m, pool.budget_cap, pool.layout = 3, 5, 13008
        pool.arena = torch.zeros(pool.m * pool.budget_cap, dtype=torch.int64)
        pool.upload = lambda values, _dtype: torch.tensor(values, dtype=torch.int64)
        for record_bytes in (16, 96):
            with self.subTest(record_bytes=record_bytes):
                width = pool.layout + record_bytes
                pool.state_pages = SimpleNamespace(state_bytes=width)
                blocks = {1: torch.empty((2, width), dtype=torch.uint8),
                          2: torch.empty((5, width), dtype=torch.uint8)}
                pool.publish_slot_blocks(blocks)
                addresses = pool.arena.view(pool.m, -1)
                self.assertEqual(addresses[0].tolist(), [0] * 5)
                for root, block in blocks.items():
                    expected = [row.data_ptr() for row in block] + [0] * (5 - len(block))
                    self.assertEqual(addresses[root].tolist(), expected)
                    self.assertTrue(all(address % 16 == 0 for address in expected))

    def test_slot_addresses_change_only_on_growth(self):
        installs = []
        pages = SlotPages(2, 8, 7, bytearray)
        first = pages.acquire([((0, 1), 5)], installs.append)
        with self.assertRaises(ValueError):
            pages.acquire([((0, 2), 1)], installs.append)
        with self.assertRaises(RuntimeError):
            pages.close()
        pages.release(first.values())
        second = pages.acquire([((0, 2), 2), ((1, 1), 8)], installs.append)
        self.assertEqual([list(batch) for batch in installs], [[0], [1]])
        with self.assertRaises(ValueError):
            pages.release(first.values())
        self.assertEqual(pages.statistics()["leased_jobs"], 10)
        pages.release(second.values())
        third = pages.acquire([((0, 3), 8)], installs.append)
        self.assertEqual(list(installs[-1]), [0])
        self.assertEqual(pages.statistics()["allocated_state_bytes"], 16 * 7)
        pages.release(third.values())
        pages.close()
        self.assertEqual(pages.statistics()["allocated_state_bytes"], 0)
        self.assertEqual(pages.statistics()["peak_allocated_state_bytes"], 16 * 7)

    def test_failed_pointer_publication_keeps_existing_slots(self):
        pages = SlotPages(2, 8, 1, bytearray)
        owner = pages.acquire([((0, 1), 5)], lambda _: None)
        def fail(_):
            raise MemoryError("staging")
        with self.assertRaises(MemoryError):
            pages.acquire([((1, 1), 4)], fail)
        self.assertEqual(set(pages.blocks), {0})
        self.assertEqual(pages.statistics()["leased_jobs"], 5)
        pages.release(owner.values())
        pages.close()
        pages.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pages.acquire([((1, 1), 4)], lambda _: None)

    def test_close_releases_the_pool_held_by_its_allocator(self):
        class Block:
            def data_ptr(self):
                return 4096

        class Pool:
            def allocate(self, count):
                return Block()

        pool = Pool()
        pages = pool.pages = DevicePages(1, 16, 8, pool.allocate)
        pool_ref = weakref.ref(pool)
        del pool
        leases, _ = pages.acquire([("root", 16)])
        with self.assertRaisesRegex(RuntimeError, "live"):
            pages.close()
        self.assertIsNotNone(pool_ref())
        pages.release(leases.values())
        pages.close()
        self.assertIsNone(pool_ref())
        pages.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pages.acquire([("root", 16)])
