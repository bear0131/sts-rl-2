import unittest
import weakref

from sts2.search.state_pages import DevicePages


class DevicePageLifetime(unittest.TestCase):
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
