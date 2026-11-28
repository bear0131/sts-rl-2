import sqlite3
import unittest

from tools.sampler_timeline import intersection, summarize


class SamplerTimelineTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text);
            INSERT INTO NVTX_EVENTS VALUES (100,200,'step'),(90,120,'host'),(130,150,'host'),(149,175,'host');
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES (1,'packed_apply_selected'),(2,'branch_live_vectors'),(3,'qkv_project');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName, blockX, blockY, blockZ,
                gridX, gridY, gridZ, registersPerThread, deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (80,140,1,2,1,1,8192,1,1,255,0),(125,150,2,128,1,1,512,1,1,64,0),
                (170,190,3,128,1,1,512,1,1,48,0),(100,200,3,128,1,1,512,1,1,48,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (185,220,0);
        """)

    def test_overlapping_streams_and_window_ends(self):
        r = summarize(self.db, "step", host_ranges=["host"])
        self.assertEqual(r["gpu_active_ms"], 80 / 1e6)
        self.assertEqual(r["gpu_idle_ms"], 20 / 1e6)
        self.assertEqual(r["rules_and_inputs_fraction_of_gpu_active"], 50 / 80)
        self.assertEqual(r["rules_inputs_and_idle_fraction_of_window"], .7)
        self.assertEqual(r["host"]["host"], dict(calls=3, wall_ms=65 / 1e6, gpu_active_ms=45 / 1e6, gpu_idle_ms=20 / 1e6))
        self.assertEqual(r["kernels"]["packed_apply_selected"]["launches"][0]["registers_per_thread"], 255)
        self.assertEqual(r["group_union_ms"]["student"], 20 / 1e6)

    def test_missing_or_ambiguous_window(self):
        with self.assertRaisesRegex(ValueError, "found 0"):
            summarize(self.db, "missing")
        self.db.execute("INSERT INTO NVTX_EVENTS VALUES (101,199,'step')")
        with self.assertRaisesRegex(ValueError, "found 2"):
            summarize(self.db, "step")

    def test_empty_device_and_disjoint_intersection(self):
        with self.assertRaisesRegex(ValueError, "no kernels"):
            summarize(self.db, "step", device=2)
        self.assertEqual(intersection([(1,4),(2,3),(5,6)], [(6,8),(7,9)]), 0)
