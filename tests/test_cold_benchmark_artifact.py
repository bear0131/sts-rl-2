import gzip
import os
from pathlib import Path
import tempfile
import unittest

from tools.cold_benchmark_artifact import archive, paths, restore


@unittest.skipUnless(hasattr(os, "O_DIRECTORY"), "requires POSIX directory fsync")
class ColdBenchmarkArtifact(unittest.TestCase):
    def test_verified_restore_and_conflicts(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = (Path(temp) / "probe.cubin").resolve()
            data = bytes(range(256)) * 256
            binary.write_bytes(data)
            binary.chmod(0o640)
            stamp = binary.stat().st_mtime_ns
            receipt = archive(binary)
            self.assertFalse(binary.exists())
            self.assertEqual(restore(binary), receipt)
            self.assertEqual(binary.read_bytes(), data)
            self.assertEqual(binary.stat().st_mtime_ns, stamp)
            self.assertEqual(binary.stat().st_mode & 0o777, 0o640)
            binary.write_bytes(b"different")
            with self.assertRaises(FileExistsError):
                restore(binary)
            with self.assertRaises(FileExistsError):
                archive(binary)
            self.assertEqual(binary.read_bytes(), b"different")

    def test_corruption_and_active_aliases(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = (Path(temp) / "rules.cubin").resolve()
            binary.write_bytes(b"abc")
            alias = binary.with_name("other.cubin")
            os.link(binary, alias)
            with self.assertRaises(ValueError):
                archive(binary)
            alias.unlink()
            alias.symlink_to(binary)
            with self.assertRaises(ValueError):
                archive(alias)
            archive(binary)
            paths(binary)[0].write_bytes(gzip.compress(b"wrong data"))
            with self.assertRaises(OSError):
                restore(binary)
            self.assertFalse(binary.exists())
