import hashlib
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools.snapshot_archive import pack, reconstruct, restore


class SnapshotArchiveTest(unittest.TestCase):
    def test_restore_rank_specific_bytes_from_another_zip_and_preserve_basis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target, basis, packed, output = (root / name for name in ("target.pt", "basis.zip", "snap", "out.pt"))
            blocks = [bytes(range(256)) * 700, b"xyz" * 31000]
            with ZipFile(target, "w") as z:
                z.writestr("data", b"rank-specific metadata" * 2400)
                z.writestr("a", blocks[0])
                z.writestr("small", b"rank-specific trailer")
                z.writestr("b", blocks[1])
            with ZipFile(basis, "w") as z:
                z.writestr("different-prefix/b", blocks[1])
                z.writestr("different-prefix/a", blocks[0])
            original = target.read_bytes()
            meta = pack(target, packed)
            self.assertLess(packed.stat().st_size, len(original) // 10)
            self.assertEqual(reconstruct(packed, basis)["sha256"], hashlib.sha256(original).hexdigest())
            restore(packed, basis, output)
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(output.stat().st_mtime_ns, meta["mtime_ns"])
            with self.assertRaises(FileExistsError):
                restore(packed, basis, output)
            with ZipFile(basis, "w") as z:
                z.writestr("other", b"changed bytes" * 10000)
            failed = root / "failed"
            with self.assertRaisesRegex(ValueError, "missing a recorded member"):
                restore(packed, basis, failed)
            self.assertFalse(failed.exists())
