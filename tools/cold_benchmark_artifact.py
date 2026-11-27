"""Losslessly archive a closed benchmark binary alongside its original path."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


EXTENSIONS = {".a", ".bc", ".cubin", ".fatbin", ".ltoir", ".o", ".ptx"}


def copy_digest(source, sink=None):
    h = hashlib.sha256()
    size = 0
    while chunk := source.read(1024 * 1024):
        h.update(chunk)
        size += len(chunk)
        if sink is not None:
            sink.write(chunk)
    return h.hexdigest(), size


def sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def paths(path):
    return Path(str(path) + ".cold.gz"), Path(str(path) + ".cold.json")


def identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def archive(path):
    if path.suffix not in EXTENSIONS or path.resolve() != path or not path.is_file():
        raise ValueError(f"expected an absolute, regular benchmark binary: {path}")
    compressed, manifest = paths(path)
    with path.open("rb") as src, tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        original = os.fstat(src.fileno())
        if original.st_nlink != 1 or not stat.S_ISREG(original.st_mode):
            raise ValueError(f"shared or nonregular artifact: {path}")
        with gzip.GzipFile(filename="", fileobj=tmp, mode="wb", mtime=0, compresslevel=3) as z:
            digest, size = copy_digest(src, z)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.seek(0)
        with gzip.GzipFile(fileobj=tmp, mode="rb") as z:
            if copy_digest(z) != (digest, size):
                raise OSError(f"archive verification failed: {path}")
        if not compressed.exists():
            os.link(tmp.name, compressed)
        else:
            if compressed.is_symlink():
                raise ValueError(compressed)
            with gzip.open(compressed, "rb") as z:
                if copy_digest(z) != (digest, size):
                    raise FileExistsError(compressed)
        record = dict(name=path.name, sha256=digest, size=size,
                      mode=stat.S_IMODE(original.st_mode), mtime_ns=original.st_mtime_ns)
        if not manifest.exists():
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as meta:
                json.dump(record, meta, sort_keys=True)
                meta.flush()
                os.fsync(meta.fileno())
                os.link(meta.name, manifest)
        elif manifest.is_symlink() or json.loads(manifest.read_bytes()) != record:
            raise FileExistsError(manifest)
        sync_dir(path.parent)
        if identity(path.lstat()) != identity(original) or path.stat().st_nlink != 1:
            raise RuntimeError(f"artifact changed during verification: {path}")
        path.unlink()
        sync_dir(path.parent)
        return record


def restore(path):
    if path.suffix not in EXTENSIONS or path.resolve() != path:
        raise ValueError(path)
    compressed, manifest = paths(path)
    if compressed.is_symlink() or manifest.is_symlink():
        raise ValueError("archive sidecars must be regular files")
    record = json.loads(manifest.read_bytes())
    if record["name"] != path.name:
        raise ValueError("archive receipt belongs to a different file")
    expected = record["sha256"], record["size"]
    if path.exists():
        with path.open("rb") as f:
            if copy_digest(f) == expected:
                return record
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        with gzip.open(compressed, "rb") as z:
            if copy_digest(z, tmp) != expected:
                raise OSError(f"restore verification failed: {path}")
        tmp.flush()
        os.fchmod(tmp.fileno(), record["mode"])
        os.utime(tmp.fileno(), ns=(record["mtime_ns"], record["mtime_ns"]))
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
        sync_dir(path.parent)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("archive", "restore"))
    parser.add_argument("file", type=Path, nargs="+", help="original absolute artifact path")
    args = parser.parse_args()
    for file in args.file:
        print(json.dumps((archive if args.operation == "archive" else restore)(file)))
