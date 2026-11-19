"""Archive closed ZIP or PyTorch snapshots using intact, independently verified payloads."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


FORMAT = "sts2.zip-snapshot/1"
BLOCK = 2 << 20


def payloads(path):
    """Locate large raw member payloads. Headers and rank-specific SB3 data stay in the archive."""
    spans = []
    with ZipFile(path) as archive, path.open("rb") as source:
        for member in archive.infolist():
            if member.file_size < 32768 or member.filename == "data" or not member.compress_size:
                continue
            source.seek(member.header_offset)
            header = source.read(30)
            if len(header) != 30 or header[:4] != b"PK\x03\x04":
                raise ValueError("invalid local ZIP header")
            name_size, extra_size = struct.unpack_from("<HH", header, 26)
            spans.append((source.tell() + name_size + extra_size, member.compress_size))
    end = 0
    for start, size in sorted(spans):
        if start < end or start + size > path.stat().st_size:
            raise ValueError("overlapping or invalid ZIP members")
        yield start, size
        end = start + size


def blocks(source, size):
    while size:
        data = source.read(min(size, BLOCK))
        if not data:
            raise ValueError("truncated snapshot or archive")
        yield data
        size -= len(data)


@contextmanager
def new_file(path):
    """Publish only a complete file, without overwriting a concurrent caller."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".snapshot-", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with staging.open("r+b") as f:
            yield staging
            os.fsync(f.fileno())
        os.link(staging, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        staging.unlink(missing_ok=True)


def pack(source, output):
    source = Path(source)
    before = source.stat()
    digest = hashlib.sha256()
    members = []
    with new_file(output) as temp, ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        with source.open("rb") as raw, archive.open("gaps", "w", force_zip64=True) as gaps:
            for start, size in payloads(source):
                for data in blocks(raw, start - raw.tell()):
                    gaps.write(data)
                    digest.update(data)
                member = hashlib.sha256()
                for data in blocks(raw, size):
                    digest.update(data)
                    member.update(data)
                members.append([start, size, member.hexdigest()])
            for data in blocks(raw, before.st_size - raw.tell()):
                gaps.write(data)
                digest.update(data)
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("source changed during archival")
        if not members:
            raise ValueError("source has no shared ZIP payloads")
        meta = dict(format=FORMAT, size=before.st_size, sha256=digest.hexdigest(), members=members,
                    mode=stat.S_IMODE(before.st_mode), mtime_ns=before.st_mtime_ns)
        archive.writestr("layout.json", json.dumps(meta, separators=(",", ":")))
    return meta


def basis_index(path):
    index = {}
    with path.open("rb") as basis:
        for start, size in payloads(path):
            basis.seek(start)
            member = hashlib.sha256()
            for data in blocks(basis, size):
                member.update(data)
            index[(size, member.hexdigest())] = start
    return index


def reconstruct(snapshot, basis, *, stream=None, index=None):
    basis = Path(basis)
    if index is None:
        index = basis_index(basis)
    digest = hashlib.sha256()
    def copy(source, size):
        for data in blocks(source, size):
            digest.update(data)
            if stream is not None:
                stream.write(data)
    with ZipFile(snapshot) as archive, basis.open("rb") as raw, archive.open("gaps") as gaps:
        meta = json.loads(archive.read("layout.json"))
        if meta["format"] != FORMAT:
            raise ValueError("unknown snapshot archive")
        previous = 0
        for start, size, member in meta["members"]:
            if start < previous or size < 1 or start + size > meta["size"]:
                raise ValueError("invalid snapshot member range")
            copy(gaps, start - previous)
            offset = index.get((size, member))
            if offset is None:
                raise ValueError("basis is missing a recorded member")
            raw.seek(offset)
            copy(raw, size)
            previous = start + size
        copy(gaps, meta["size"] - previous)
        if gaps.read(1) or digest.hexdigest() != meta["sha256"]:
            raise ValueError("restored bytes differ from the original snapshot")
    return meta


def restore(snapshot, basis, output):
    with new_file(output) as temp:
        with temp.open("wb") as stream:
            meta = reconstruct(snapshot, basis, stream=stream)
        temp.chmod(meta["mode"])
        os.utime(temp, ns=(meta["mtime_ns"], meta["mtime_ns"]))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("pack")
    make.add_argument("source", type=Path)
    make.add_argument("archive", type=Path)
    for name in ("verify", "restore"):
        sub = commands.add_parser(name)
        sub.add_argument("archive", type=Path)
        sub.add_argument("basis", type=Path)
        if name == "restore":
            sub.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        result = pack(args.source, args.archive)
    elif args.command == "restore":
        result = restore(args.archive, args.basis, args.output)
    else:
        result = reconstruct(args.archive, args.basis)
    print(json.dumps({k: result[k] for k in ("format", "size", "sha256")}))
