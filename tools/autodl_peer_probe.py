"""Check only the SSH endpoints of identified clones. Bulk traffic stays on the two hosts."""

import argparse
import concurrent.futures
import itertools
import json
from pathlib import Path
import re
import secrets
import shlex
import subprocess


def ssh(peer, key, known):
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={known}",
        "-i",
        key,
        "-p",
        str(peer["port"]),
        peer["user"] + "@" + peer["host"],
    ]


def gpu(peer, key, known):
    reply = subprocess.run(
        ssh(peer, key, known) + ["nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"],
        capture_output=True,
        timeout=25,
        check=True,
    )
    lines = reply.stdout.decode().strip().splitlines()
    if len(lines) != 1:
        return {"gpu": "", "driver": "", "matches": False}
    name, driver = (item.strip() for item in lines[0].split(",", 1))
    return {
        "gpu": name,
        "driver": driver,
        "matches": (
            name in {"NVIDIA GeForce RTX 5090", "GeForce RTX 5090", "RTX 5090"}
            and re.fullmatch(r"595\.\d+(?:\.\d+)*", driver) is not None
        ),
    }


COMMON = """
import hashlib, os, socket, sys, time
def readn(stream,n):
    data = bytearray()
    while len(data)<n:
        block=stream.read(n-len(data))
        if not block: raise EOFError("short transfer")
        data.extend(block)
    return data
"""
SERVER = (
    COMMON
    + """
nonce=bytes.fromhex(sys.argv[1])
size=int(sys.argv[2])
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    sock.listen(1)
    sock.settimeout(45)
    print(sock.getsockname()[1],flush=True)
    conn,_=sock.accept()
    with conn, conn.makefile('rb') as rx:
        conn.settimeout(45)
        if readn(rx,len(nonce))!=nonce: raise ValueError('nonce')
        for i in range(12): conn.sendall(readn(rx,1))
        up=readn(rx,size)
        conn.sendall(hashlib.sha256(up).digest())
        down=os.urandom(size)
        conn.sendall(hashlib.sha256(down).digest()+down)
        if readn(rx,1)!=b'Y': raise ValueError('receiver checksum')
"""
)
CLIENT = (
    COMMON
    + """
import json, pathlib, statistics, subprocess
root,identity,user,host,port,listener,challenge,size=sys.argv[1:]
size=int(size)
keys=[identity] if identity and pathlib.Path(identity).is_file() else []
for cfg in sorted(pathlib.Path(root).glob('*/cluster.json'),key=lambda p:p.stat().st_mtime,reverse=True):
    key=json.loads(cfg.read_bytes()).get('key')
    if key and key not in keys and pathlib.Path(key).is_file(): keys.append(key)
if not keys: raise RuntimeError('missing cluster SSH identity')
cmd=['ssh','-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ConnectTimeout=10',
     '-o','StrictHostKeyChecking=accept-new','-o','Compression=no','-p',port]
for key in keys: cmd+=['-i',key]
cmd+=['-W','127.0.0.1:'+listener,user+'@'+host]
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as tunnel:
    try:
        out,rx=tunnel.stdin,tunnel.stdout
        out.write(bytes.fromhex(challenge))
        delays=[]
        for i in range(12):
            value=bytes([i])
            t=time.perf_counter(); out.write(value); out.flush()
            if readn(rx,1)!=value: raise ValueError('latency payload')
            if i: delays.append((time.perf_counter()-t)*1000)
        payload=os.urandom(size); digest=hashlib.sha256(payload).digest()
        t=time.perf_counter(); out.write(payload); out.flush()
        if readn(rx,32)!=digest: raise ValueError('upstream checksum')
        sent=time.perf_counter()-t
        expected=readn(rx,32)
        t=time.perf_counter(); down=readn(rx,size); received=time.perf_counter()-t
        if hashlib.sha256(down).digest()!=expected: raise ValueError('downstream checksum')
        out.write(b'Y'); out.flush(); out.close()
        if tunnel.wait(timeout=15): raise RuntimeError('SSH forward failed')
        print(json.dumps(dict(bytes_each_way=size,rtt_ms=statistics.median(delays),
              up_mib_s=size/1048576/sent,down_mib_s=size/1048576/received)))
    finally:
        tunnel.kill()
"""
)


def probe(source, target, cfg, known, size=16 * 1024 * 1024):
    nonce = secrets.token_hex(24)
    key = cfg["ssh_key"]
    interpreter = cfg.get("remote_python", "python3")
    listener_cmd = shlex.join([interpreter, "-u", "-", nonce, str(size)])
    with subprocess.Popen(
        ssh(target, key, known) + [listener_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as listener:
        try:
            listener.stdin.write(SERVER.encode())
            listener.stdin.close()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                line = pool.submit(listener.stdout.readline)
                try:
                    reply = line.result(timeout=20)
                    if not reply:
                        raise RuntimeError(listener.stderr.read().decode(errors="replace").strip() or "peer listener exited")
                    port = int(reply)
                except Exception:
                    listener.kill()
                    raise
            command = shlex.join(
                [
                    "timeout",
                    "65",
                    interpreter,
                    "-",
                    cfg["root"],
                    cfg.get("peer_key", ""),
                    target["user"],
                    target["host"],
                    str(target["port"]),
                    str(port),
                    nonce,
                    str(size),
                ]
            )
            result = subprocess.run(
                ssh(source, key, known) + [command], input=CLIENT.encode(), capture_output=True, check=True, timeout=80
            )
            if listener.wait(timeout=15):
                raise RuntimeError("peer listener did not acknowledge the transfer")
            return json.loads(result.stdout)
        finally:
            listener.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="local JSON containing ssh_key, root, and named peers")
    parser.add_argument("known_hosts", type=Path, help="dedicated host-key file for these clones")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    peers = cfg["peers"]
    if len(peers) != 4:
        parser.error("expected four identified clone endpoints")
    addresses = {(p["host"], int(p["port"])) for p in peers.values()}
    if len(addresses) != len(peers):
        parser.error("two clones have the same SSH endpoint")
    known = str(args.known_hosts.resolve())
    for name, peer in peers.items():
        info = gpu(peer, cfg["ssh_key"], known)
        print(json.dumps(dict(peer=name, **info)), flush=True)
        if not info["matches"]:
            raise SystemExit("GPU or driver differs from the requested hardware")
    failures = 0
    for source, target in itertools.permutations(peers, 2):
        try:
            result = probe(peers[source], peers[target], cfg, known)
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
            detail = exc.stderr.decode(errors="replace").strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            result = {"error": detail}
            failures += 1
        print(json.dumps(dict(source=source, target=target, **result)), flush=True)
    raise SystemExit(int(failures != 0))


if __name__ == "__main__":
    main()
