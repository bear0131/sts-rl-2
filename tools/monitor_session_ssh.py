"""Read 8773 receipts with an existing password held for this Windows logon only."""
import sys


def credential_name(peer, port):
    return f"sts-8773/{peer}:{port}"


def main(peer, port, known_hosts, remote):
    import paramiko
    import pywintypes
    import win32cred

    user, host = peer.split("@", 1)
    try:
        record = win32cred.CredRead(credential_name(peer, port), win32cred.CRED_TYPE_GENERIC)
    except pywintypes.error as exc:
        raise RuntimeError(f"8773 登录会话中缺少端口 {port} 的凭据") from exc
    with paramiko.SSHClient() as client:
        client.load_host_keys(known_hosts)
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect(host, port=int(port), username=user, password=record["CredentialBlob"].decode("utf-16-le"),
                       allow_agent=False, look_for_keys=False, timeout=8, banner_timeout=8, auth_timeout=8)
        stdin, stdout, stderr = client.exec_command(remote, timeout=18)
        if remote == "bash -se":
            stdin.write(sys.stdin.buffer.read())
        stdin.channel.shutdown_write()
        sys.stdout.buffer.write(stdout.read())
        sys.stderr.buffer.write(stderr.read())
        return stdout.channel.recv_exit_status()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
