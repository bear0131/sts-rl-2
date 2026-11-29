"""The two hosts receive remote code over stdin, including on Windows."""
import io
import unittest
from unittest import mock

from tools import autodl_peer_probe as probe


class ProbeTest(unittest.TestCase):
    @mock.patch.object(probe.subprocess, "run")
    @mock.patch.object(probe.subprocess, "Popen")
    def test_uses_selected_remote_python_and_peer_key(self, popen, run):
        remote = popen.return_value.__enter__.return_value
        remote.stdin = mock.MagicMock()
        remote.stdout = io.BytesIO(b"1234\n")
        remote.wait.return_value = 0
        run.return_value.stdout = b'{"bytes":123}'
        a = {"user": "test", "host": "first", "port": 12345}
        b = {"user": "test", "host": "second", "port": 12346}
        cfg = {"ssh_key": "local-test-key", "root": "/test", "peer_key": "/peer-key",
               "remote_python": "/runtime/bin/python"}
        self.assertEqual(probe.probe(a, b, cfg, "test-hosts"), {"bytes": 123})
        remote.stdin.write.assert_called_once_with(probe.SERVER.encode())
        self.assertIn("/runtime/bin/python -u -", popen.call_args.args[0][-1])
        self.assertIn("/runtime/bin/python - /test /peer-key", run.call_args.args[0][-1])
        self.assertEqual(run.call_args.kwargs["input"], probe.CLIENT.encode())


if __name__ == "__main__":
    unittest.main()
