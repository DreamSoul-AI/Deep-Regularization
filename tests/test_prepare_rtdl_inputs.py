import io
import unittest
from unittest.mock import patch

from studies.feature_ranking.prepare_rtdl_inputs import BudgetReader, RemoteTar


class Response(io.BytesIO):
    def __init__(self, payload=b"", status=200, headers=None):
        super().__init__(payload)
        self.status = status
        self.headers = headers or {}


class DownloadContracts(unittest.TestCase):
    def test_remote_tar_skips_unrequested_payload(self):
        requests = []

        def respond(req, timeout):
            if req.get_method() == "HEAD":
                return Response(headers={"Content-Length": "3000000"})
            header = req.get_header("Range")
            requests.append(header)
            start, end = map(int, header.removeprefix("bytes=").split("-"))
            return Response(b"x" * (end-start+1), 206,
                            {"Content-Range": f"bytes {start}-{end}/3000000"})

        with patch("urllib.request.urlopen", side_effect=respond):
            remote = RemoteTar("https://example.org/public.tar")
            self.assertEqual(remote.read(512), b"x"*512)
            remote.seek(2000000)
            self.assertEqual(remote.read(512), b"x"*512)
            self.assertEqual(remote.bytes_read, 131072)
            self.assertEqual(len(requests), 2)

    def test_server_ignoring_range_is_rejected(self):
        with patch("urllib.request.urlopen", side_effect=[
            Response(headers={"Content-Length": "100000"}),
            Response(b"wrong", 200),
        ]):
            remote = RemoteTar("https://example.org/public.tar")
            with self.assertRaisesRegex(RuntimeError, "Range response mismatch"):
                remote.read(512)

    def test_wrong_range_is_rejected(self):
        with patch("urllib.request.urlopen", side_effect=[
            Response(headers={"Content-Length": "100000"}),
            Response(b"wrong", 206, {"Content-Range": "bytes 0-4/100000"}),
        ]):
            remote = RemoteTar("https://example.org/public.tar")
            with self.assertRaisesRegex(RuntimeError, "Range response mismatch"):
                remote.read(512)

    def test_gzip_cap_checked_before_read(self):
        response = Response(b"123456789")
        reader = BudgetReader(response, 1e9, 4)
        self.assertEqual(reader.read(4), b"1234")
        with self.assertRaisesRegex(RuntimeError, "cap reached"):
            reader.read(1)
        self.assertEqual(response.tell(), 4)


if __name__ == "__main__":
    unittest.main()
