"""Retrieve only the pinned RTDL benchmark inputs, without executing upstream code.

2022 uses HTTP ranges over its uncompressed tar. 2021 is read sequentially from
gzip, with an explicit transfer cap. Only SHA-256 verified members are promoted.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import urllib.request

URLS = {
    "RTDL 2021": "https://dl.dropboxusercontent.com/s/o53umyg6mn3zhxy/data.tar.gz",
    "RTDL 2022": "https://dl.dropboxusercontent.com/s/r0ef3ij3wl049gl/data.tar",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class BudgetReader:
    def __init__(self, response, rate, limit):
        self.response, self.rate, self.limit = response, rate, limit
        self.used, self.start = 0, time.monotonic()

    def read(self, n):
        if self.used + n > self.limit:
            raise RuntimeError("Compressed transfer cap reached")
        result = self.response.read(n)
        self.used += len(result)
        time.sleep(max(0, self.used / self.rate - (time.monotonic() - self.start)))
        return result


class RemoteTar(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.cache_start, self.cache = url, 0, 0, b""
        self.bytes_read, self.calls = 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            raise ValueError("Unbounded remote read forbidden")
        if self.pos >= self.size:
            return b""
        if not (self.cache_start <= self.pos and self.pos + n <= self.cache_start + len(self.cache)):
            end = min(self.size - 1, self.pos + max(n, 65536) - 1)
            with self.open_range(self.pos, end) as r:
                self.cache = r.read(end - self.pos + 1)
            self.cache_start = self.pos
            self.bytes_read += len(self.cache)
        off = self.pos - self.cache_start
        data = self.cache[off:off+n]
        self.pos += len(data)
        return data

    def open_range(self, start, end):
        self.calls += 1
        r = urllib.request.urlopen(urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}), timeout=45)
        expected = f"bytes {start}-{end}/{self.size}"
        if r.status != 206 or r.headers.get("Content-Range") != expected:
            r.close()
            raise RuntimeError(f"Range response mismatch at {start}")
        return r


def main():
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--receipt", type=Path, required=True)
    cli.add_argument("--package", choices=tuple(URLS), required=True)
    cli.add_argument("--rate-mib", type=float, default=3)
    cli.add_argument("--gzip-cap-mib", type=int, default=1024)
    args = cli.parse_args()
    if args.rate_mib <= 0 or args.gzip_cap_mib <= 0:
        cli.error("Rate and transfer cap must be positive")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["package"] == args.package]
    want = {r["relative_path"]: r["expected_sha256"] for r in rows}
    for name in want:
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or len(p.parts) != 2:
            raise ValueError("Invalid pinned member")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(package=args.package, source=URLS[args.package], rate_mib=args.rate_mib,
                   gzip_cap_mib=args.gzip_cap_mib, files=[], members_scanned=0,
                   code_sha256=digest(Path(__file__)), members=[])
    rate = args.rate_mib * 1024**2

    def save():
        tmp = args.receipt.with_suffix(".partial.json")
        tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        tmp.replace(args.receipt)

    pending = set(want)
    for name in sorted(want):
        p = args.root / name
        if p.exists():
            if digest(p) != want[name]:
                raise RuntimeError(f"Existing input hash mismatch: {name}")
            receipt["files"].append(dict(path=name, status="reused", sha256=want[name], bytes=p.stat().st_size))
            pending.remove(name)
    save()
    remote, response, limited = None, None, None
    try:
        if not pending:
            receipt["status"] = "complete"
            return
        if args.package == "RTDL 2022":
            remote = RemoteTar(URLS[args.package])
            archive = tarfile.open(fileobj=remote, mode="r:")
        else:
            response = urllib.request.urlopen(URLS[args.package], timeout=45)
            limited = BudgetReader(response, rate, args.gzip_cap_mib * 1024**2)
            archive = tarfile.open(fileobj=limited, mode="r|gz", bufsize=65536)
        with archive:
            for member in archive:
                receipt["members_scanned"] += 1
                receipt["members"].append(dict(name=member.name, bytes=member.size,
                                               offset=member.offset_data))
                if limited:
                    print(json.dumps(dict(member=member.name, bytes=member.size,
                                          compressed_read=limited.used)), flush=True)
                name = "/".join(Path(member.name.replace("\\", "/")).parts[-2:])
                if name not in pending or not member.isfile():
                    continue
                dest = args.root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                partial = dest.with_suffix(dest.suffix + ".partial")
                print(json.dumps(dict(reading=name, bytes=member.size)), flush=True)
                h = hashlib.sha256()
                if remote:
                    stream = remote.open_range(member.offset_data, member.offset_data + member.size - 1)
                else:
                    stream = archive.extractfile(member)
                total, start = 0, time.monotonic()
                with stream, partial.open("wb") as target:
                    while total < member.size:
                        chunk = stream.read(min(65536, member.size-total))
                        if not chunk:
                            raise EOFError(name)
                        target.write(chunk)
                        h.update(chunk)
                        total += len(chunk)
                        if remote:
                            time.sleep(max(0, total / rate - (time.monotonic()-start)))
                if h.hexdigest() != want[name]:
                    raise RuntimeError(f"Downloaded input hash mismatch: {name}")
                if dest.exists():
                    raise RuntimeError(f"Input appeared during download: {name}")
                partial.rename(dest)
                pending.remove(name)
                receipt["files"].append(dict(path=name, status="downloaded", sha256=h.hexdigest(), bytes=total))
                save()
                print(json.dumps(dict(verified=name, remaining=len(pending))), flush=True)
                if not pending:
                    break
        if pending:
            raise RuntimeError("Archive ended before all pinned members were found")
        receipt["status"] = "complete"
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if response:
            response.close()
        receipt["missing"] = sorted(pending)
        if remote:
            receipt.update(index_bytes=remote.bytes_read, http_calls=remote.calls, archive_bytes=remote.size)
        if limited:
            receipt["compressed_bytes_read"] = limited.used
        save()


if __name__ == "__main__":
    main()
