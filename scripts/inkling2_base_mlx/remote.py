"""Read single tensors out of a remote safetensors file with HTTP range requests.

The Inkling 2 Mini Base checkpoint is one 19.5 GB file. A 16 GB Mac with 13 GiB
of free disk cannot hold it, so every reader here pulls only the byte ranges it
needs and keeps nothing on disk.
"""

import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

REPO = "thinkingmachines/Inkling-2-Mini-Base"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
WEIGHT_FILE = "model-00001-of-00001.safetensors"

_NP_DTYPES = {
    "F32": np.float32,
    "BF16": np.uint16,  # viewed as bfloat16 once it is an mx.array
    "U8": np.uint8,
    "F8_E4M3": np.uint8,  # raw e4m3 bytes, as mx.load returns them
}


def repo_url(name: str, repo: str = REPO, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


class RemoteSafetensors:
    def __init__(self, url: str | None = None, threads: int = 6):
        self.url = url or repo_url(WEIGHT_FILE)
        self.threads = threads
        self.bytes_read = 0
        (n,) = struct.unpack("<Q", self._get(0, 8))
        self.header = json.loads(self._get(8, 8 + n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n

    def _get(self, start: int, stop: int) -> bytes:
        last = None
        for attempt in range(8):
            try:
                r = requests.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{stop - 1}", "User-Agent": "curl"},
                    timeout=180,
                )
                r.raise_for_status()
                if len(r.content) != stop - start:
                    raise IOError(f"short read {len(r.content)} of {stop - start}")
                self.bytes_read += stop - start
                return r.content
            except Exception as e:  # network errors are retried
                last = e
                time.sleep(2 * (attempt + 1))
        raise IOError(f"range {start}-{stop} failed: {last}")

    def _read(self, start: int, stop: int) -> bytes:
        chunk = 48 << 20
        parts = [(s, min(s + chunk, stop)) for s in range(start, stop, chunk)]
        if len(parts) == 1:
            return self._get(*parts[0])
        with ThreadPoolExecutor(self.threads) as ex:
            return b"".join(ex.map(lambda p: self._get(*p), parts))

    def names(self) -> list[str]:
        return list(self.header)

    def nbytes(self, name: str) -> int:
        a, b = self.header[name]["data_offsets"]
        return b - a

    def fetch(self, names: list[str]) -> dict[str, np.ndarray]:
        """Fetch tensors, merging neighbours into one request."""
        spans = sorted((self.header[n]["data_offsets"], n) for n in names)
        out: dict[str, np.ndarray] = {}
        i = 0
        while i < len(spans):
            j = i
            stop = spans[i][0][1]
            while j + 1 < len(spans) and spans[j + 1][0][0] - stop <= (1 << 20):
                j += 1
                stop = max(stop, spans[j][0][1])
            start = spans[i][0][0]
            blob = self._read(self.base + start, self.base + stop)
            for (a, b), name in spans[i : j + 1]:
                info = self.header[name]
                dt = np.dtype(_NP_DTYPES[info["dtype"]])
                arr = np.frombuffer(blob, dtype=dt, count=(b - a) // dt.itemsize, offset=a - start)
                out[name] = arr.reshape(info["shape"])
            i = j + 1
        return out

    def dtype(self, name: str) -> str:
        return self.header[name]["dtype"]
