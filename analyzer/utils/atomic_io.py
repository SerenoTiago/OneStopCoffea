"""Atomic file writes: write a temporary file in the destination directory,
flush and fsync it, then ``os.replace`` it onto the final name.  A failure
before the replace leaves any existing file untouched and removes the
temporary file."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomicWriteBytes(path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return path
