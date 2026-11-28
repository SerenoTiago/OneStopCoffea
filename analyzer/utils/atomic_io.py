"""Atomic file writes: write a temporary file in the destination directory,
flush and fsync it, then ``os.replace`` it onto the final name.  A failure
before the replace leaves any existing file untouched and removes the
temporary file.

The temporary file is created with mode 0666, so the kernel applies the
process umask exactly as for an ordinary ``open()`` (``tempfile.mkstemp``
would force 0600); a replaced destination keeps its existing permissions."""

from __future__ import annotations

import os
import stat
import uuid
from pathlib import Path


def atomicWriteBytes(path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            if path.exists():
                os.fchmod(f.fileno(), stat.S_IMODE(path.stat().st_mode))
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
