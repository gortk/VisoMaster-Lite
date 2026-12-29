"""Crash-safe file writes: the old file stays intact until the new one is complete."""

from __future__ import annotations

import os
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator


@contextmanager
def atomic_open(
    path: str | os.PathLike, mode: str = "w", encoding: str | None = None
) -> Iterator[IO]:
    """Like open(path, "w"/"wb"), but replaces the target only on success."""
    if mode not in ("w", "wb"):
        raise ValueError(f"atomic_open only writes, got mode {mode!r}")
    target = Path(os.path.realpath(path))  # keep symlinks pointing where they did
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, mode, encoding=encoding) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        # mkstemp creates owner-only files: restore the usual permissions.
        try:
            perms = stat.S_IMODE(os.stat(target).st_mode)
        except FileNotFoundError:
            perms = 0o644
        os.chmod(tmp, perms)
        for attempt in range(10):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:  # Windows: antivirus / indexer holds the file
                if attempt == 9:
                    raise
                time.sleep(0.1)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
