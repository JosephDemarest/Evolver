"""A tiny cross-platform advisory file lock (no third-party deps).

Used to serialize the git-promotion step across concurrent workers - `git commit`
takes an index lock and races otherwise. Uses atomic O_CREAT|O_EXCL; a lock left
by a crashed holder is reclaimed after `stale_s`.
"""
from __future__ import annotations

import os
import time


class FileLock:
    def __init__(self, path: str, timeout: float = 30.0, poll: float = 0.05,
                 stale_s: float = 120.0):
        self.path = path
        self.timeout = timeout
        self.poll = poll
        self.stale_s = stale_s
        self._fd: int | None = None
        self._token: str | None = None   # what we wrote into the lock file; our ownership proof

    def __enter__(self) -> "FileLock":
        end = time.monotonic() + self.timeout
        # Unique per acquisition: pid alone can be reused by the OS, and on POSIX a stale-reclaim
        # could hand `path` to another process; the token lets __exit__ confirm the file is STILL ours.
        token = f"{os.getpid()}:{time.time_ns()}"
        while True:
            try:
                self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._fd, token.encode())
                self._token = token
                return self
            except FileExistsError:
                self._reclaim_if_stale()
                if time.monotonic() > end:
                    raise TimeoutError(f"could not acquire lock {self.path}")
                time.sleep(self.poll)

    def _reclaim_if_stale(self) -> None:
        """Reclaim a lock left by a crashed holder - WITHOUT the classic double-unlink race.

        Instead of `if stale: os.unlink` (where two workers both unlink and the second deletes the
        first's freshly-created lock), we atomically RENAME the stale file to a per-process
        tombstone: only one process can move that specific inode, every other gets an error and
        just retries the O_EXCL create. On Windows the live holder's open handle also blocks the
        rename, so a still-running (merely slow) holder can never be reclaimed."""
        try:
            if time.time() - os.path.getmtime(self.path) <= self.stale_s:
                return
        except OSError:
            return
        tomb = f"{self.path}.stale.{os.getpid()}"
        try:
            os.replace(self.path, tomb)   # atomic single-winner claim of the stale lock
        except OSError:
            return                        # someone else already moved/holds it -> just retry create
        try:
            os.unlink(tomb)
        except OSError:
            pass

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        # Unlink ONLY if the file still carries OUR token. If we were declared stale and a successor
        # reclaimed `path` (legal on POSIX: rename succeeds despite our open fd), it now holds a fresh
        # lock with ITS token -- an unconditional unlink here would delete the NEW owner's lock and
        # break mutual exclusion. Reading first, then unlinking only our own, makes release safe.
        try:
            if self.path_is_ours():
                os.unlink(self.path)
        except OSError:
            pass
        finally:
            self._token = None

    def path_is_ours(self) -> bool:
        """True iff the lock file currently holds the token we wrote on acquire."""
        if self._token is None:
            return False
        try:
            # Close the read handle immediately (with-block): a lingering handle would block the
            # very unlink we're about to do on Windows.
            with open(self.path, encoding="utf-8") as fh:
                return fh.read() == self._token
        except OSError:
            return False        # gone or unreadable -> not ours, nothing to clean up
