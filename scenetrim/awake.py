"""Keeps the computer from going to sleep while a long search runs unattended."""

from __future__ import annotations

import shutil
import subprocess
from typing import Optional


class KeepAwake:
    """Holds a systemd sleep inhibitor for as long as it is switched on.

    The lock belongs to a ``systemd-inhibit cat`` child that reads from a pipe this process holds
    open. If the app exits in any way, even a crash, the pipe closes, ``cat`` ends and the lock is
    released, so the computer can never be left unable to sleep. The screen may still dim or lock.
    Where systemd-inhibit does not exist this does nothing.
    """

    def __init__(self, who: str) -> None:
        self.who = who
        self._proc: Optional[subprocess.Popen] = None

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, why: str) -> bool:
        if self.active:
            return True
        self._proc = None
        tool, cat = shutil.which("systemd-inhibit"), shutil.which("cat")
        if not tool or not cat:
            return False
        try:
            self._proc = subprocess.Popen(
                [tool, "--what=sleep", f"--who={self.who}", f"--why={why}", "--mode=block", cat],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip
        except OSError:
            return False
        try:
            self._proc.wait(timeout=0.3)  # refused (no logind, no permission): it exits at once
        except subprocess.TimeoutExpired:
            return True
        self._proc = None
        return False

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
