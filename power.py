"""The power source of this Mac. On battery, macOS can turn on Low Power Mode, which slows
the CPU; SAB's thermal monitor does not see that, so latency measured on battery is not
comparable with latency measured on AC."""

from __future__ import annotations

import platform
import subprocess
import threading
from collections.abc import Callable
from typing import Self


def on_ac_power() -> bool:
    """True when the Mac draws from the power adapter. Other systems count as AC."""
    if platform.system() != "Darwin":
        return True
    status = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    return "'AC Power'" in status


class PowerWatcher:
    """Polls the power source in a thread while open. `saw_battery` is True when any poll found battery.

    It polls once on entry and once on exit, so a block shorter than the interval is still checked.
    """

    def __init__(self, interval_s: float = 5.0, read: Callable[[], bool] = on_ac_power):
        self.interval_s = interval_s
        self.read = read
        self.saw_battery = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> None:
        if not self.read():
            self.saw_battery = True

    def _poll_until_stopped(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll_once()

    def __enter__(self) -> Self:
        self.poll_once()
        self._thread = threading.Thread(target=self._poll_until_stopped, name="power-watcher", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.poll_once()
