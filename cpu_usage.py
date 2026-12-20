"""Próbki CPU macOS i procesów llama.cpp należących do LM Studio."""

import ctypes
import os
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache


@lru_cache(maxsize=1)
def _host():
    lib = ctypes.CDLL(None)
    return lib.host_statistics, lib.mach_host_self()


def cpu_ticks():
    # Mach HOST_CPU_LOAD_INFO, kolejno user, system, idle, nice.
    try:
        statistics, host = _host()
        ticks = (ctypes.c_uint * 4)()
        count = ctypes.c_uint(4)
        if statistics(host, 3, ticks, ctypes.byref(count)) == 0 and count.value == 4:
            return tuple(ticks)
    except (OSError, AttributeError):
        return None


def engine_processes(loaded):
    """PID → (łączny czas CPU w sekundach, RSS w bajtach). Nie czytaj argumentów."""
    expected = sum(m.get("engine") == "llama.cpp" for m in loaded)
    if not expected:
        return {}
    try:
        rows = subprocess.check_output(["ps", "-axww", "-o", "pid=,time=,rss=,comm="],
                                       stderr=subprocess.DEVNULL, timeout=3).decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return {}
    processes = {}
    for line in rows.splitlines():
        if "/.lmstudio/extensions/backends/" not in line or not line.rstrip().endswith("/llama-server"):
            continue
        try:
            pid, elapsed, rss, _ = line.split(None, 3)
            seconds = 0
            for part in elapsed.replace(",", ".").split(":"):
                seconds = seconds * 60 + float(part)
            processes[int(pid)] = seconds, int(rss) * 1024
        except ValueError:
            continue
    return processes if len(processes) == expected else {}


@dataclass(frozen=True)
class CpuUsage:
    total: float = None
    engine: float = None
    pids: tuple = ()
    cores: int = None

    @property
    def share(self):
        if self.total and self.engine is not None and self.engine <= self.total:
            return 100 * self.engine / self.total


class CpuSampler:
    """Oba odczyty odnoszą się do tego samego przedziału i wszystkich rdzeni."""

    def __init__(self):
        self.cores = os.cpu_count()
        self.previous = None

    def sample(self, processes):
        now, ticks = time.monotonic(), cpu_ticks()
        previous = self.previous
        self.previous = now, ticks, processes
        total = engine = None
        if previous:
            start, old_ticks, old_processes = previous
            if ticks and old_ticks:
                delta = [(b - a) % 2**32 for a, b in zip(old_ticks, ticks)]
                if sum(delta):
                    total = 100 * (sum(delta) - delta[2]) / sum(delta)
            if processes and processes.keys() == old_processes.keys() and now > start and self.cores:
                cpu = [value[0] - old_processes[pid][0] for pid, value in processes.items()]
                if min(cpu) >= 0:
                    engine = 100 * sum(cpu) / ((now - start) * self.cores)
        return CpuUsage(total, engine, tuple(sorted(processes)), self.cores)
