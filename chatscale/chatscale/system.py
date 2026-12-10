"""Record the machine a run happened on. Timing and memory numbers are only
meaningful next to this; accuracy numbers do not depend on it."""
from __future__ import annotations

import os
import platform
import sys

import psutil


def hardware_info() -> dict:
    vm = psutil.virtual_memory()
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 2**30, 1),
        "python": sys.version.split()[0],
    }
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    return info


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (best effort per OS)."""
    try:
        import resource  # Unix only
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    except ImportError:
        p = psutil.Process(os.getpid())
        mi = p.memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20
