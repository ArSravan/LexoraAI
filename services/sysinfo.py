"""What the running process uses: shown on the Dashboard so a deployment's memory can be watched (the free hosting tier has a ceiling)."""
from __future__ import annotations

import sys


def memory_mb() -> float | None:
    """Resident memory of this process in MB, or None where it cannot be read (Windows without extra packages)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError):
        pass
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # the PEAK, which is the safer number to watch
        return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except (ImportError, ValueError, OSError):
        return None
