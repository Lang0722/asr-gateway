"""Numbers for Prometheus, collected across all worker processes."""
import os
import re
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client import multiprocess

_SECONDS = (.05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 5, 10, 20)

CONNECTIONS = Gauge("asr_connections", "Open connections", multiprocess_mode="livesum")
REFUSED = Counter("asr_refused_total", "Connections refused", ["reason"])
ENDED = Counter("asr_ended_total", "Connections ended", ["reason"])
AUDIO = Counter("asr_audio_seconds_total", "Audio received")
REQUEST = Histogram("asr_request_seconds", "Time vLLM took", ["kind"], buckets=_SECONDS)
FAILED = Counter("asr_request_failed_total", "Failed vLLM requests", ["kind"])
FINAL_DELAY = Histogram("asr_final_delay_seconds",
                        "From the detected end of a sentence to its final text", buckets=_SECONDS)
LOOP_LAG = Gauge("asr_worker_lag_seconds", "How far the busiest worker is behind",
                 multiprocess_mode="livemax")
BUSY = Gauge("asr_worker_busy_ratio", "CPU use of the busiest worker, 1 = one full core",
             multiprocess_mode="livemax")


def render():
    folder = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not folder:
        return generate_latest()
    # Forget the open connections of workers that crashed.
    for file in Path(folder).glob("gauge_live*_*.db"):
        pid = int(re.search(r"_(\d+)\.db$", file.name)[1])
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            multiprocess.mark_process_dead(pid)
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    return generate_latest(registry)
