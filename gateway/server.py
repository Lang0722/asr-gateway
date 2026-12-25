"""Starts the gateway:  python -m gateway.server [config.yaml]"""
import logging
import multiprocessing
import os
import signal
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn

log = logging.getLogger("asr-gateway")
current = None      # The Gateway of this worker process


def set_up_logs():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(process)d %(levelname)s %(message)s")


def make_app():
    """Uvicorn calls this once in every worker process."""
    from . import server                      # Not __main__, which is a separate copy
    from .app import Gateway, create_app, load_config
    set_up_logs()
    server.current = Gateway(load_config(os.environ["ASR_CONFIG"]))
    return create_app(server.current)


class DrainingServer(uvicorn.Server):
    """On shutdown, lets people finish speaking before closing connections."""

    async def shutdown(self, sockets=None):
        from . import server
        if server.current:
            seconds = float(os.environ["ASR_DRAIN_SEC"])
            await server.current.drain(seconds, hurry=lambda: self.force_exit)
        await super().shutdown(sockets)


def work(sock):
    """One worker process. All workers accept connections from the same socket."""
    parent = multiprocessing.parent_process()
    if parent:                                # Never outlive the main process
        def follow():
            parent.join()
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=follow, daemon=True).start()
    DrainingServer(uvicorn.Config(
        "gateway.server:make_app", factory=True, access_log=False, log_config=None,
        ws_max_size=2**20,                    # About 30 s of audio in one message
        ws_ping_timeout=40,                   # Answers come late when a client sends much audio
        ws_per_message_deflate=False,         # Audio does not compress, it only costs CPU
    )).run(sockets=[sock])


def supervise(count, sock):
    """Keeps `count` workers running. Returns the exit code."""
    context, stopping, crashes = multiprocessing.get_context("spawn"), threading.Event(), 0
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())

    def start():
        process = context.Process(target=work, args=(sock,))
        process.start()
        return process, time.monotonic()

    workers = [start() for _ in range(count)]
    while not stopping.wait(0.5) and crashes < 5:
        for i, (process, began) in enumerate(workers):
            if not process.is_alive():
                early = time.monotonic() - began < 10
                crashes = crashes + 1 if early else 0
                log.error("worker %s stopped with exit code %s", process.pid, process.exitcode)
                workers[i] = start()
    if not stopping.is_set():
        log.error("Workers keep crashing at startup, giving up")
    for process, _ in workers:
        process.terminate()
    for process, _ in workers:
        process.join()
    return 0 if stopping.is_set() else 1


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "config.yaml"
    os.environ["ASR_CONFIG"] = str(Path(path).resolve())
    set_up_logs()
    # Workers share their metrics through this folder. It must exist before metrics load.
    with tempfile.TemporaryDirectory(prefix="asr-metrics-") as folder:
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = folder
        from .app import load_config
        server = load_config(path)["server"]
        os.environ["ASR_DRAIN_SEC"] = str(server["drain_sec"])
        if server["host"] not in ("127.0.0.1", "localhost") and not server.get("access_token"):
            log.warning("Other computers can connect without a token. Set ASR_ACCESS_TOKEN.")
        sock = socket.create_server((server["host"], server["port"]), backlog=4096)
        log.info("Listening on %s:%s with %s worker(s)", server["host"], server["port"], server["workers"])
        if server["workers"] > 1:
            return supervise(server["workers"], sock)
        work(sock)
        return 0


if __name__ == "__main__":
    sys.exit(main())
