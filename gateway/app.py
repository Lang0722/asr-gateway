"""The web app of one worker process: connections, limits, health and metrics."""
import asyncio
import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response

from . import metrics
from .asr_client import ASRClient, ASRError
from .number_format import warm_up
from .session import Session
from .smoothing import LLMPolish

log = logging.getLogger("asr-gateway")
PAGE = Path(__file__).with_name("static") / "index.html"
OPTIONS = {"language": str, "punctuation": bool, "smoothing": bool,
           "number_format": bool, "hotwords": list, "end_silence_ms": int}
SETTINGS_FROM_ENV = {"ASR_HOST": ("server", "host"),
           "ASR_ACCESS_TOKEN": ("server", "access_token"), "ASR_BASE_URL": ("asr", "base_url"),
           "ASR_MODEL": ("asr", "model"), "ASR_API_KEY": ("asr", "api_key"),
           "SMOOTHING_LLM_API_KEY": ("smoothing_llm", "api_key")}

START_SEC = 5         # A new client must send its start message within this time
SEND_SEC = 10         # A client that cannot take a message for this long is dropped
FINISH_SEC = 20       # Time to finish the last sentences when we end a connection
MAX_LAG_SEC = 0.5     # A worker that is this far behind takes no new connections
MAX_BUSY = 0.85       # The same for a worker that uses this share of its CPU core

# Reasons to end a connection: code -> (message, WebSocket close code)
ENDINGS = {
    "idle_timeout": ("No audio arrived for too long", 1000),
    "session_limit": ("The connection was open for too long", 1000),
    "restarting": ("The gateway is restarting, please connect again", 1012),
    "slow_client": ("Messages were not read quickly enough", 1008),
    "asr_unavailable": ("The speech model does not answer", 1013),
    "unauthorized": ("Wrong or missing access token", 1008),
    "internal": ("Unexpected error in the gateway", 1011),
}


class BadRequest(Exception):
    pass


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for name, (section, key) in SETTINGS_FROM_ENV.items():
        if os.environ.get(name):
            config[section][key] = os.environ[name]
    return config


def read_options(defaults, message):
    """Combines config.yaml defaults with what this client asked for."""
    options = dict(defaults)
    for name, kind in OPTIONS.items():
        value = message.get(name)
        if value is None:
            continue
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise BadRequest(f"'{name}' must be a {kind.__name__}")
        options[name] = value
    if not re.fullmatch(r"auto|[a-z]{2,3}", options["language"]):
        raise BadRequest("'language' must be auto or a code such as zh or en")
    if not 300 <= options["end_silence_ms"] <= 30000:
        raise BadRequest("'end_silence_ms' must be between 300 and 30000")
    options["hotwords"] = [str(w).strip()[:50] for w in options["hotwords"] if str(w).strip()][:200]
    return options


class Gateway:
    """Everything that the connections of this worker share."""

    def __init__(self, config, asr=None, polish=None):
        self.config = config
        self.token = (config["server"].get("access_token") or "").encode()
        llm = dict(config.get("smoothing_llm") or {})
        self.polish = polish or (LLMPolish(**llm) if llm.get("base_url") else None)
        settings = dict(config["asr"])
        self.final_slots = asyncio.Semaphore(settings.pop("max_parallel_final"))
        self.live_slots = asyncio.Semaphore(config["live"]["max_parallel"])
        self.asr = asr or ASRClient(**settings)
        self.connections = set()
        self.draining = False
        self.lag = self.busy = 0.0

    def refusal(self):
        """Why no new connection is possible right now, or None."""
        if self.draining:
            return "restarting"
        if len(self.connections) >= self.config["limits"]["max_connections"]:
            return "full"
        if self.lag > MAX_LAG_SEC or self.busy > MAX_BUSY:
            return "overloaded"
        return None

    def token_ok(self, value):
        return hmac.compare_digest(str(value).encode(), self.token)

    async def watch(self):
        """Once a second: measure the load and end connections past their limits."""
        limits = self.config["limits"]
        while True:
            before, cpu = time.monotonic(), time.process_time()
            await asyncio.sleep(1)
            now = time.monotonic()
            self.lag = max(now - before - 1, self.lag * 0.7)
            used = (time.process_time() - cpu) / (now - before)
            self.busy = 0.7 * self.busy + 0.3 * used
            metrics.LOOP_LAG.set(self.lag)
            metrics.BUSY.set(self.busy)
            for c in list(self.connections):
                if c.receiving and now - c.last_audio > limits["idle_timeout_sec"]:
                    c.end("idle_timeout")
                elif now - c.began > limits["max_session_min"] * 60:
                    c.end("session_limit")

    async def drain(self, seconds, hurry=lambda: False):
        """Refuses new connections and lets the open ones finish."""
        self.draining = True
        stop_at = time.monotonic() + seconds
        while self.connections and time.monotonic() < stop_at and not hurry():
            await asyncio.sleep(0.1)
        for c in list(self.connections):
            c.end("restarting")
        stop_at = time.monotonic() + FINISH_SEC + 5
        while self.connections and time.monotonic() < stop_at:
            await asyncio.sleep(0.1)


class Connection:
    def __init__(self, gateway, socket):
        self.gw, self.socket = gateway, socket
        self.session = self.task = None
        self.reason = None          # Set when the gateway decides to end this connection
        self.receiving = False      # Waiting for the client
        self.resumable = False      # The client connects again and sends unfinished audio again
        self.gone = False
        self.lock = asyncio.Lock()
        self.began = self.last_audio = time.monotonic()

    def end(self, reason):
        """Stops reading audio. run() then finishes the last sentences."""
        if self.reason is None:
            self.reason = reason
            if self.receiving:
                self.task.cancel()

    async def send(self, event):
        async with self.lock:
            if self.gone:
                return
            try:
                async with asyncio.timeout(SEND_SEC):
                    await self.socket.send_text(json.dumps(event, ensure_ascii=False))
            except TimeoutError:
                self.gone = True
                self.end("slow_client")
            except (RuntimeError, WebSocketDisconnect, OSError):
                self.gone = True              # The client has left

    async def receive(self):
        self.receiving = True
        try:
            message = await self.socket.receive()
        finally:
            self.receiving = False
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code") or 1006)
        return message

    async def run(self, authorized):
        """Returns the reason why the connection ended, for logs and metrics."""
        self.task = asyncio.create_task(self._serve(authorized))
        try:
            try:
                if await self.task:
                    return "done"
            except asyncio.CancelledError:
                if self.reason is None:
                    raise
            except WebSocketDisconnect:
                self.gone = True
                return "client_left"
            except BadRequest as e:
                await self._fail("bad_request", str(e), 1008)
                return "bad_request"
            except ASRError:
                self.reason = "asr_unavailable"
            except Exception:
                log.exception("connection failed")
                self.reason = "internal"
            if self.session and not self.gone and self._finish_first():
                try:
                    async with asyncio.timeout(FINISH_SEC):
                        await self.session.finish()
                except TimeoutError:
                    log.warning("the last sentences did not finish in time")
            await self._fail(self.reason, *ENDINGS[self.reason])
            return self.reason
        finally:
            if self.session:
                await self.session.close()

    def _finish_first(self):
        """Whether the audio we already have still gets its text on this connection."""
        if self.reason == "idle_timeout":
            return True
        # A client that can resume gets better text that way, because no sentence is broken.
        return self.reason in ("restarting", "session_limit") and not self.resumable

    async def _fail(self, code, message, close_code):
        await self.send({"type": "error", "code": code, "message": message, "fatal": True})
        await self._close(close_code)

    async def _close(self, code=1000):
        if not self.gone:
            self.gone = True
            try:
                async with asyncio.timeout(SEND_SEC):
                    await self.socket.close(code)
            except (RuntimeError, WebSocketDisconnect, OSError, TimeoutError):
                pass

    async def _serve(self, authorized):
        """Returns True after a complete recording. Otherwise self.reason says why it ended."""
        gw = self.gw
        await self.socket.accept()
        try:
            async with asyncio.timeout(START_SEC):
                text = (await self.receive()).get("text")
            message = json.loads(text or "null")
        except (TimeoutError, json.JSONDecodeError):
            message = None
        if not isinstance(message, dict) or message.get("type") != "start":
            raise BadRequest('The first message must be {"type": "start"}')
        if gw.token and not authorized and not gw.token_ok(message.get("token", "")):
            self.reason = "unauthorized"
            return False
        options = read_options(gw.config["defaults"], message)
        self.resumable = message.get("resumable") is True
        self.session = Session(gw.asr, options, gw.config["vad"], gw.config["live"],
                               gw.live_slots, gw.final_slots, self.send, gw.polish)
        await self.send({"type": "ready", "sample_rate": 16000, "options": options})

        while self.reason is None:
            message = await self.receive()
            audio = message.get("bytes")
            if audio:
                if len(audio) % 2:
                    raise BadRequest("Audio must be 16-bit PCM, so blocks need an even size")
                await self.session.add_audio(audio)
                self.last_audio = time.monotonic()
            elif message.get("text"):
                try:
                    command = json.loads(message["text"])
                except json.JSONDecodeError:
                    raise BadRequest("Text messages must be JSON") from None
                if isinstance(command, dict) and command.get("type") == "stop":
                    await self.session.finish()
                    await self.send({"type": "done"})
                    await self._close()
                    return True
        return False


def create_app(gateway):
    config = gateway.config

    @asynccontextmanager
    async def lifespan(app):
        await asyncio.to_thread(warm_up)
        problem = await gateway.asr.check()
        log.warning(problem) if problem else log.info("vLLM is ready: %s", gateway.asr.model)
        watcher = asyncio.create_task(gateway.watch())
        yield
        watcher.cancel()
        await gateway.asr.close()
        if gateway.polish:
            await gateway.polish.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    if config["server"].get("web_page", True):
        @app.get("/")
        async def page():
            return FileResponse(PAGE)

    @app.get("/live")
    async def live():
        """The process works. Restart it if this fails."""
        return {"ok": True}

    @app.get("/health")
    async def health():
        """New connections are welcome. Send no traffic if this fails."""
        problem = gateway.refusal() or await gateway.asr.check()
        return JSONResponse({"ok": problem is None, "problem": problem}, 503 if problem else 200)

    @app.get("/metrics")
    async def prometheus():
        return Response(await asyncio.to_thread(metrics.render), media_type="text/plain; version=0.0.4")

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        header = socket.headers.get("authorization", "")
        authorized = bool(gateway.token) and gateway.token_ok(header.removeprefix("Bearer "))
        reason, status = gateway.refusal(), 503
        if gateway.token and header and not authorized:
            reason, status = "unauthorized", 401
        if reason:
            metrics.REFUSED.labels(reason).inc()
            await socket.send_denial_response(
                JSONResponse({"code": reason}, status, {"Retry-After": "1"}))
            return

        connection = Connection(gateway, socket)
        gateway.connections.add(connection)
        metrics.CONNECTIONS.inc()
        outcome = "aborted"
        try:
            outcome = await connection.run(authorized)
        finally:
            gateway.connections.discard(connection)
            metrics.CONNECTIONS.dec()
            metrics.ENDED.labels(outcome).inc()
            log.info("connection ended: reason=%s seconds=%.0f sentences=%d", outcome,
                     time.monotonic() - connection.began,
                     connection.session.count if connection.session else 0)

    return app
