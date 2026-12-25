"""Sends audio to vLLM's /v1/audio/transcriptions and returns clean text."""
import asyncio
import io
import re
import secrets
import time
import wave

import aiohttp

from . import metrics
from .vad import RATE

# Some vLLM versions leave this header in the text: "language English<asr_text>"
_HEADER = re.compile(r"(?:language\s+[\w-]*\s*)?<asr_text>", re.I)
_SPECIAL = re.compile(r"<\|[^|>]*\|>")
# The same 1-20 characters written 6 or more times in a row is a model loop.
_LOOP = re.compile(r"(.{1,20}?)\1{5,}", re.S)


class ASRError(Exception):
    refused = False      # True when vLLM works but does not accept this request


def http_session(api_key, timeout_sec):
    """No connection cap here: the gateway limits parallel requests itself."""
    return aiohttp.ClientSession(
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=aiohttp.ClientTimeout(total=timeout_sec, sock_connect=3),
        # vLLM drops idle connections after 5 s, so stop reusing them before that.
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=4),
        trust_env=False)           # A company proxy setting must not catch local traffic


def to_wav(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def multipart(fields, wav):
    """Builds the upload by hand, which is much cheaper than a form library."""
    mark = secrets.token_hex(16).encode()
    parts = [b'--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
             % (mark, k.encode(), v.encode()) for k, v in fields.items()]
    parts += [b'--%s\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
              b'Content-Type: audio/wav\r\n\r\n' % mark, wav, b"\r\n--%s--\r\n" % mark]
    return b"".join(parts), "multipart/form-data; boundary=" + mark.decode()


def _shorten_loop(match):
    unit = match.group(1)
    # Long numbers such as 1000000 are not loops.
    return match.group(0) if unit.strip().isdigit() else unit


def _letters(text):
    return re.sub(r"[\W_]+", "", text).lower()


def clean(text):
    text = _SPECIAL.sub("", _HEADER.sub("", text or ""))
    return _LOOP.sub(_shorten_loop, text).strip()


class ASRClient:
    TRIP_AFTER, PAUSE_SEC = 5, 2
    RETRY_AFTER = (0.3, 1, 2, 4)    # Final text survives an outage of several seconds

    def __init__(self, base_url, model, api_key="EMPTY", timeout_sec=15):
        self.url, self.model = base_url.rstrip("/"), model
        self._key, self._timeout, self._http = api_key, timeout_sec, None
        self._failures, self._paused_until = 0, 0.0

    @property
    def http(self):
        if self._http is None:
            self._http = http_session(self._key, self._timeout)
        return self._http

    @property
    def paused(self):
        """True during an outage: live text stops, so vLLM can recover."""
        return time.monotonic() < self._paused_until

    def _count(self, ok):
        self._failures = 0 if ok else self._failures + 1
        if self._failures >= self.TRIP_AFTER:
            self._paused_until = time.monotonic() + self.PAUSE_SEC

    async def transcribe(self, samples, language="auto", hotwords=(), final=False):
        kind = "final" if final else "live"
        fields = {"model": self.model, "response_format": "json", "temperature": "0"}
        # vLLM does not know Qwen's name for Cantonese, but the model detects it by itself.
        if language not in ("", "auto", "yue"):
            fields["language"] = language
        # Nobody speaks more than about 10 tokens a second, so this only stops endless loops.
        fields["max_completion_tokens"] = str(50 + 15 * len(samples) // RATE)
        context = ", ".join(hotwords)
        if context:
            fields["prompt"] = context
        body, content_type = multipart(fields, to_wav(samples))

        for pause in (0, *self.RETRY_AFTER) if final else (0,):
            await asyncio.sleep(pause)
            began, retry, refused = time.monotonic(), True, False
            try:
                async with self.http.post(self.url + "/audio/transcriptions", data=body,
                                          headers={"Content-Type": content_type}) as r:
                    if r.status == 200:
                        text = clean((await r.json(content_type=None)).get("text", ""))
                        metrics.REQUEST.labels(kind).observe(time.monotonic() - began)
                        self._count(ok=True)
                        # On near-silent audio the model can repeat the hotword list.
                        return "" if context and _letters(text) == _letters(context) else text
                    error = f"vLLM answered {r.status}: {(await r.text())[:300]}"
                    refused = 400 <= r.status < 500 and r.status != 429
            except asyncio.TimeoutError:
                error, retry = f"vLLM took longer than {self._timeout} s", False
            except (aiohttp.ClientError, ValueError, AttributeError, OSError) as e:
                error = f"Cannot use vLLM at {self.url}: {type(e).__name__} {e}"
            metrics.FAILED.labels(kind).inc()
            if refused:                       # This user's settings are wrong, vLLM is fine
                break
            self._count(ok=False)
            if not retry:
                break
        problem = ASRError(error)
        problem.refused = refused
        raise problem

    async def check(self):
        """Returns None when vLLM is ready, otherwise a readable problem."""
        try:
            async with self.http.get(self.url + "/models",
                                     timeout=aiohttp.ClientTimeout(total=3)) as r:
                r.raise_for_status()
                names = [m["id"] for m in (await r.json(content_type=None))["data"]]
        except Exception as e:
            return f"Cannot reach vLLM at {self.url} ({type(e).__name__}: {e})"
        if self.model not in names:
            return f"vLLM has no model called '{self.model}'. It has: {', '.join(names)}"
        return None

    async def close(self):
        if self._http:
            await self._http.close()
