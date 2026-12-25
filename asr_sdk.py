"""Python SDK for the ASR gateway.

    from asr_sdk import SpeechToText

    with SpeechToText(on_partial=lambda e: print("...", e["text"]),
                      on_final=lambda e: print(e["text"]),
                      language="zh", hotwords=["vLLM", "HBM"]) as stt:
        stt.send_audio(pcm)      # 16 kHz, mono, 16-bit. Call this again and again.

Leaving the `with` block waits for the last sentence. Callbacks run in a
background thread. This file can be copied into another project on its own.
"""
import json
import re
import threading
import time
import wave

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

RATE = 16000


def join(a, b):
    """Adds a sentence. Chinese and Japanese text needs no space in between."""
    wide = r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]"
    if not a or not b or re.search(rf"(\s|{wide})$", a) or re.match(rf"\s|{wide}", b):
        return a + b
    return a + " " + b


class SpeechToText:
    """Options: language, hotwords, punctuation, smoothing, number_format, end_silence_ms, token."""

    def __init__(self, url="ws://127.0.0.1:9000/ws", on_partial=None, on_final=None,
                 on_polished=None, on_error=None, **options):
        self.url, self.options = url, options
        self.on_partial, self.on_final = on_partial, on_final
        # A polished sentence replaces the final that has the same number.
        self.on_polished = on_polished
        self.on_error = on_error or (lambda e: print("ASR error:", e["message"]))
        self.sentences = {}

    @property
    def text(self):
        """Everything finished so far, as one text."""
        text = ""
        for n in sorted(self.sentences):
            text = join(text, self.sentences[n])
        return text

    def start(self):
        self._connection = connect(self.url, max_size=None, proxy=None)
        self.ws = self._connection.__enter__()
        try:
            self.ws.send(json.dumps({"type": "start", **self.options}))
            first = json.loads(self.ws.recv(timeout=15))
            if first["type"] == "error":
                raise RuntimeError(first["message"])
        except BaseException:
            self._connection.__exit__(None, None, None)
            raise
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()
        return self

    def send_audio(self, pcm):
        self.ws.send(bytes(pcm))

    def stop(self, timeout=60):
        """Finishes the last sentence and returns the whole transcript."""
        try:
            self.ws.send(json.dumps({"type": "stop"}))
        except ConnectionClosed:
            pass
        self.thread.join(timeout)
        self._connection.__exit__(None, None, None)
        return self.text

    def _listen(self):
        done = False
        try:
            for message in self.ws:
                event = json.loads(message)
                done = done or event["type"] == "done" or event.get("fatal", False)
                if event["type"] in ("final", "polished"):
                    self.sentences[event["sentence"]] = event["text"]
                # A final in mid-speech also holds the live text of the next sentence.
                for e in filter(None, (event, event.get("next"))):
                    callback = getattr(self, "on_" + e["type"], None)
                    if callback:
                        callback(e)
        except ConnectionClosed:
            pass
        if not done:
            self.on_error({"type": "error", "message": "The connection to the gateway was lost"})

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def transcribe_file(path, realtime=False, **kwargs):
    """Sends a 16 kHz mono 16-bit WAV file and returns the text."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Convert it first: ffmpeg -i input -ar 16000 -ac 1 -c:a pcm_s16le out.wav")
        stt = SpeechToText(**kwargs).start()
        while block := w.readframes(RATE // 10):
            stt.send_audio(block)
            if realtime:
                time.sleep(0.1)
    return stt.stop()
