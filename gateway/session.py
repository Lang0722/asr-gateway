"""One connected user: audio goes in, text events come out.

How a sentence is read:
  live     while the person speaks, everything said so far is sent again and again
  pause    after a short pause, the complete audio so far is read (the second pass)
  stop     that result becomes final. If more was said since then, the complete audio
           is read once more first
  split    long speech is split where the model itself ends a sentence, so the
           audio stays short and no sentence is broken
"""
import asyncio
import logging
import time

import numpy as np

from . import metrics
from .asr_client import ASRError
from .live_text import LiveText, end_of_sentence
from .number_format import format_numbers, strip_punctuation
from .smoothing import smooth
from .vad import FRAME, FRAME_MS, RATE, SentenceSplitter

log = logging.getLogger("asr-gateway")


class Sentence:
    def __init__(self, number):
        self.number = number
        self.live_text = LiveText()
        self.newest = ""             # Newest text from the model
        self.newest_size = 0         # Samples it was made from. The same size means the same audio
        self.requested = 0           # Samples of the newest live request
        self.pause_task, self.pause_size = None, 0
        self.tested = set()          # Places to split that were already checked


class Session:
    MAX_WAITING = 8    # Finished sentences waiting for vLLM before we stop reading audio

    def __init__(self, asr, options, vad, live, live_slots, final_slots, send, polish=None):
        self.asr, self.opt, self.live = asr, options, live
        self.live_slots, self.final_slots = live_slots, final_slots
        self.send, self.polish = send, polish
        vad = dict(vad)
        self.split_after = vad.pop("split_after_sec") * RATE
        self.splitter = SentenceSplitter(**vad, end_silence_ms=options["end_silence_ms"])
        self.count = 0
        self.now = None              # The open sentence
        self.live_task, self.last_live = None, 0.0
        self.finished = asyncio.Queue(self.MAX_WAITING)
        self.worker = asyncio.create_task(self._final_worker())
        self.tasks = set()

    def _run(self, work):
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    # ---- audio in ----------------------------------------------------------

    async def add_audio(self, data):
        # Large blocks are handled in pieces so other users are not held up.
        samples = np.frombuffer(data, dtype="<i2").astype(np.int16)
        metrics.AUDIO.inc(len(samples) / RATE)
        for i in range(0, len(samples), RATE):
            await self._handle(self.splitter.feed(samples[i:i + RATE]))
            self._maybe_refresh_live()
            await asyncio.sleep(0)

    async def finish(self):
        """The user pressed stop: wait until every sentence has been sent."""
        await self._handle(self.splitter.flush())
        await self.finished.put(None)
        await self.worker
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def close(self):
        tasks = [self.worker, *self.tasks]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle(self, events):
        for kind, info in events:
            if kind == "start":
                self.count += 1
                self.now, self.last_live = Sentence(self.count), 0.0
                await self.send({"type": "speech_start", "sentence": self.count})
                continue
            now, audio = self.now, info["audio"] if info else self.splitter.audio()
            if kind == "pause":
                # Let a running request finish first, so a slow GPU still shows progress.
                now.pause_task = self._run(self._read_at_pause(now, audio, self._running(now)))
                now.pause_size = len(audio)
                continue
            useful = []
            for task, size in ((self.live_task, now.requested), (now.pause_task, now.pause_size)):
                if task and not task.done():
                    if size == len(audio):
                        useful.append(task)   # Already reading exactly this audio
                    else:
                        task.cancel()         # Made from less audio. Frees the GPU
            info.update(sentence=now, wait_for=useful, ended=time.monotonic())
            self.now = None
            await self.finished.put(info)

    def _running(self, now):
        return [t for t in (self.live_task, now.pause_task) if t and not t.done()]

    def _ask(self, audio, final=False):
        return self.asr.transcribe(audio, self.opt["language"], self.opt["hotwords"], final=final)

    # ---- live text ---------------------------------------------------------

    def _maybe_refresh_live(self):
        now, size = self.now, self._size()
        if not now or size * 1000 < self.live["min_audio_ms"] * RATE:
            return
        # After the last word this size stays the same, so silence costs no GPU time.
        nothing_new = size in (now.requested, now.newest_size, now.pause_size)
        place = self._place_to_split(now) if size > self.split_after else None
        if (nothing_new and not place) or self._running(now):
            return                            # One request at a time for each person
        # Long sentences take longer to read, so refresh them a little less often.
        wait = self.live["interval_ms"] / 1000 * max(1, size / RATE / 10)
        if self.asr.paused or time.monotonic() - self.last_live < wait:
            return
        self.live_task = self._run(self._try_split(now, place) if place else self._refresh_live(now))

    def _size(self):
        s = self.splitter
        return min(len(s.frames), s.last_word + s.TAIL) * FRAME

    async def _refresh_live(self, now):
        try:
            # Slots are handed out in order. When the GPU is busy, live text gets
            # slower for everybody by the same amount, and final text stays fast.
            async with self.live_slots:
                if now is not self.now:
                    return
                audio = self.splitter.audio()
                now.requested, self.last_live = len(audio), time.monotonic()
                text = await self._ask(audio)
        except ASRError as e:                 # The next refresh or the final will fix it
            now.requested = 0
            log.warning("live text: %s", e)
            return
        if text:
            now.newest, now.newest_size = text, len(audio)
            await self._show_live(now, text)

    async def _show_live(self, now, text):
        stable, draft = now.live_text.update(self._style(text))
        if draft:
            await self.send({"type": "partial", "sentence": now.number, "text": stable + draft,
                             "stable": stable, "draft": draft, "settled": False})

    # ---- splitting long speech ---------------------------------------------

    def _place_to_split(self, now):
        """The newest pause that was not checked yet and has at least 1 s of known text after it."""
        known = now.newest_size // FRAME - RATE // FRAME
        return next((frame for frame, _ in reversed(self.splitter.cuts)
                     if frame <= known and frame not in now.tested), None)

    async def _try_split(self, now, place):
        now.tested.add(place)
        audio = np.concatenate(self.splitter.frames[:place])
        self.last_live = time.monotonic()
        try:
            async with self.final_slots:
                beginning = await self._ask(audio, final=True)
        except ASRError as e:
            log.warning("splitting: %s", e)
            return
        halves = end_of_sentence(now.newest, beginning)
        if not halves or now is not self.now:
            return
        info = self.splitter.cut(place)
        now.newest, now.newest_size = halves[0].strip(), len(info["audio"])
        self.count += 1
        rest = self.now = Sentence(self.count)
        rest.newest = halves[1]
        stable, draft = rest.live_text.update(self._style(rest.newest))
        # Sent right after the final, so no word disappears from the screen.
        info["then"] = [{"type": "speech_start", "sentence": rest.number},
                        {"type": "partial", "sentence": rest.number, "text": stable + draft,
                         "stable": stable, "draft": draft, "settled": False}]
        info.update(sentence=now, wait_for=[], ended=time.monotonic())
        await self.finished.put(info)

    # ---- second pass -------------------------------------------------------

    async def _read_all(self, now, audio, wait_for):
        """The text for exactly this audio, without asking twice for the same thing."""
        if wait_for:
            await asyncio.wait(wait_for)
        if now.newest_size != len(audio):
            async with self.final_slots:
                text = await self._ask(audio, final=True)
            now.newest, now.newest_size = text, len(audio)
        return now.newest

    async def _read_at_pause(self, now, audio, wait_for):
        if wait_for:
            await asyncio.wait(wait_for)
        if now is not self.now or now.pause_size != len(audio):
            return                            # Something newer happened while we waited
        try:
            text = await self._read_all(now, audio, ())
        except ASRError as e:                 # The final will try again
            log.warning("text at pause: %s", e)
            return
        if not text or now is not self.now:
            return
        if self._size() != len(audio):        # The person went on speaking
            await self._show_live(now, text)
            return
        text = self._style(text, numbers=True)
        await self.send({"type": "partial", "sentence": now.number, "text": text,
                         "stable": text, "draft": "", "settled": True})

    async def _final_worker(self):
        """Handles sentences one by one, so finals always arrive in order."""
        while (info := await self.finished.get()) is not None:
            now = info["sentence"]
            source = "live"
            try:
                await self._read_all(now, info["audio"], info["wait_for"])
                source = "second_pass"
            except ASRError as e:
                log.warning("final text: %s", e)
                await self._warn(now, *(
                    ("asr_rejected", "The speech model does not accept these settings, such as the language")
                    if e.refused else
                    ("asr_unavailable", "The speech model did not answer, so the last live text was used")))
            except Exception:                 # One bad sentence must not end the session
                log.exception("sentence %s failed", now.number)
                await self._warn(now, "internal", "This sentence could not be processed completely")
            await self._send_final(info, now.newest, source)
            for event in info.get("then", ()):
                await self.send(event)

    async def _warn(self, now, code, message):
        await self.send({"type": "error", "code": code, "sentence": now.number, "message": message})

    async def _send_final(self, info, raw, source):
        text = self._smooth(raw)
        event = {"type": "final", "sentence": info["sentence"].number,
                 "text": self._style(raw, numbers=True), "raw_text": raw,
                 "start_ms": info["start_ms"], "end_ms": info["end_ms"], "source": source}
        await self.send(event)
        metrics.FINAL_DELAY.observe(time.monotonic() - info["ended"])
        if self.polish and self.opt["smoothing"] and text:
            self._run(self._polish(event, text))

    async def _polish(self, event, text):
        try:
            better = await self.polish(text)
        except Exception as e:                # The rule-based final is already on screen
            log.warning("smoothing LLM skipped: %s %s", type(e).__name__, e)
            return
        if better:
            better = self._format(better, numbers=True)
            if better != event["text"]:
                await self.send({**event, "type": "polished", "text": better})

    # ---- text clean-up -----------------------------------------------------

    def _smooth(self, text):
        return smooth(text, self.opt["language"]) if self.opt["smoothing"] else text

    def _format(self, text, numbers):
        if numbers and self.opt["number_format"]:
            try:
                text = format_numbers(text, self.opt["language"])
            except Exception as e:
                log.warning("number formatting skipped: %s", e)
        return text if self.opt["punctuation"] else strip_punctuation(text)

    def _style(self, text, numbers=False):
        return self._format(self._smooth(text), numbers)
