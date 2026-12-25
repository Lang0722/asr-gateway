"""One person speaks: audio goes in, text events come out.

While a sentence is open, all of its audio is read again and again, so the model always has
the full context and corrects its earlier guesses. After a short pause this happens at once
(the second pass), so the final text is often ready before the person presses stop.

A sentence ends when the person presses stop or is silent for a long time. Long speech is
also cut, because the model reads at most 30 s: where the model ends a sentence if possible,
otherwise at a comma or a pause. Its final text always comes from exactly its own audio.
"""
import asyncio
import logging
import time

import numpy as np

from . import metrics
from .asr_client import ASRError
from .number_format import format_numbers, strip_punctuation
from .smoothing import smooth
from .vad import FRAME, FRAME_MS, RATE, Listener, frames
from .words import COMMA, NOTHING, SENTENCE_END, before, between, divide, go_on, without_end

log = logging.getLogger("asr-gateway")

# From this length on (in seconds), cut at a place that is at least this good.
CUT_AT = ((25, NOTHING), (22, COMMA), (0, SENTENCE_END))
LONGEST = 28            # vLLM splits audio by itself above 30 s
MAX_WAITING = 4         # Ended sentences waiting for vLLM before the client has to wait too
BLOCKED = 20            # Seconds that the client waits at most
PATIENCE = 8            # Seconds after stop in which a failed request is tried again
TELL_SILENCE = 10_000   # How often the client hears that there was no speech, in ms
NO_TEXT = ("", 0)       # A text, and the time up to which it covers the recording


class Sentence:
    def __init__(self, number, start_ms):
        self.number, self.start_ms = number, start_ms
        self.text = ""           # Newest text from the model
        self.heard = 0           # The audio up to this place is in that text
        self.covers = 0          # The same as a time in the recording, with the silence after it
        self.reading = None      # The running request ...
        self.wants = None        # ... and the place up to which it reads, once it has begun
        self.checked = {}        # Places where the sentence could be cut -> the text before them
        self.shown = ""
        self.example = NO_TEXT   # After a cut: how the model wrote it together with the part before
        # Set when the sentence ends:
        self.end, self.audio, self.ended, self.end_covers = 0, None, 0.0, 0
        self.whole, self.next = NO_TEXT, None    # When it was cut: the text of both, and what follows

    def ms(self, place):
        """The time of this place in the whole recording."""
        return self.start_ms + place * FRAME_MS

    @property
    def known(self):
        """The best text so far, and the time up to which it covers the recording."""
        return (self.text, self.covers) if self.text else self.example

    @property
    def visible(self):
        """The same for the screen: until this sentence is final, it includes what follows a cut."""
        return self.whole if self.next else self.known


class Session:
    def __init__(self, asr, options, vad, live, live_slots, final_slots, send, polish=None):
        self.asr, self.opt, self.live = asr, options, live
        self.live_slots, self.final_slots = live_slots, final_slots
        self.send, self.polish = send, polish
        self.split_after = vad["split_after_sec"]
        self.ear = Listener(vad["threshold"], options["end_silence_ms"])
        self.samples = 0                     # Received so far
        self.count = 0                       # Sentences so far
        self.finished = 0                    # Number of the last sentence with its final text
        self.not_needed = 0                  # The client knows that audio before this can go (ms)
        self.now = None                      # The open sentence
        self.last_live = self.not_before = float("-inf")
        self.checked_last = False
        self.give_up_at = None               # Set by stop
        self.hanging = False                 # After stop, vLLM accepted a request but did not answer
        self.screen = asyncio.Lock()         # One change of the text at a time
        self.news = asyncio.Event()          # There may be something new to read
        self.ended = asyncio.Queue()         # Sentences that need their final text
        self.reader = asyncio.create_task(self._read_open_sentence())
        self.finisher = asyncio.create_task(self._finish_sentences())
        self.polishing = set()

    # ---- audio in ----------------------------------------------------------

    async def add_audio(self, data):
        for task in (self.reader, self.finisher):
            if task.done():                  # Never go on without text after an unexpected error
                await task
        samples = np.frombuffer(data, dtype="<i2").astype(np.int16)
        self.samples += len(samples)
        metrics.AUDIO.inc(len(samples) / RATE)
        for i, frame in enumerate(self.ear.split(samples)):
            await self._hear(frame)
            if i % 32 == 31:                 # Large blocks must not hold up other people
                await asyncio.sleep(0)
        self.news.set()
        if self.finished == self.count and self.ear.stream_ms(0) - self.not_needed >= TELL_SILENCE:
            self.not_needed = self.ear.stream_ms(0)
            await self.send({"type": "silence", "end_ms": self.not_needed})
        if self.ended.qsize() > MAX_WAITING:
            try:
                async with asyncio.timeout(BLOCKED):
                    while self.ended.qsize() > MAX_WAITING:
                        await self.send({"type": "waiting"})    # A sign of life
                        await asyncio.sleep(1)
            except TimeoutError:
                raise ASRError("No final text for a long time") from None

    async def _hear(self, frame):
        change = self.ear.hear(frame)
        if change == "start":
            await self._start()
        elif change == "end":
            self._close(self.ear.heard)
        elif self.now and self.ear.seconds >= LONGEST:
            self._close(self._place_to_cut(NOTHING) or self.ear.quietest() or self.ear.heard)

    async def _start(self):
        self.count += 1
        self.now = Sentence(self.count, self.ear.stream_ms(0))
        self.last_live = float("-inf")
        async with self.screen:
            await self.send({"type": "speech_start", "sentence": self.count})

    def _close(self, place):
        """Ends the open sentence at this place. If speech follows, it is the next sentence."""
        now = self.now
        now.end, now.audio, now.ended = place, self.ear.audio(place), time.monotonic()
        now.end_covers = self.ear.stream_ms(place if place < self.ear.heard else None)
        if now.reading and now.wants != place:
            now.reading.cancel()             # It does not read exactly this audio
        self.ear.cut(place)
        self.now = None
        if self.ear.speaking:
            self.count += 1
            now.whole = now.known
            now.next = self.now = Sentence(self.count, self.ear.stream_ms(0))
        if place in now.checked:
            now.text, now.heard, now.covers = now.checked[place], place, now.end_covers
        self.ended.put_nowait(now)

    async def finish(self):
        """The person pressed stop. Returns when all text has been sent."""
        for frame in self.ear.split(np.zeros(-len(self.ear.rest) % FRAME, np.int16)):
            await self._hear(frame)          # The last piece of audio, filled up with silence
        if self.ear.sound_end:               # Also a sound that was not clearly speech
            if not self.now:
                await self._start()
            self._close(self.ear.heard)
        self.give_up_at = time.monotonic() + PATIENCE
        self.ended.put_nowait(None)
        await self.finisher
        await asyncio.gather(*self.polishing, return_exceptions=True)
        # All text is final now, so the client needs none of this audio any more.
        await self.send({"type": "silence", "end_ms": -(-self.samples // (RATE // 1000))})

    async def close(self):
        tasks = [self.reader, self.finisher, *self.polishing]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ---- the open sentence -------------------------------------------------

    async def _read_open_sentence(self):
        """Reads the open sentence again and again, with one request at a time."""
        while True:
            self.news.clear()
            now = self.now
            work = self._next_request(now) if now else None
            if work:
                now.wants, now.reading = None, asyncio.create_task(work)
                try:
                    await asyncio.wait({now.reading})
                finally:                     # This matters only when the session is closed
                    now.reading.cancel()
                if not now.reading.cancelled() and now.reading.exception():
                    log.error("reading failed", exc_info=now.reading.exception())
                    self.not_before = time.monotonic() + 1
                now.reading = None
                continue                     # More may have been said meanwhile
            unread = now and now.heard != self.ear.heard
            try:                             # Look again soon, even if no more audio comes
                await asyncio.wait_for(self.news.wait(), 0.1 if unread else None)
            except asyncio.TimeoutError:
                pass

    def _next_request(self, now):
        clock, ear = time.monotonic(), self.ear
        if clock < self.not_before:
            return None
        new = ear.heard != now.heard
        if new and ear.pausing:
            return self._read(now, "final")
        # Long sentences take longer to read, so refresh them a little less often.
        due = clock - self.last_live >= self.live["interval_ms"] / 1000 * max(1, ear.seconds / 10)
        due = due and new and ear.seconds * 1000 >= self.live["min_audio_ms"] and not self.asr.paused
        if ear.seconds > self.split_after and not (due and self.checked_last):
            place = self._place_to_check(now)
            if place:
                return self._check(now, place)
        return self._read(now, "live") if due else None

    def _ask(self, audio, kind):
        return self.asr.transcribe(audio, self.opt["language"], self.opt["hotwords"], kind)

    async def _read(self, now, kind):
        # Slots are handed out in order. When the GPU is busy, live text gets slower for
        # everybody by the same amount, and final text stays fast.
        async with self.live_slots if kind == "live" else self.final_slots:
            now.wants, covers, audio = self.ear.heard, self.ear.stream_ms(), self.ear.audio()
            self.last_live, self.checked_last = time.monotonic(), False
            text = await self._try(self._ask(audio, kind))
        if text is None:
            return
        now.text, now.heard, now.covers = text, now.wants, covers
        self._cut_if_long(now)
        await self._show(now)

    async def _check(self, now, place):
        """Reads the audio before a pause, to see whether a sentence ends there."""
        self.checked_last = True
        async with self.final_slots:
            now.wants = place
            text = await self._try(self._ask(self.ear.audio(place), "final"))
        if text is not None:
            now.checked[place] = text
            self._cut_if_long(now)

    async def _try(self, request):
        try:
            return await request
        except ASRError as e:                # There will be another chance
            log.warning("reading the open sentence: %s", e)
            self.not_before = time.monotonic() + 1
            return None

    # ---- cutting long speech -----------------------------------------------

    def _place_to_check(self, now):
        """The newest pause that was not checked yet, once some text after it is known."""
        known = now.heard - frames(1000)
        for place in sorted(self.ear.gaps, reverse=True):
            if place < known and place not in now.checked:
                return place
        if self.ear.seconds > CUT_AT[0][0]:  # Nobody pauses, so try the quietest moment
            place = self.ear.quietest(now.checked)
            if place and place < known:
                return place
        return None

    def _place_to_cut(self, needed):
        """The best and latest checked place, if it is good enough."""
        now, ear = self.now, self.ear
        rated = [(between(now.known[0], text), place in ear.gaps, place) for place, text in now.checked.items()]
        # In mid-sentence, do not cut off a small piece: the rest would soon be too long again.
        good = [r for r in rated if r[0] >= needed and (r[0] == SENTENCE_END or r[2] >= len(ear.frames) // 3)]
        return max(good)[2] if good else None

    def _cut_if_long(self, now):
        if now is self.now and now.checked and self.ear.seconds > self.split_after:
            place = self._place_to_cut(next(good for length, good in CUT_AT if self.ear.seconds > length))
            if place:
                self._close(place)

    # ---- final text --------------------------------------------------------

    async def _finish_sentences(self):
        """Makes the ended sentences final, one by one, so they arrive in order."""
        while now := await self.ended.get():
            try:
                problem = await self._complete(now)
            except Exception:                # One bad sentence must not end the session
                log.exception("sentence %s failed", now.number)
                problem = ("internal", "This sentence could not be processed completely")
            await self._show_final(now, problem)
            if self.now:
                await self._show(self.now)   # Its live text had to wait

    async def _complete(self, now):
        """Gets the text for exactly the audio of this sentence. Returns the problem, if any."""
        if now.reading:
            await asyncio.wait({now.reading})
        pause, hopeless, failed_at = 0.3, 0, time.monotonic()
        while now.heard != now.end and not self.hanging and hopeless < 5:
            began = time.monotonic()
            try:
                async with self.final_slots:
                    now.text = await self._ask(now.audio, "final")
                now.heard = now.end
            except ASRError as e:
                log.warning("final text: %s", e)
                if e.refused:
                    return "asr_rejected", "The speech model does not accept these settings, such as the language"
                # When only this request fails while others work, trying again does not help.
                hopeless = hopeless + 1 if self.asr.last_ok > failed_at else 0
                failed_at = time.monotonic()
                # While the person still speaks, there is time to wait for vLLM.
                if self.give_up_at and failed_at + pause > self.give_up_at:
                    self.hanging = failed_at - began > PATIENCE
                    break
                await asyncio.sleep(pause)
                pause = min(2 * pause, 2)
        if now.heard != now.end:
            return "asr_unavailable", "The speech model did not answer, so words may be missing"
        return None

    # ---- the screen --------------------------------------------------------

    async def _show(self, now):
        async with self.screen:
            # Text appears in the order in which it was spoken.
            if now is self.now and now.number == self.finished + 1:
                text = self._live_style(now)
                if text and text != now.shown:
                    await self.send(self._partial(now, text))

    def _partial(self, now, text):
        now.shown = text
        return {"type": "partial", "sentence": now.number, "text": text, "heard_ms": now.visible[1]}

    async def _show_final(self, now, problem):
        text, event = now.known[0] if problem else now.text, {"type": "final", "sentence": now.number}
        async with self.screen:
            following = now.next
            if following:
                whole, covers = now.whole
                if problem:                  # We only have the text of both parts
                    text = before(whole, following.text)
                text, rest = divide(whole, text)
                following.example = rest, covers
                following.whole = following.whole if following.whole[0] else following.example
            if problem:
                await self.send({"type": "error", "sentence": now.number, "code": problem[0], "message": problem[1]})
            raw, text = text, self._smooth(go_on(text, now.example[0]))
            event.update(text=self._format(text), raw_text=raw, start_ms=now.start_ms, end_ms=now.ms(now.end),
                         heard_ms=now.end_covers, source="live" if problem else "second_pass")
            if following:                    # In the same event, so that no word leaves the screen
                event["next"] = self._partial(following, self._live_style(following))
            await self.send(event)
            self.finished, self.not_needed = now.number, now.ms(now.end)
        metrics.FINAL_DELAY.observe(time.monotonic() - now.ended)
        if self.polish and self.opt["smoothing"] and text:
            task = asyncio.create_task(self._polish(event, text))
            self.polishing.add(task)
            task.add_done_callback(self.polishing.discard)

    async def _polish(self, event, text):
        try:
            better = await self.polish(text)
        except Exception as e:               # The rule-based final is already on the screen
            log.warning("smoothing LLM skipped: %s %s", type(e).__name__, e)
            return
        if better and self._format(better) != event["text"]:
            async with self.screen:
                await self.send({"type": "polished", "sentence": event["sentence"], "text": self._format(better)})

    def _smooth(self, text):
        return smooth(text, self.opt["language"]) if self.opt["smoothing"] else text

    def _live_style(self, now):
        # No full stop at the end: it would vanish again when the person goes on.
        text = without_end(self._smooth(go_on(now.visible[0], now.example[0])))
        return text if self.opt["punctuation"] else strip_punctuation(text)

    def _format(self, text):
        if self.opt["number_format"]:
            try:
                text = format_numbers(text, self.opt["language"])
            except Exception as e:
                log.warning("number formatting skipped: %s", e)
        return text if self.opt["punctuation"] else strip_punctuation(text)
