"""Random conversations with a simulated speech model, in simulated time.

Every spoken word is a number in the audio, so the test knows exactly which words
the model can hear. Time only moves while everybody waits, so an hour takes seconds.
A check runs after every event: no word may be lost, repeated, out of order, or
disappear from the screen.
"""
import asyncio
import random
import re
import selectors
import types

import numpy as np

from gateway import session as session_module
from gateway.asr_client import ASRError
from gateway.session import Session
from gateway.vad import FRAME, FRAME_MS

SECOND = 1000 / FRAME_MS                      # Frames in one second
CLICK = 32000                                 # A sound that is not a word


class Deadlock(Exception):
    pass


class VirtualLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock jumps to the next event instead of waiting."""

    def __init__(self):
        loop = self

        class Selector(selectors.DefaultSelector):
            def select(self, timeout=None):
                if timeout is None:
                    raise Deadlock("everybody waits for something that never comes")
                loop.now += max(0, timeout)
                return super().select(0)
        self.now = 1000.0
        super().__init__(Selector())

    def time(self):
        return self.now


def run(go, limit):
    """Runs a coroutine in simulated time, which begins at 1000 s."""
    loop, real_time = VirtualLoop(), session_module.time
    session_module.time = types.SimpleNamespace(monotonic=loop.time)
    try:
        return loop.run_until_complete(asyncio.wait_for(go(), limit))
    finally:
        session_module.time = real_time
        loop.close()


class Speech:
    """What one person says: words, pauses and clicks, as audio frames."""

    def __init__(self, rng, seconds, style):
        self.words = {}                       # number -> (first frame, frames)
        self.stops = set()                    # Words that really end a sentence
        self.starts = {1}                     # Words that begin a sentence
        frames, number, since_stop = [0] * rng.choice((0, 0, 3, 40)), 0, 0
        while len(frames) < seconds * SECOND:
            number += 1
            size = rng.randint(4, 16)
            self.words[number] = (len(frames), size)
            frames += [number] * size
            since_stop += 1
            if since_stop >= 4 and rng.random() < style["stop"]:
                self.stops.add(number)
                self.starts.add(number + 1)
                since_stop = 0
            frames += [0] * self._pause(rng, style, number in self.stops)
            if rng.random() < 0.02:
                frames += [CLICK] * rng.randint(1, 2) + [0] * rng.randint(12, 20)
        self.frames = frames

    @staticmethod
    def _pause(rng, style, after_sentence):
        kind = rng.random()
        if kind < style["think"]:
            return rng.randint(30, 160)       # Stops to think
        if kind < style["think"] + 0.004:
            return rng.randint(300, 400)      # Longer than end_silence_ms
        if after_sentence or kind > 1 - style["phrase"]:
            return rng.randint(8, 25)
        return rng.randint(style["gap"], 5)

    def audio(self):
        """Each frame has equally loud sound, with the number of the word in its first sample."""
        numbers = np.array(self.frames, np.int16)
        sound = np.zeros((len(numbers), FRAME), np.int16)
        sound[numbers != 0] = np.resize([3000, -3000], FRAME)
        sound[:, 0] = numbers
        return sound.reshape(-1)


STYLES = [
    dict(stop=0.15, think=0.03, phrase=0.1, gap=1),        # Normal dictation
    dict(stop=0.15, think=0.12, phrase=0.2, gap=1),        # Thinks a lot
    dict(stop=0.02, think=0.0, phrase=0.03, gap=1),        # Hardly ever pauses
    dict(stop=0.0, think=0.05, phrase=0.1, gap=1),         # Never ends a sentence
]


class Model:
    """Hears every word that is mostly inside the audio. Slow, and sometimes out of order."""
    paused, last_ok = False, 0.0
    TIMEOUT = 10

    def __init__(self, rng, speech, slow=1.0, outages=(), hangs=False, poison=None):
        self.rng, self.speech, self.slow = rng, speech, slow
        self.outages, self.hangs = outages, hangs     # vLLM is away, or it accepts requests without answering
        self.poison = poison                          # vLLM crashes on every request with this word
        self.requests = []                    # (start, end, samples, kind)
        self.running = 0
        self.most_running = 0

    def hear(self, samples):
        """The text for this audio, the way Qwen writes it."""
        ids, counts = np.unique(samples[::FRAME], return_counts=True)
        out = []
        for number, count in zip(ids.tolist(), counts.tolist()):
            if number in (0, CLICK):
                continue
            size = self.speech.words[number][1]
            if count >= 0.6 * size:
                out.append(number)
            elif count >= 0.3 * size:
                out.append(None)              # Half a word sounds like some other word
        text = ""
        for i, number in enumerate(out):
            begins = i == 0 or number in self.speech.starts
            word = "huh" if number is None else f"{'W' if begins else 'w'}{number}"
            text += word + ("." if number in self.speech.stops else "") + " "
        text = text.strip()
        # The model closes every result with a full stop, even in mid-sentence.
        return text if not text or text.endswith(".") else text + "."

    def away(self, t):
        return any(a <= t - 1000 <= b for a, b in self.outages)

    async def transcribe(self, samples, language, hotwords, kind="live"):
        assert 0 < len(samples) <= 30 * 16000, f"{len(samples)} samples sent to the model"
        loop = asyncio.get_running_loop()
        start = loop.time()
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        delay = self.slow * self.rng.choice((0.03, 0.06, 0.1, 0.1, 0.2, 0.4))
        try:
            if self.hangs and self.away(start):
                await asyncio.sleep(self.TIMEOUT)
                raise ASRError("vLLM did not answer")
            await asyncio.sleep(delay)
            if self.away(start) or self.away(loop.time()):
                raise ASRError("vLLM is away")
            if self.poison:
                self.last_ok = loop.time()            # Other people have no problem
                if self.poison in samples[::FRAME]:
                    raise ASRError("vLLM answered 500")
        finally:
            self.running -= 1
            self.requests.append((start, loop.time(), len(samples), kind))
        self.last_ok = loop.time()
        return self.hear(samples)


class Slots:
    """Request slots that other people use as well, so there is a random wait."""

    def __init__(self, rng, longest):
        self.rng, self.longest = rng, longest

    async def __aenter__(self):
        await asyncio.sleep(self.rng.choice((0, 0, 0.1, 0.5, 1)) * self.longest)

    async def __aexit__(self, *error):
        pass


class Screen:
    """Shows the text like the Go client, and checks it after every event."""

    def __init__(self, speech):
        self.speech = speech
        self.lines = {}                       # sentence -> (words, final)
        self.finals = []
        self.most = 0                         # Last word that was ever on the screen
        self.seen_at = {}
        self.started = 0
        self.problems = []
        self.warnings = 0
        self.last_end = 0

    @staticmethod
    def read(text):
        return [int(w[1:]) if w[1:].isdigit() else None for w in re.findall(r"\w+", text)]

    def event(self, now, e):
        kind, n = e["type"], e.get("sentence")
        if kind == "error":
            self.warnings += 1
            return
        if kind == "speech_start":
            if n <= self.started:
                self.problems.append(f"sentence {n} starts after {self.started}")
            self.started = n
            self.lines.setdefault(n, ([], False))
            return
        if kind == "silence":
            self.must_have(e["end_ms"], {w for f in self.finals for w in self.read(f["text"])}, now, kind)
            return
        if n not in self.lines:
            self.problems.append(f"{kind} for sentence {n} that never started")
        if any(not final for number, (_, final) in self.lines.items() if number < n):
            self.problems.append(f"{kind} for sentence {n} before the final text of an earlier one")
        if self.lines.get(n, ([], False))[1] and kind != "polished":
            self.problems.append(f"{kind} for sentence {n} after its final")
        self.lines[n] = (self.read(e["text"]), kind == "final")
        if kind == "final":
            if self.finals and n != self.finals[-1]["sentence"] + 1 or not self.finals and n != 1:
                self.problems.append(f"final {n} is out of order")
            if not self.last_end <= e["start_ms"] + 1 or e["end_ms"] < e["start_ms"]:
                self.problems.append(f"times of final {n}: {e['start_ms']}-{e['end_ms']} after {self.last_end}")
            self.last_end = e["end_ms"]
            self.finals.append(e)
            if "next" in e:                   # The next sentence began in mid-speech
                self.started = max(self.started, e["next"]["sentence"])
                self.lines[e["next"]["sentence"]] = (self.read(e["next"]["text"]), False)
        self.check(now, kind)
        shown = {w for line, _ in self.lines.values() for w in line}
        for part in (e, e.get("next")):
            if part and "heard_ms" in part:
                self.must_have(part["heard_ms"], shown, now, kind)

    def must_have(self, ms, words, now, kind):
        """A client that connects again relies on these times."""
        missing = [w for w, (first, size) in self.speech.words.items() if (first + size) * FRAME_MS <= ms and w not in words]
        if missing and not self.warnings:
            self.problems.append(f"{now:.2f} {kind} promised words before {ms} ms, but {missing[:9]} are missing")

    def check(self, now, kind):
        words = [w for n in sorted(self.lines) for w in self.lines[n][0] if w]
        if words != sorted(set(words)):
            self.problems.append(f"{now:.2f} repeated or out of order on screen after {kind}: {words[-12:]}")
        if words and words[-1] < self.most:
            self.problems.append(f"{now:.2f} words {words[-1] + 1}-{self.most} disappeared after {kind}")
        if words:
            self.most = max(self.most, words[-1])
        for w in words:
            self.seen_at.setdefault(w, now)


OPTIONS = dict(language="en", punctuation=True, smoothing=False, number_format=False, hotwords=[],
               end_silence_ms=10000)
VAD = dict(threshold=0.5, split_after_sec=15)
LIVE = dict(interval_ms=500, min_audio_ms=600, max_parallel=4)


def ears(rng):
    """A voice detector that makes small mistakes, like the real one."""
    def probability(frame):
        value = frame[0]
        if value == CLICK:
            return 0.7
        return rng.choice((0.9, 0.9, 0.9, 0.9, 0.45)) if value else rng.choice((0.02, 0.02, 0.2))
    return probability


def converse(seed, seconds=None, poison=None, **changes):
    """One random conversation. Returns the screen, the model and the times that matter."""
    rng = random.Random(seed)
    seconds = seconds or rng.choice((1, 3, 8, 20, 45, 90))
    speech = Speech(rng, seconds, rng.choice(STYLES))
    outages, t = [], 0
    if rng.random() < 0.25:
        while (t := t + rng.uniform(3, 40)) < seconds:
            outages.append((t, t := t + rng.uniform(0.5, 6)))
    model = Model(rng, speech, rng.choice((1, 1, 1, 3, 12)), outages, rng.random() < 0.3, poison)
    busy = rng.choice((0, 0, 0.5, 3))
    screen = Screen(speech)
    sound = speech.audio()
    if rng.random() < 0.5:                    # Stop at any moment, also inside a word
        sound = sound[:rng.randint(1, len(sound))]
    burst = rng.random() < 0.2                # Audio arrives in lumps, as after a reconnect
    options = {**OPTIONS, **changes}
    arrivals = []                             # (frames, time) after each block of audio
    result = types.SimpleNamespace(arrivals=arrivals, screen=screen, model=model, speech=speech, sound=sound, seed=seed)

    async def go():
        loop = asyncio.get_running_loop()

        async def send(e):
            await asyncio.sleep(rng.choice((0, 0, 0, 0.001)))
            screen.event(loop.time() - 1000, e)
        s = Session(model, options, VAD, LIVE, Slots(rng, busy), Slots(rng, busy / 3), send)
        s.ear.probability = ears(rng)
        i = 0
        while i < len(sound):
            size = rng.randint(1, 60000) if burst else rng.choice((1600, 1600, 1600, 512, 700, 3200))
            await s.add_audio(sound[i:i + size].tobytes())
            i += size
            arrivals.append((min(i, len(sound)) // FRAME, loop.time() - 1000))
            wait = 1000 + i / 16000 - loop.time()
            if wait > 0 and not (burst and rng.random() < 0.7):
                await asyncio.sleep(wait)
        result.stopped = loop.time()
        await s.finish()
        result.finished = loop.time()
        await s.close()
        result.left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    try:
        run(go, seconds + 600)
    except (Deadlock, asyncio.TimeoutError) as e:
        screen.problems.append(f"never finished: {type(e).__name__} {e}")
        result.finished = result.stopped = 0
        result.left = []
    return result


def delays(r):
    """Seconds from the arrival of each word until it was on the screen."""
    found, blocks = {}, iter(r.arrivals)
    frames, now = 0, 0
    for number, (first, size) in r.speech.words.items():
        while frames < first + size:
            frames, now = next(blocks, (None, None))
            if frames is None:
                return found
        if number in r.screen.seen_at:
            found[number] = r.screen.seen_at[number] - now
    return found


def problems(r):
    """Everything that went wrong in one conversation."""
    found = list(r.screen.problems)
    end = len(r.sound) // FRAME
    must, may = [], set()
    for number, (first, size) in r.speech.words.items():
        heard = min(end, first + size) - first
        if heard >= size:
            must.append(number)
        elif heard > 0:
            may.add(number)                   # Stop was pressed inside this word
    got = [w for e in r.screen.finals for w in r.screen.read(e["text"])]
    words = [w for w in got if w is not None and w not in may]
    if words != must and not r.screen.warnings:
        lost, extra = sorted(set(must) - set(words)), [w for w in words if words.count(w) > 1]
        found.append(f"final text is wrong: lost {lost[:12]}, repeated {sorted(set(extra))[:12]}, "
                     f"{len(must)} words spoken")
    if None in got[:-1] and not r.screen.warnings:
        found.append(f"a word was cut in half at word {got.index(None)} of {len(got)}")
    if any(not final for _, final in r.screen.lines.values()):
        found.append("a sentence never became final")
    if r.left:
        found.append(f"{len(r.left)} tasks were left behind")
    return found
