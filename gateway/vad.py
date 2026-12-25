"""Finds sentences and pauses in a live audio stream with Silero VAD.

Audio is 16 kHz mono int16. Silero reads it in frames of 512 samples (32 ms).
"""
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE = 16000
FRAME = 512
FRAME_MS = FRAME * 1000 // RATE
_CONTEXT = 64
_MODEL = Path(__file__).with_name("silero_vad.onnx")
_session = None


def _load():
    """One model is shared by all users. Each user keeps their own state."""
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        _session = ort.InferenceSession(str(_MODEL), opts, providers=["CPUExecutionProvider"])
    return _session


class SpeechProbability:
    """Gives the probability (0 to 1) that one frame contains speech."""

    def __init__(self):
        self.session = _load()
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, frame):
        x = frame.astype(np.float32) / 32768.0
        inp = np.concatenate([self.context, x])[None, :]
        out, self.state = self.session.run(
            None, {"input": inp, "state": self.state, "sr": np.array(RATE, dtype=np.int64)}
        )
        self.context = x[-_CONTEXT:]
        return float(out[0, 0])


def _frames(ms):
    return max(1, round(ms / FRAME_MS))


class SentenceSplitter:
    """Feed audio in, get events out.

    A sentence stays open across short pauses, because the speech model is much
    more accurate with context. feed() returns a list of:
      ("start", None)   someone began to speak
      ("pause", None)   a short pause; the sentence may still go on
      ("end", {"audio", "start_ms", "end_ms"})
    While a sentence is open, audio() returns all of it up to the last spoken word.
    """

    PRE_ROLL = _frames(320)      # Kept from before speech was detected
    TAIL = _frames(200)          # Kept after the last word
    LONGEST_GAP = _frames(1000)  # Longer pauses inside a sentence are shortened to this
    SOFT_PAUSE = _frames(300)    # Enough to end a sentence that is already long
    CUT_SEARCH = _frames(5000)   # A forced cut looks here for the quietest moment
    HARD_EXTRA_SEC = 10          # Someone who never pauses gets this much more time

    def __init__(self, threshold=0.5, min_speech_ms=100, pause_ms=400, end_silence_ms=1500,
                 max_sentence_sec=15, probability=None):
        self.prob = probability or SpeechProbability()
        self.on, self.off = threshold, max(threshold - 0.15, 0.05)
        self.min_speech, self.pause = _frames(min_speech_ms), _frames(pause_ms)
        self.end_silence = _frames(end_silence_ms)
        self.soft_limit = _frames(max_sentence_sec * 1000)
        self.hard_limit = self.soft_limit + _frames(self.HARD_EXTRA_SEC * 1000)
        self.pre = deque(maxlen=self.PRE_ROLL)
        self.rest = np.zeros(0, dtype=np.int16)
        self.position = 0            # Frames seen so far
        self._clear()

    def _clear(self):
        self.frames = []
        self.gap = deque(maxlen=self.PRE_ROLL)   # Newest part of a long pause
        self.active = self.announced = False
        self.silence = self.voiced = 0
        self.first = 0               # Stream position where this sentence starts
        self.last_word = 0           # Number of frames up to the last speech
        self.last_word_at = 0        # The same as a stream position

    def feed(self, samples):
        data = np.concatenate([self.rest, samples])
        count = len(data) // FRAME
        self.rest = data[count * FRAME:]
        events = []
        for i in range(count):
            frame = data[i * FRAME:(i + 1) * FRAME]
            self._step(frame, self.prob(frame), events)
        return events

    def _step(self, frame, p, events):
        self.position += 1
        if not self.active:
            if p < self.on:
                self.pre.append(frame)
                return
            self.active = True
            self.first = self.position - 1 - len(self.pre)
            self.frames = list(self.pre)
            self.pre.clear()

        # Speech must be clear to begin, but may fade a little before it counts as over.
        if p >= self.on or (p >= self.off and self.silence == 0):
            self.frames += self.gap
            self.gap.clear()
            self.frames.append(frame)
            self.voiced += p >= self.on
            self.silence = 0
            self.last_word, self.last_word_at = len(self.frames), self.position
        else:
            self.silence += 1
            (self.frames if self.silence <= self.LONGEST_GAP else self.gap).append(frame)

        if not self.announced:
            if self.voiced >= self.min_speech:
                self.announced = True
                events.append(("start", None))
            elif self.silence >= self.SOFT_PAUSE:
                self._close()        # Only a click or a bump
            return
        if self.silence >= self.end_silence or (
                self.silence >= self.SOFT_PAUSE and len(self.frames) >= self.soft_limit):
            self._end(events)
        elif self.silence == self.pause:
            events.append(("pause", None))
        elif len(self.frames) >= self.hard_limit:
            self._force_cut(events)

    def _end(self, events):
        events.append(("end", {
            "audio": self.audio(), "start_ms": self.first * FRAME_MS,
            "end_ms": min(self.position, self.last_word_at + self.TAIL) * FRAME_MS}))
        self._close()

    def _close(self):
        """Back to waiting. The newest unused silence becomes the next lead-in."""
        unused = [*self.frames[self.last_word + self.TAIL:], *self.gap]
        if not self.announced:
            unused = self.frames
        self._clear()
        self.pre.extend(unused[-self.PRE_ROLL:])

    def _force_cut(self, events):
        """No pause for a very long time: cut at the quietest recent moment."""
        recent = np.concatenate(self.frames[-self.CUT_SEARCH:]).astype(np.float32).reshape(-1, FRAME)
        loudness = np.convolve(np.sqrt((recent ** 2).mean(axis=1)), np.ones(3) / 3, mode="valid")
        cut = len(self.frames) - len(recent) + int(np.argmin(loudness)) + 2
        events.append(("end", {
            "audio": np.concatenate(self.frames[:cut]), "start_ms": self.first * FRAME_MS,
            "end_ms": (self.position - len(self.frames) + cut) * FRAME_MS}))
        frames, silence, word_at = self.frames[cut:], self.silence, self.last_word_at
        self._clear()
        self.active = self.announced = True
        self.frames, self.silence = frames, silence
        self.first = self.position - len(frames)
        self.last_word, self.last_word_at = max(0, len(frames) - silence), word_at
        self.voiced = self.min_speech
        events.append(("start", None))

    def audio(self):
        used = self.frames[:self.last_word + self.TAIL]
        return np.concatenate(used) if used else np.zeros(0, dtype=np.int16)

    def flush(self):
        """The client pressed stop: finish whatever is being said."""
        events = []
        if len(self.rest):
            events += self.feed(np.zeros(FRAME - len(self.rest), dtype=np.int16))
        if self.active and self.voiced:      # Even a very short word counts now
            if not self.announced:
                self.announced = True
                events.append(("start", None))
            self._end(events)
        return events
