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

    A sentence stays open across pauses, because the speech model is much more
    accurate with context. feed() returns a list of:
      ("start", None)   someone began to speak
      ("pause", None)   a short pause; the sentence may still go on
      ("end", {"audio", "start_ms", "end_ms"})
    While a sentence is open, audio() returns all of it up to the last spoken word.
    """

    PRE_ROLL = _frames(320)      # Kept from before speech was detected
    TAIL = _frames(200)          # Kept after the last word
    # The model writes a full stop at every long pause, also when people only stop
    # to think. So the middle of a pause is removed before the model hears it.
    GAP_START, GAP_END = _frames(300), _frames(160)
    CUT_PAUSE = _frames(250)     # A pause this long is a possible place to cut
    HARD_LIMIT = _frames(28000)  # vLLM splits audio by itself above 30 s
    CUT_SEARCH = _frames(12000)  # At the hard limit, look this far back for a pause

    def __init__(self, threshold=0.5, min_speech_ms=100, pause_ms=400, end_silence_ms=10000,
                 probability=None):
        self.prob = probability or SpeechProbability()
        self.on, self.off = threshold, max(threshold - 0.15, 0.05)
        self.min_speech, self.pause = _frames(min_speech_ms), _frames(pause_ms)
        self.end_silence = _frames(end_silence_ms)
        self.pre = deque(maxlen=self.PRE_ROLL)
        self.rest = np.zeros(0, dtype=np.int16)
        self.position = 0            # Frames received so far
        self._clear()

    def _clear(self):
        self.frames = []
        self.gap, self.gap_size = deque(maxlen=self.GAP_END), 0      # Middle and end of a pause
        self.active = self.announced = False
        self.silence = self.voiced = 0
        self.last_word = 0           # Number of frames up to the last speech
        self.cuts = []               # (frame, length of the pause) of possible places to cut
        self.shifts = [(0, 0)]       # (frame, add this to get the position in the stream)

    def _stream_ms(self, frame):
        shift = next(add for start, add in reversed(self.shifts) if start <= frame)
        return (frame + shift) * FRAME_MS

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
            self.frames = list(self.pre)
            self.shifts = [(0, self.position - 1 - len(self.pre))]
            self.pre.clear()

        # Speech must be clear to begin, but may fade a little before it counts as over.
        if p >= self.on or (p >= self.off and self.silence == 0):
            if self.silence:
                self._end_gap()
            self.frames.append(frame)
            self.voiced += p >= self.on
            self.silence = 0
            self.last_word = len(self.frames)
        else:
            self.silence += 1
            if self.silence <= self.GAP_START:
                self.frames.append(frame)
            else:
                self.gap.append(frame)
                self.gap_size += 1

        if not self.announced:
            if self.voiced >= self.min_speech:
                self.announced = True
                events.append(("start", None))
            elif self.silence >= self.GAP_START:
                self._close()        # Only a click or a bump
            return
        if self.silence >= self.end_silence:
            self._end(events)
        elif self.silence == self.pause:
            events.append(("pause", None))
        elif len(self.frames) >= self.HARD_LIMIT:
            events += [("end", self.cut(self._best_cut())), ("start", None)]

    def _end_gap(self):
        """Speech goes on after a pause: keep only the start and end of the pause."""
        removed = self.gap_size - len(self.gap)
        if removed:
            self.shifts.append((len(self.frames), self.shifts[-1][1] + removed))
        self.frames += self.gap
        self.gap.clear()
        self.gap_size = 0
        if self.silence >= self.CUT_PAUSE:
            self.cuts.append(((self.last_word + len(self.frames)) // 2, self.silence))

    def _end(self, events):
        used = min(len(self.frames), self.last_word + self.TAIL)
        events.append(("end", {"audio": self.audio(), "start_ms": self._stream_ms(0),
                               "end_ms": self._stream_ms(used)}))
        self._close()

    def _close(self):
        """Back to waiting. The newest unused silence becomes the next lead-in."""
        unused = [*(self.frames[self.last_word + self.TAIL:] if self.announced else self.frames),
                  *self.gap]
        self._clear()
        self.pre.extend(unused[-self.PRE_ROLL:])

    def cut(self, frame):
        """Ends the sentence at this frame. The rest becomes the next open sentence."""
        info = {"audio": np.concatenate(self.frames[:frame]), "start_ms": self._stream_ms(0),
                "end_ms": self._stream_ms(frame)}
        first = self._stream_ms(frame) // FRAME_MS
        self.frames = self.frames[frame:]
        self.last_word = max(0, self.last_word - frame)
        self.cuts = [(f - frame, size) for f, size in self.cuts if f > frame]
        self.shifts = [(0, first)] + [(f - frame, add + frame) for f, add in self.shifts if f > frame]
        return info

    def _best_cut(self):
        """The longest recent pause, or the quietest moment if there was no pause."""
        recent = [c for c in self.cuts if c[0] >= len(self.frames) - self.CUT_SEARCH]
        if recent:
            return max(recent, key=lambda c: c[1])[0]
        sound = np.concatenate(self.frames[-self.CUT_SEARCH:]).astype(np.float32).reshape(-1, FRAME)
        loudness = np.convolve(np.sqrt((sound ** 2).mean(axis=1)), np.ones(3) / 3, mode="valid")
        return len(self.frames) - len(sound) + int(np.argmin(loudness)) + 2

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
