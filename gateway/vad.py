"""Listens to a live audio stream with Silero VAD and keeps the audio of the open sentence.

Audio is 16 kHz mono int16. Silero reads it in frames of 512 samples (32 ms).
"""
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


def frames(ms):
    return max(1, round(ms / FRAME_MS))


class Listener:
    """Keeps the audio of the sentence that is being spoken.

    A sentence stays open across pauses, because the speech model is much more accurate
    with context. The middle of each pause is removed, because the model writes a full
    stop at every long pause, also when people only stop to think.

    No sound is ever thrown away: whatever might be speech stays in the audio, and the
    speech model decides. Places in the audio are counted in frames.
    """

    LEAD_IN = frames(320)        # Kept from before the first sound
    KEEP_AFTER = frames(300)     # Kept after a sound
    KEEP_BEFORE = frames(160)    # Kept before the next sound
    PAUSE = frames(400)
    GAP = frames(250)            # Silence this long is a possible place to cut
    MAYBE = frames(3000)         # Kept of sounds that never became clear speech
    LOOK_BACK = frames(12000)    # Where to look for a place when nobody pauses

    def __init__(self, threshold=0.5, end_silence_ms=10000, probability=None):
        self.probability = probability or SpeechProbability()
        self.sure, self.maybe = threshold, threshold / 2
        self.end_silence = frames(end_silence_ms)
        self.rest = np.zeros(0, dtype=np.int16)
        self.first = 0               # Position of frames[0] in the stream
        self.frames = []             # None = removed from the middle of a pause
        self._reset()

    def _reset(self):
        self.speaking = False        # Clear speech was heard in this sentence
        self.sound_end = 0           # Number of frames up to the last sound
        self.quiet = 0               # Frames since the last sound
        self.unsure = 0              # Frames since the last clear speech
        self.removed = 0             # Frames removed before sound_end
        self.gaps = {}               # Place in the middle of a pause -> its length

    def split(self, samples):
        """Cuts the audio into frames. What is left over waits for the next audio."""
        data = np.concatenate([self.rest, samples])
        count = len(data) // FRAME
        self.rest = data[count * FRAME:]
        return [data[i * FRAME:(i + 1) * FRAME] for i in range(count)]

    def hear(self, frame):
        """Takes one frame. Returns "start" at the first clear speech, "end" after a long silence."""
        p = self.probability(frame)
        self.frames.append(frame)
        self.unsure = 0 if p >= self.sure else self.unsure + 1
        if p >= self.maybe:
            self._sound()
        else:
            self.quiet += 1
            if self.sound_end and self.quiet > self.KEEP_AFTER + self.KEEP_BEFORE:
                self.frames[-1 - self.KEEP_BEFORE] = None
        if self.speaking:
            # Not while there is a sound, because that may be the next word.
            return "end" if self.unsure >= self.end_silence and self.quiet >= self.KEEP_AFTER else None
        if p >= self.sure:
            self.speaking = True
            return "start"
        # Nobody has clearly spoken yet, so only the newest audio matters.
        if self.sound_end and self.quiet >= self.end_silence:
            self._reset()
        self._forget(len(self.frames) - (self.MAYBE if self.sound_end else self.LEAD_IN))
        return None

    def _sound(self):
        if self.sound_end:
            if self.quiet >= self.GAP:
                self.gaps[self.sound_end + self.quiet // 2] = self.quiet
            self.removed += max(0, self.quiet - self.KEEP_AFTER - self.KEEP_BEFORE)
        self.quiet = 0
        self.sound_end = len(self.frames)

    def _forget(self, count):
        """Removes the first frames."""
        if count > 0:
            self.frames = self.frames[count:]
            self.first += count
            self.sound_end = max(0, self.sound_end - count)
            self.gaps = {place - count: size for place, size in self.gaps.items() if place > count}
            self.removed = sum(f is None for f in self.frames[:self.sound_end])

    @property
    def heard(self):
        """The place up to which the audio matters. It stays the same while nobody speaks."""
        return min(len(self.frames), self.sound_end + self.KEEP_AFTER)

    @property
    def seconds(self):
        """The length of audio()."""
        return (self.heard - self.removed) * FRAME_MS / 1000

    @property
    def pausing(self):
        return self.quiet >= self.PAUSE

    def audio(self, place=None):
        """The audio up to this place, without the middle of the pauses."""
        used = [f for f in self.frames[:self.heard if place is None else place] if f is not None]
        return np.concatenate(used) if used else np.zeros(0, dtype=np.int16)

    def stream_ms(self, place=None):
        """The time of this place in the whole recording, or of the newest audio."""
        return (self.first + (len(self.frames) if place is None else place)) * FRAME_MS

    def cut(self, place):
        """Forgets everything before this place. If speech follows, it is the next sentence."""
        self._forget(place)
        if not self.sound_end:
            self._reset()

    def quietest(self, not_near=()):
        """The quietest recent moment, for someone who never pauses."""
        recent = [i for i in range(max(0, len(self.frames) - self.LOOK_BACK), self.sound_end - frames(1000))
                  if self.frames[i] is not None]
        if len(recent) < 3:
            return None
        sound = np.stack([self.frames[i] for i in recent]).astype(np.float32)
        loudness = np.convolve(np.sqrt((sound ** 2).mean(axis=1)), np.ones(3) / 3, mode="same")
        loudness[[0, -1]] = np.inf
        for place in not_near:
            loudness[np.abs(np.array(recent) - place) < frames(500)] = np.inf
        best = int(np.argmin(loudness))
        return recent[best] + 1 if np.isfinite(loudness[best]) else None
