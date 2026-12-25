"""Talk into your microphone:  python mic_demo.py --language zh"""
import argparse
import sys

from asr_sdk import RATE, SpeechToText, transcribe_file

p = argparse.ArgumentParser()
p.add_argument("--url", default="ws://127.0.0.1:9000/ws")
p.add_argument("--language", default="auto")
p.add_argument("--hotwords", default="", help="separated by commas")
p.add_argument("--token", default="")
p.add_argument("--file", help="send a WAV file instead of the microphone")
a = p.parse_args()


def show(line, end="\n"):
    sys.stdout.write("\r\033[K" + line + end)
    sys.stdout.flush()


options = dict(
    url=a.url, language=a.language, token=a.token,
    hotwords=[w.strip() for w in a.hotwords.split(",") if w.strip()],
    on_partial=lambda e: show("... " + e["text"][-70:], end=""),
    on_final=lambda e: show(e["text"]) if e["text"] else None,
    on_polished=lambda e: show("  (polished) " + e["text"]),
)

if a.file:
    transcribe_file(a.file, realtime=True, **options)
else:
    import sounddevice as sd

    with SpeechToText(**options) as stt, \
            sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=RATE // 10) as mic:
        print("Speak now. Press Ctrl+C to stop.")
        try:
            while True:
                stt.send_audio(mic.read(RATE // 10)[0])
        except KeyboardInterrupt:
            show("Finishing...")
