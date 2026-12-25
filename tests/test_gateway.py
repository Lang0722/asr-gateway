"""Run with:  python -m pytest tests    (no GPU or vLLM needed)"""
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from gateway.asr_client import ASRClient, ASRError, clean
from gateway.live_text import LiveText, end_of_sentence, tokens
from gateway.number_format import format_numbers, strip_punctuation
from gateway.session import Session
from gateway.smoothing import LLMPolish, only_deletes, smooth
from gateway.vad import FRAME, SentenceSplitter

ROOT = Path(__file__).resolve().parent.parent
VAD = dict(threshold=0.5, min_speech_ms=100, pause_ms=400)
SESSION_VAD = dict(VAD, split_after_sec=3)
OPTIONS = dict(language="en", punctuation=True, smoothing=True, number_format=False,
               hotwords=[], end_silence_ms=1500)
LIVE = dict(interval_ms=0, min_audio_ms=300, max_parallel=4)


async def with_server(handler, use):
    """Runs a small HTTP server that answers every POST with `handler`."""
    app = web.Application()
    app.router.add_post("/v1/{path:.*}", handler)
    async with TestServer(app) as server:
        return await use(str(server.make_url("/v1")))


def loud(frame):
    return float(np.abs(frame).max() > 0)


def audio(*parts):
    """audio(("speech", 30), ("silence", 25)) - lengths in 32 ms frames."""
    return np.concatenate([np.full(n * FRAME, 1000 if k == "speech" else 0, np.int16) for k, n in parts])


def split(sound, step=1600, **options):
    s = SentenceSplitter(**{**VAD, "end_silence_ms": 1500, **options}, probability=loud)
    events = []
    for i in range(0, len(sound), step):
        events += s.feed(sound[i:i + step])
    return events + s.flush()


def kinds(events):
    return [e[0] for e in events]


def test_pause_keeps_the_sentence_open_and_is_shortened():
    events = split(audio(("silence", 20), ("speech", 30), ("silence", 40), ("speech", 30), ("silence", 60)))
    assert kinds(events) == ["start", "pause", "pause", "end"]
    end = events[-1][1]
    assert end["start_ms"] == 10 * 32 and end["end_ms"] == (120 + 6) * 32       # Stream time
    assert len(end["audio"]) == (10 + 30 + (9 + 5) + 30 + 6) * FRAME            # Short pause


def test_long_pause_ends_the_sentence():
    events = split(audio(("speech", 30), ("silence", 60), ("speech", 30), ("silence", 60)))
    assert kinds(events) == ["start", "pause", "end"] * 2
    assert events[-1][1]["start_ms"] >= events[2][1]["end_ms"]


def test_clicks_are_ignored_but_stop_keeps_a_short_word():
    assert split(audio(("silence", 10), ("speech", 2), ("silence", 30))) == []
    assert kinds(split(audio(("silence", 10), ("speech", 2)))) == ["start", "end"]
    assert kinds(split(audio(("silence", 10), ("speech", 4)))) == ["start", "end"]


def test_forced_cut_loses_no_audio_and_avoids_words():
    sound = np.full(2000 * FRAME, 9000, np.int16)
    sound[700 * FRAME:703 * FRAME] = 50                          # A tiny gap between two words
    ends = [e[1] for e in split(sound) if e[0] == "end"]
    assert np.array_equal(np.concatenate([e["audio"] for e in ends]), sound)
    assert ends[0]["end_ms"] in (701 * 32, 702 * 32, 703 * 32)
    assert all(a["end_ms"] == b["start_ms"] for a, b in zip(ends, ends[1:]))


def test_forced_cut_prefers_the_longest_pause():
    ends = [e[1] for e in split(audio(("speech", 600), ("silence", 30), ("speech", 100), ("silence", 12),
                                      ("speech", 300))) if e[0] == "end"]
    assert 600 * 32 < ends[0]["end_ms"] < 630 * 32


def test_times_are_right_after_shortened_pauses():
    s = SentenceSplitter(**VAD, probability=loud)
    s.feed(audio(("speech", 50), ("silence", 100), ("speech", 50), ("silence", 100), ("speech", 50)))
    first, second = (frame for frame, _ in s.cuts)
    assert s.cut(second)["end_ms"] == pytest.approx(300 * 32, abs=100 * 32)
    s.feed(audio(("speech", 10)))
    end = s.flush()[-1][1]
    assert end["end_ms"] == 360 * 32 and end["start_ms"] > 200 * 32


def test_no_audio_is_lost_or_doubled_with_random_speech():
    random = np.random.default_rng(7)
    for _ in range(200):
        flags = np.repeat(random.random(60) < 0.5, random.integers(1, 40, 60))
        sound = np.repeat(np.where(flags, np.arange(1, len(flags) + 1), 0), FRAME).astype(np.int16)
        heard = np.concatenate([np.unique(e[1]["audio"]) for e in split(sound) if e[0] == "end"] or [[]])
        heard = heard[heard > 0]
        assert len(heard) == len(set(heard))                     # Nothing twice
        lost = set(np.flatnonzero(flags) + 1) - set(heard)
        runs = np.split(sorted(lost), np.flatnonzero(np.diff(sorted(lost)) > 1) + 1) if lost else []
        assert all(len(r) < 3 for r in runs)                     # Only clicks may be missing


def test_split_only_where_the_model_ends_a_sentence():
    text = "Please add a delay, and stop the old one. Also check the errors now"
    assert end_of_sentence(text, "Please add a delay.") is None              # Only a comma there
    assert end_of_sentence(text, "Please add a delay and stop the old one.") == (
        "Please add a delay, and stop the old one. ", "Also check the errors now")
    assert end_of_sentence(text, "Something else entirely.") is None
    assert end_of_sentence("好的。好的。然后运行测试", "好的好的。") == ("好的。好的。", "然后运行测试")


def test_live_text_follows_the_model():
    live = LiveText()
    assert live.update("I want.") == ("", "I want")
    assert live.update("I want two go.") == ("", "I want two go")
    assert live.update("I want two go home.") == ("I want ", "two go home")
    stable, draft = live.update("I want to go home now.")        # The model corrects itself
    assert stable + draft == "I want to go home now"
    assert "".join(tokens("$25, \u201c你好\uff0c世界\u201d")) == "$25, \u201c你好\uff0c世界\u201d"


@pytest.mark.parametrize("before,after", [
    ("嗯,我我觉得这个这个方案可以。", "我觉得这个方案可以。"),
    ("然后,然后我们开会,嗯,好吗?", "然后我们开会,好吗?"),
    # Real grammar, not stutters
    ("谢谢你,你好。",) * 2, ("我们去找他们,他们不在。",) * 2, ("告诉他他错了。",) * 2,
    ("这笔金额需要额外审批,谢谢,我们研究研究。",) * 2,
    ("嗯。", "嗯。"),
    ("Um, I I think the the plan is good.", "I think the plan is good."),
    ("I saw it, it was good.",) * 2, ("That is what it's for, for example.",) * 2,
    ("Uh-huh, that that is what I had had.",) * 2, ("To err is human.",) * 2,
    ("Wir treffen uns um 5 Uhr.",) * 2,
])
def test_smoothing(before, after):
    assert smooth(before) == after
    # Qwen writes full-width punctuation in Chinese
    wide = str.maketrans({",": "\uff0c", "?": "\uff1f"})
    if "\u4e00" <= max(before) <= "\u9fff":
        assert smooth(before.translate(wide)) == after.translate(wide)


def test_llm_may_only_delete():
    assert only_deletes("我们周三,不对,周四开会吧", "我们周四开会吧。")
    assert not only_deletes("I do not agree with it", "I agree with it")
    assert not only_deletes("what is the capital of France", "The capital is Paris")

    def run(answer):
        async def reply(request):
            return web.json_response({"choices": [{"message": {"content": answer}}]})

        async def use(url):
            llm = LLMPolish(url, "m")
            try:
                return await llm("we we should should go now")
            finally:
                await llm.close()
        return asyncio.run(with_server(reply, use))
    assert run("<think>hm</think>We should go now.") == "We should go now."
    assert run("Sure! Here you are: we should go now.") is None


def test_numbers_and_punctuation():
    pytest.importorskip("wetext")
    assert format_numbers("今天是二零二六年十二月二十五日", "zh") == "今天是2026年12月25日"
    assert format_numbers("The total is twenty five dollars.", "en") == "The total is $25."
    assert strip_punctuation("It's 3.5, right? Yes.") == "It's 3.5 right Yes"
    assert strip_punctuation("你好\uff0c世界\uff01") == "你好 世界"


def test_clean():
    assert clean("language Chinese<asr_text>你好。") == "你好。"
    assert clean("thank you " * 30) == "thank you"
    assert clean("It costs 1000000000.") == "It costs 1000000000."


def ask(handler, times=1, **kwargs):
    async def use(url):
        asr = ASRClient(url, "my-model", timeout_sec=0.3)
        asr.RETRY_AFTER = (0.01, 0.01, 0.01)
        results = []
        for _ in range(times):
            try:
                results.append(await asr.transcribe(np.zeros(1600, np.int16), **kwargs))
            except ASRError as e:
                results.append(e)
        await asr.close()
        return results, asr
    return asyncio.run(with_server(handler, use))


def test_request_format():
    seen = {}

    async def handler(request):
        form = await request.post()
        seen.update(form)
        seen["audio"] = form["file"].file.read()
        return web.json_response({"text": "ok"})
    results, _ = ask(handler, language="zh", hotwords=["HBM", "中文"])
    assert results == ["ok"]
    assert (seen["model"], seen["language"], seen["prompt"]) == ("my-model", "zh", "HBM, 中文")
    assert seen["audio"][:4] == b"RIFF" and len(seen["audio"]) == 44 + 3200


def test_final_is_retried_and_outage_pauses_live_text():
    calls = []

    async def flaky(request):
        calls.append(1)
        return web.json_response({"text": "ok"}, status=500 if len(calls) <= 3 else 200)
    assert ask(flaky, final=True)[0] == ["ok"]

    async def broken(request):
        return web.Response(status=500)
    assert ask(broken, times=5)[1].paused

    async def wrong_language(request):
        return web.Response(status=400)
    # One user's bad settings must not switch off live text for everybody.
    assert not ask(wrong_language, times=9)[1].paused

    error = ask(wrong_language, final=True)[0][0]
    assert error.refused

    async def hanging(request):
        await asyncio.sleep(2)
    assert isinstance(ask(hanging, final=True)[0][0], ASRError)


class FakeASR:
    """Hears one word in each 10 frames of audio. Records every request."""
    model, paused = "fake", False

    def __init__(self, fail=False, delay=0.01):
        self.fail, self.delay, self.calls = fail, delay, []

    async def transcribe(self, samples, language, hotwords, final=False):
        self.calls.append((final, len(samples)))
        await asyncio.sleep(self.delay)
        if self.fail and len(samples) > 40 * FRAME:      # vLLM stops in mid-sentence
            raise ASRError("down")
        return "um " + " ".join(f"w{i}" for i in range(np.count_nonzero(samples) // FRAME // 10)) + "."

    async def check(self):
        return None

    async def close(self):
        pass


def run_session(asr, sound, polish=None, **options):
    async def go():
        events = []

        async def send(e):
            events.append(json.loads(json.dumps(e)))
        s = Session(asr, {**OPTIONS, **options}, SESSION_VAD, LIVE, asyncio.Semaphore(4),
                    asyncio.Semaphore(4), send, polish)
        s.splitter.prob = loud
        for i in range(0, len(sound), 1600):
            await s.add_audio(sound[i:i + 1600].tobytes())
            await asyncio.sleep(0.005)
        await s.finish()
        await s.close()
        return events
    return asyncio.run(go())


def of(events, kind):
    return [e for e in events if e["type"] == kind]


TWO_PARTS = audio(("silence", 10), ("speech", 40), ("silence", 20), ("speech", 40), ("silence", 60))


def test_session_full_flow():
    async def polish(text):
        return "Better."
    asr = FakeASR()
    events = run_session(asr, TWO_PARTS, polish)
    settled = [e["text"] for e in of(events, "partial") if e["settled"]]
    assert settled == ["w0 w1 w2 w3.", "w0 w1 w2 w3 w4 w5 w6 w7."]          # Grows with context
    final, = of(events, "final")
    assert final["text"] == settled[-1] and final["raw_text"].startswith("um ")
    assert final["source"] == "second_pass" and of(events, "polished")[0]["text"] == "Better."
    order = [e["type"] for e in events]
    assert "partial" not in order[order.index("final"):]
    # The final reuses the text from the last pause instead of asking again.
    assert sum(f for f, _ in asr.calls) <= 2


def test_silence_costs_no_requests():
    asr = FakeASR()
    run_session(asr, audio(("speech", 40), ("silence", 300)), end_silence_ms=30000)
    assert len(asr.calls) == len({size for _, size in asr.calls})      # Never the same audio twice


def test_final_has_every_word_when_stopped_in_mid_sentence():
    # Slow model: the live text is far behind when the person presses stop.
    final, = of(run_session(FakeASR(delay=0.1), audio(("speech", 100))), "final")
    assert final["text"].endswith("w9.")


def test_continuing_after_a_pause_drops_the_older_result():
    # The model is so slow that the text of the pause arrives after more was said.
    final, = of(run_session(FakeASR(delay=0.2), TWO_PARTS), "final")
    assert final["text"].endswith("w7.")


def test_slow_model_still_shows_live_text():
    # Pauses come faster than answers, which must not cancel every request.
    sound = audio(*[("speech", 20), ("silence", 14)] * 8, ("silence", 60))
    events = run_session(FakeASR(delay=0.12), sound)
    assert len(of(events, "partial")) >= 4
    assert of(events, "final")[0]["text"].endswith("w15.")


class Speaker(FakeASR):
    """Says w0 w1 w2 ... and ends a sentence after every 5th word, never at the end of the audio."""

    async def transcribe(self, samples, language, hotwords, final=False):
        await asyncio.sleep(self.delay)
        ids = sorted({int(x) for x in samples if x})
        self.calls.append((final, len(samples)))
        words = [f"w{i}" + ("." if i % 5 == 4 else "") for i in ids]
        return " ".join(words).rstrip(".") + "."


def test_long_speech_is_split_without_losing_or_repeating_words():
    parts = [np.concatenate([np.full(20 * FRAME, i, np.int16), np.zeros(10 * FRAME, np.int16)])
             for i in range(1, 60)]
    events = run_session(Speaker(), np.concatenate(parts))
    finals = [e["text"].split() for e in of(events, "final")]
    assert len(finals) > 3 and sum(finals, []) == [w for f in finals for w in f]
    assert [w.strip(".") for f in finals for w in f] == [f"w{i}" for i in range(1, 60)]
    assert all(int(f[-1].strip("w.")) % 5 == 4 for f in finals[:-1])         # Real sentence ends
    # On screen, the words after the split stay visible.
    order = [e for e in events if e["type"] in ("final", "partial")]
    for a, b in zip(order, order[1:]):
        if a["type"] == "final" and a is not order[-1]:
            assert b["type"] == "partial" and b["sentence"] == a["sentence"] + 1


def test_live_text_is_kept_when_vllm_fails():
    events = run_session(FakeASR(fail=True), TWO_PARTS)
    final, = of(events, "final")
    assert final["source"] == "live" and final["text"].startswith("w0 w1")
    assert of(events, "error")[0]["code"] == "asr_unavailable"


def test_live_text_without_punctuation_keeps_its_spaces():
    for e in of(run_session(FakeASR(), TWO_PARTS, punctuation=False), "partial"):
        assert e["text"] == e["stable"] + e["draft"] == " ".join(e["text"].split())


# ---- the whole server, over real WebSockets ---------------------------------

def serve(use, asr=None, **changes):
    """Starts the app on a free port and runs `use(gateway, url)`."""
    import uvicorn
    from gateway.app import Gateway, create_app, load_config
    config = load_config(ROOT / "config.yaml")
    config["defaults"]["language"] = "en"
    for path, value in changes.items():
        section, name = path.split("__")
        config[section][name] = value

    async def go():
        gateway = Gateway(config, asr=asr or FakeASR())
        server = uvicorn.Server(uvicorn.Config(create_app(gateway), port=0, log_config=None))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            return await use(gateway, f"ws://127.0.0.1:{port}/ws")
        finally:
            server.should_exit = True
            await task
    return asyncio.run(go())


async def talk(url, start=None, send=(), headers=None):
    """Returns (events, close code), or the HTTP status when refused."""
    try:
        async with connect(url, additional_headers=headers, proxy=None) as ws:
            events = []
            try:
                await ws.send(json.dumps(start if start is not None else {"type": "start"}))
                for m in send:
                    await ws.send(m)
                async for m in ws:
                    events.append(json.loads(m))
            except ConnectionClosed:          # Any close code except 1000
                pass
        return events, ws.close_code
    except InvalidStatus as e:
        return e.response.status_code


_raw = (ROOT / "tests" / "speech.raw").read_bytes()      # 3 s of real speech
SPEECH = [_raw[i:i + 3200] for i in range(0, len(_raw), 3200)]
STOP = json.dumps({"type": "stop"})


def test_server_conversation():
    events, code = serve(lambda g, url: talk(url, send=[*SPEECH, STOP]))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "ready" and kinds[-1] == "done" and "final" in kinds and code == 1000


@pytest.mark.parametrize("start,send,code", [
    ({"type": "hello"}, [], "bad_request"), ([], [], "bad_request"),
    ({"type": "start", "smoothing": "yes"}, [], "bad_request"),
    ({"type": "start", "language": "Chinese"}, [], "bad_request"),
    ({"type": "start", "end_silence_ms": 5}, [], "bad_request"),
    ({"type": "start"}, [b"123"], "bad_request"), ({"type": "start"}, ["not json"], "bad_request"),
])
def test_bad_clients_get_a_reason(start, send, code):
    events, _ = serve(lambda g, url: talk(url, start=start, send=send))
    assert events[-1]["code"] == code and events[-1]["fatal"]


def test_token():
    async def use(g, url):
        return (await talk(url, headers={"Authorization": "Bearer no"}),
                await talk(url, send=[STOP], headers={"Authorization": "Bearer s3"}),
                await talk(url, start={"type": "start", "token": "s3"}, send=[STOP]),
                await talk(url))
    wrong, header, message, missing = serve(use, server__access_token="s3")
    assert wrong == 401 and missing[0][-1]["code"] == "unauthorized"
    assert header[0][-1]["type"] == message[0][-1]["type"] == "done"


def test_full_gateway_refuses_and_recovers():
    async def use(g, url):
        async with connect(url, proxy=None) as ws:
            await ws.send(json.dumps({"type": "start"}))
            await ws.recv()
            refused = await talk(url, send=[STOP])
        while g.connections:
            await asyncio.sleep(0.01)
        return refused, await talk(url, send=[STOP])
    refused, later = serve(use, limits__max_connections=1)
    assert refused == 503 and later[0][-1]["type"] == "done"


def test_idle_connection_is_closed():
    events, _ = serve(lambda g, url: talk(url), limits__idle_timeout_sec=0.5)
    assert events[-1]["code"] == "idle_timeout"


def test_restart_delivers_the_sentence_in_progress():
    async def use(g, url):
        task = asyncio.create_task(talk(url, send=SPEECH))
        while not any(c.session and c.session.count for c in g.connections):
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        await g.drain(0.1)
        return await task, await talk(url)
    (events, code), refused = serve(use)
    assert [e["type"] for e in events[-2:]] == ["final", "error"]
    assert events[-1]["code"] == "restarting" and code == 1012 and refused == 503


def test_real_process_with_two_workers(tmp_path):
    """Starts the program itself, kills one worker, then shuts down."""
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    text = text.replace("port: 9000", f"port: {port}").replace("workers: 4", "workers: 2")
    (tmp_path / "c.yaml").write_text(text.replace("drain_sec: 30", "drain_sec: 1"), encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-m", "gateway.server", str(tmp_path / "c.yaml")],
                               cwd=ROOT, stderr=subprocess.PIPE, text=True)

    def alive():
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=2).status == 200
        except OSError:
            return False
    try:
        deadline = time.time() + 30
        while not alive() and time.time() < deadline:
            time.sleep(0.2)
        children = subprocess.run(["pgrep", "-P", str(process.pid), "-f", "spawn_main"],
                                  capture_output=True, text=True).stdout.split()
        assert len(children) == 2
        os.kill(int(children[0]), signal.SIGKILL)
        time.sleep(1)
        assert alive()
        metrics = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
        assert "asr_connections 0.0" in metrics
    finally:
        process.send_signal(signal.SIGTERM)
        errors = process.communicate(timeout=30)[1]
    assert process.returncode == 0 and "exit code -9" in errors and "Traceback" not in errors
