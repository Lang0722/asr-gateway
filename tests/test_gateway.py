"""Run with:  python -m pytest tests    (no GPU or vLLM needed)

CONVERSATIONS=50000 runs more random conversations. That takes a while.
"""
import asyncio
import json
import os
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import simulation
from gateway.asr_client import ASRClient, ASRError, clean
from gateway.number_format import format_numbers, strip_punctuation
from gateway.session import Session
from gateway.smoothing import LLMPolish, only_deletes, smooth
from gateway.vad import FRAME, Listener
from gateway.words import COMMA, NOTHING, SENTENCE_END, UNKNOWN, before, between, divide, go_on, tokens

ROOT = Path(__file__).resolve().parent.parent


async def with_server(handler, use):
    """Runs a small HTTP server that answers every POST with `handler`."""
    app = web.Application()
    app.router.add_post("/v1/{path:.*}", handler)
    async with TestServer(app) as server:
        return await use(str(server.make_url("/v1")))


# ---- listening --------------------------------------------------------------

def audio(*parts):
    """audio((30, 1), (25, 0)) is 30 loud frames of 32 ms and 25 silent ones."""
    return np.concatenate([np.full(n * FRAME, 1000 * level, np.int16) for n, level in parts])


def loud(frame):
    return min(1.0, float(np.abs(frame).max()) / 1000)


def listen(sound, **options):
    ear = Listener(probability=loud, **options)
    return ear, [ear.hear(frame) for frame in ear.split(sound)]


def test_pause_keeps_the_sentence_open_and_is_shortened():
    ear, changes = listen(audio((20, 0), (30, 1), (200, 0), (30, 1)))
    assert [c for c in changes if c] == ["start"]
    assert ear.stream_ms(0) == 10 * 32 and ear.stream_ms(ear.heard) == 280 * 32     # Times in the recording
    assert len(ear.audio()) == (10 + 30 + (9 + 5) + 30) * FRAME                     # Short pause
    assert list(ear.gaps.values()) == [200]


def test_long_silence_ends_the_sentence():
    ear, changes = listen(audio((30, 1), (100, 0)), end_silence_ms=1500)
    assert changes[0] == "start" and changes[29 + 47] == "end"


def test_unclear_sounds_are_kept_for_the_model():
    ear, changes = listen(audio((40, 0), (10, 0.3), (20, 0), (10, 1)))
    assert changes[70] == "start" and np.count_nonzero(ear.audio()) == 20 * FRAME
    ear, changes = listen(audio((10, 1), (5, 0), (10, 0.3), (5, 0)))
    assert np.count_nonzero(ear.audio()) == 20 * FRAME
    # Without any clear speech they do not stay forever.
    ear, changes = listen(audio(*[(3, 0.3), (30, 0)] * 40))
    assert not any(changes) and len(ear.frames) <= ear.MAYBE


def test_times_and_audio_are_right_after_a_cut():
    ear, _ = listen(audio((50, 1), (100, 0), (50, 1), (100, 0), (50, 1)))
    _, place = ear.gaps
    ear.cut(place)
    assert ear.stream_ms(0) == 250 * 32 and ear.stream_ms(ear.heard) == 350 * 32
    assert np.count_nonzero(ear.audio()) == 50 * FRAME and ear.seconds == len(ear.audio()) / 16000


def test_without_a_pause_the_quietest_moment_is_found():
    sound = np.full(800 * FRAME, 1000, np.int16)
    sound[700 * FRAME:703 * FRAME] = 500                          # A tiny gap between two words
    ear, _ = listen(sound)
    assert ear.quietest() == 702 and ear.quietest(not_near=[702]) != 702


# ---- comparing texts ---------------------------------------------------------

def test_the_longer_text_shows_whether_a_sentence_ended():
    whole = "Please add a delay, and stop the old one. Also check the errors now"
    assert between(whole, "Please add a delay.") == COMMA
    assert between(whole, "Please add a delay and stop.") == NOTHING
    assert between(whole, "Please add a delay and stop the old one.") == SENTENCE_END
    assert between(whole, "Something else entirely.") == UNKNOWN
    assert between("好的。好的。然后运行测试", "好的好的。") == SENTENCE_END


def test_both_parts_read_like_one_sentence():
    whole = "Please add a delay, and stop the old one now"
    assert divide(whole, "Please add a delay.") == ("Please add a delay,", "and stop the old one now")
    assert divide(whole, "Please add a delay and stop.") == ("Please add a delay and stop", "the old one now")
    assert divide("然后我们运行测试\uff0c再看结果", "然后我们运行测试。") == ("然后我们运行测试\uff0c", "再看结果")
    quoted = "Then he said \u201cgo\u201d, and it costs 3.5 dollars (at most) today"
    assert divide(quoted, "Then he said \u201cgo.\u201d") == ("Then he said \u201cgo\u201d,", "and it costs 3.5 dollars (at most) today")
    assert divide(quoted, "And it costs 3.5 dollars.")[1] == "(at most) today" and between(quoted, "It costs 3.5.") == NOTHING
    assert before(whole, "Stop the old one now, and then") == "Please add a delay, and "
    assert before(whole, "Something else") == whole
    assert go_on("And stop the old one.", "and stop") == "and stop the old one."
    assert go_on("API keys are missing.", "api keys") == "API keys are missing."
    assert go_on("And then?", "And then") == "And then?"
    assert "".join(tokens("$25, \u201c你好\uff0c世界\u201d")) == "$25, \u201c你好\uff0c世界\u201d"


# ---- cleaning up text --------------------------------------------------------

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
    assert clean("language Chinese<asr_text>你好。") == clean("Chinese<asr_text>你好。") == "你好。"
    assert clean("thank you " * 30) == "thank you"               # The model got stuck
    for text in ("It costs 1000000000.", "哈哈哈哈哈哈哈", "No no no no no no no."):
        assert clean(text) == text


# ---- requests to vLLM --------------------------------------------------------


def ask(handler, times=1, **kwargs):
    """Returns the result of the last request, and the client."""
    async def use(url):
        asr = ASRClient(url, "my-model", timeout_sec=0.3)
        for _ in range(times):
            try:
                result = await asr.transcribe(np.zeros(1600, np.int16), **kwargs)
            except ASRError as e:
                result = e
        await asr.close()
        return result, asr
    return asyncio.run(with_server(handler, use))


def test_request_format():
    seen = {}

    async def handler(request):
        form = await request.post()
        seen.update(form)
        seen["audio"] = form["file"].file.read()
        return web.json_response({"text": "ok"})
    assert ask(handler, language="zh", hotwords=["HBM", "中文"])[0] == "ok"
    assert (seen["model"], seen["language"], seen["prompt"]) == ("my-model", "zh", "HBM, 中文")
    assert seen["audio"][:4] == b"RIFF" and len(seen["audio"]) == 44 + 3200


def test_hotwords_are_not_mistaken_for_speech():
    async def handler(request):
        return web.json_response({"text": "HBM, TSV."})
    assert ask(handler, hotwords=["HBM", "TSV"])[0] == ""
    assert ask(handler, hotwords=["HBM TSV"])[0] == "HBM, TSV."   # Somebody may really say one word


def test_problems_with_vllm():
    def answer(status, **body):
        async def handler(request):
            return web.json_response(body, status=status) if body else web.Response(status=status)
        return handler

    async def hanging(request):
        await asyncio.sleep(2)

    for broken in (answer(500), answer(502), answer(404), answer(429, error="busy"), hanging):
        error, asr = ask(broken, times=5)
        assert not error.refused and asr.paused                  # An outage, so live text stops
    # One user's wrong settings must not switch off live text for everybody.
    error, asr = ask(answer(400, error="Unsupported language"), times=9)
    assert error.refused and not asr.paused


# ---- a session, in simulated time --------------------------------------------

@pytest.mark.parametrize("group", range(8))
def test_random_conversations(group):
    count = int(os.environ.get("CONVERSATIONS", 400)) // 8
    for seed in range(group * count, (group + 1) * count):
        problems = simulation.problems(simulation.converse(seed))
        assert not problems, f"seed {seed}: {problems[:3]}"


class FakeASR:
    """Hears one word in every 10 loud frames."""
    model, paused, last_ok = "fake", False, 0.0

    def __init__(self, delay=0.1, error=None):
        self.delay, self.error, self.calls = delay, error, []

    async def transcribe(self, samples, language, hotwords, kind="live"):
        self.calls.append((kind, len(samples)))
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return "um " + " ".join(f"w{i}" for i in range(np.count_nonzero(samples) // FRAME // 10)) + "."

    async def check(self):
        return None

    async def close(self):
        pass


def dictate(asr, sound, polish=None, vad=simulation.VAD, **options):
    """One recording in simulated time. Returns the events and the seconds from stop to the end."""
    async def go():
        loop, events = asyncio.get_running_loop(), []

        async def send(e):
            events.append(e)
        session = Session(asr, {**simulation.OPTIONS, "smoothing": True, **options}, vad, simulation.LIVE,
                          asyncio.Semaphore(4), asyncio.Semaphore(4), send, polish)
        session.ear.probability = loud
        try:
            for i in range(0, len(sound), 1600):
                await session.add_audio(sound[i:i + 1600].tobytes())
                await asyncio.sleep(0.1)
            stopped = loop.time()
            await session.finish()
            return events, loop.time() - stopped
        finally:
            await session.close()
    return simulation.run(go, 3600)


def of(events, kind):
    return [e for e in events if e["type"] == kind]


def test_dictation():
    async def polish(text):
        return "Better."
    asr = FakeASR()
    events, waited = dictate(asr, audio((10, 0), (100, 1), (50, 0)), polish)
    texts = [e["text"] for e in of(events, "partial")]
    assert len(texts) > 4 and texts[-1] == "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"      # No full stop yet
    final, = of(events, "final")
    assert final["text"] == texts[-1] + "." and final["raw_text"].startswith("um ")
    assert final["source"] == "second_pass" and of(events, "polished")[0]["text"] == "Better."
    # The pause was read once, and that is already the final text.
    assert waited < 0.01 and [kind for kind, _ in asr.calls].count("final") == 1


def test_silence_costs_no_requests():
    asr = FakeASR()
    events, _ = dictate(asr, audio((40, 1), (300, 0)), end_silence_ms=30000)
    assert len(asr.calls) == len({size for _, size in asr.calls})               # Never the same audio twice
    events, _ = dictate(asr := FakeASR(), audio((3000, 0)))
    assert not asr.calls and len(of(events, "silence")) >= 9                    # But the client hears about it


def test_vllm_is_away():
    away = ASRError("down")
    events, waited = dictate(FakeASR(error=away), audio((100, 1)))
    assert of(events, "error")[0]["code"] == "asr_unavailable" and of(events, "final")[0]["source"] == "live"
    assert 5 < waited < 10
    events, waited = dictate(FakeASR(error=away, delay=10), audio((400, 1), (400, 0), (400, 1), (400, 0), (99, 1)))
    assert len(of(events, "final")) == 3 and waited < 25                        # It hangs, so do not wait for each
    events, waited = dictate(FakeASR(error=ASRError("no such language", refused=True)), audio((100, 1)))
    assert of(events, "error")[0]["code"] == "asr_rejected" and waited < 1
    with pytest.raises(ASRError):                                               # Never without a limit
        dictate(FakeASR(error=away), audio((9000, 1)))


def test_one_sentence_that_always_fails():
    r = simulation.converse(4, seconds=60, poison=20)
    words = [w for e in r.screen.finals for w in r.screen.read(e["text"]) if w]
    failed, = [e for e in r.screen.finals if e["source"] == "live"]
    assert 20 not in words and words == sorted(set(words))
    for w, (first, size) in r.speech.words.items():
        if (first + size) * 32 <= failed["start_ms"] or first * 32 >= failed["end_ms"] and first + size < len(r.sound) // FRAME:
            assert w in words


def test_no_punctuation():
    for e in dictate(FakeASR(), audio((100, 1)), punctuation=False)[0]:
        assert e["type"] not in ("partial", "final") or e["text"] == " ".join(e["text"].replace(".", "").split())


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


@pytest.mark.parametrize("resumable", [False, True])
def test_restart(resumable):
    async def use(g, url):
        task = asyncio.create_task(talk(url, start={"type": "start", "resumable": resumable}, send=SPEECH))
        while not any(c.session and c.session.count for c in g.connections):
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        await g.drain(0.1)
        return await task, await talk(url)
    (events, code), refused = serve(use)
    assert events[-1]["code"] == "restarting" and code == 1012 and refused == 503
    # A client that sends the audio again gets the whole sentence there. Others get it now.
    assert bool(of(events, "final")) != resumable


def test_stop_during_a_restart():
    async def use(g, url):
        task = asyncio.create_task(talk(url, send=[*SPEECH, STOP]))
        while not any(c.session and c.session.give_up_at for c in g.connections):
            await asyncio.sleep(0.01)
        await g.drain(0)
        return await task
    events, code = serve(use, asr=FakeASR(delay=0.5))
    assert [e["type"] for e in events[-2:]] == ["silence", "done"] and code == 1000


def test_real_process_with_two_workers(tmp_path):
    """Starts the program itself, kills one worker, then shuts down."""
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
