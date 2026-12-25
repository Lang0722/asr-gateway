# ASR gateway for vLLM

Sits between your clients and your vLLM speech model, and adds the features of a commercial speech SDK.

    Go service, Python or web page -> gateway (port 9000) -> your vLLM (port 8000)

## Start

1. Keep vLLM running as a normal server, without the realtime option:

       vllm serve Qwen/Qwen3-ASR-1.7B --port 8000

2. Install the gateway. It needs Python 3.10 or newer and no GPU:

       cd asr-gateway
       python -m venv venv
       source venv/bin/activate        # Windows: venv\Scripts\activate
       pip install -r requirements.txt

3. Open `config.yaml` and set `asr.base_url` and `asr.model`.
   The model name must match what `curl http://localhost:8000/v1/models` shows.

4. Start it, then open http://localhost:9000 and press Start:

       python -m gateway.server

Browsers only allow the microphone on `localhost` or `https`. If the gateway runs on
another machine, forward the port first, then open http://localhost:9000 on your own computer:

    ssh -L 9000:localhost:9000 user@server

## How it works

It behaves like the dictation in Claude Code: hold a button, speak, see live text, release, and get
the whole text.

1. **Live.** While someone speaks, all audio of the open sentence is read again about every 0.5 s.
   More audio means more context, so the model corrects its earlier guesses.
2. **Pause.** After 0.4 s of silence, everything said so far is read once more (the second pass).
   Often this is already the final text when the button is released.
3. **Thinking pauses.** The model writes a full stop at every long pause, also in the middle of a
   sentence. So the middle of each pause is removed before the model hears it.
4. **Quiet and unclear sounds** are never thrown away. The speech model decides what they are.
5. **Long speech.** The model reads at most 30 s at once. So after 15 s the audio is cut, but only
   where the model still ends a sentence after it heard what follows. After 22 s a comma is good
   enough, and after 25 s any pause. Punctuation and capitals are corrected, so that both parts
   read as one text.
6. **Stop.** If something was said since the last pause, the audio is read once more. Then it is final.

## Features

| Feature | Setting | How it works |
|---|---|---|
| Live text | `live` | Always shows the newest result of the model |
| Second pass (non-streaming) | always on | Reads the complete sentence at each pause |
| Punctuation | `punctuation` | Written by the model. `false` removes it |
| Semantic smoothing | `smoothing` | Rules remove fillers, stutters and repeats (Chinese and English) |
| Smoothing with an LLM | `smoothing_llm` | Also removes false starts, such as "Wednesday, no, Thursday" |
| Number format | `number_format` | "twenty five dollars" becomes "$25" (Chinese and English) |
| Hotwords | `hotwords` | Sent to the model as context. This helps but does not guarantee a match |
| Pause until final | `end_silence_ms` | Without `stop`, this much silence makes the text final |

The LLM may only delete words. If it adds a word or drops a "not", its answer is ignored.
Every final event also has `raw_text`, the model's text before any clean-up.

## Use it from Go

    rec := asr.Start("ws://gateway:9000/ws", asr.Options{Language: "zh"})
    go func() {
        for u := range rec.Updates() { show(u.Final, u.Live) }   // the whole text so far
    }()
    for pcm := range microphone { rec.Write(pcm) }
    text, err := rec.Stop(ctx)

See `go-client/README.md` and `go-client/cmd/example/main.go`.

## Use it from Python

Copy `asr_sdk.py` into your project (it only needs `pip install websockets`):

    from asr_sdk import SpeechToText, transcribe_file

    print(transcribe_file("meeting.wav", language="zh"))

    with SpeechToText(on_final=lambda e: print(e["text"]), hotwords=["HBM", "TSV"]) as stt:
        stt.send_audio(pcm_bytes)      # 16 kHz, mono, 16-bit. Repeat for each block

`python mic_demo.py --language zh` is a complete microphone example (`pip install sounddevice`).

## Use it from any other language

Connect to `ws://localhost:9000/ws`:

1. Send `{"type": "start", "language": "zh", "hotwords": ["HBM"]}`. Any setting under
   `defaults` in `config.yaml` can go here, plus `token` if you set one
   (servers should send the header `Authorization: Bearer <token>` instead).
2. Wait for `ready`, then send audio as binary messages (16 kHz, mono, 16-bit PCM, about 100 ms each).
3. Send `{"type": "stop"}` and wait for `done`.

| Event | Meaning |
|---|---|
| `speech_start` | Someone began to speak |
| `partial` | Live text. `text` replaces the previous one of this `sentence` |
| `final` | The finished sentence: `text`, `raw_text`, `start_ms`, `end_ms`, `source`. An empty `text` means it was only noise. If the person was still speaking, `next` holds the `partial` of the following sentence. Show both at once, so that no word flickers |
| `polished` | Better text from the LLM. Replaces the final with the same `sentence` number |
| `silence` | Nobody has spoken since the last final, up to `end_ms` |
| `waiting` | vLLM is far behind, so the gateway takes no more audio for the moment |
| `error` | Something failed: `code` and `message`. With `fatal: true` the connection ends |
| `done` | All text has been sent |

Sentences arrive in order: each `final` comes before any text of the next sentence.
`source` is `live` when vLLM failed and the last live text was used instead.

**Broken connections.** The Go client does this for you. In other languages:

1. Send `"resumable": true` in the start message.
2. Keep the audio after the `end_ms` of the newest `final` or `silence`.
3. When the connection breaks, or ends with `restarting`, `session_limit`, `slow_client`, `internal`
   or `asr_unavailable`, connect again and send that audio first. Times and sentence numbers begin
   at zero again.
4. Keep showing the old text until the new connection has caught up: `heard_ms` in `partial` and
   `final` is the time up to which the audio is in the text.

A refused connection gets HTTP 503 (full or restarting, try again) or 401 (wrong token).

## Production

**Settings.** Keep secrets out of `config.yaml` with these environment variables:
`ASR_ACCESS_TOKEN`, `ASR_API_KEY`, `ASR_BASE_URL`, `ASR_MODEL`, `ASR_HOST`, `SMOOTHING_LLM_API_KEY`.

**Size.** Plan one CPU core and one worker for each 100 people speaking at the same moment.
Set `workers` to your cores. For more, run several gateways. They share nothing, so any load
balancer works. The GPU is usually full before the gateway is, so measure it:

    cd go-client && go run ./cmd/loadtest -url ws://gateway:9000/ws -wav speech.wav -n 100

Raise `-n` until "whole text after stop" is too slow for you. That number is your limit. Use a
recording that ends right after the last word. If the GPU is the limit, raise
`live.interval_ms` or lower `live.max_parallel` first. Final text has its own request slots.

**Docker.**

    docker build -t asr-gateway .
    docker run -p 9000:9000 --stop-timeout 60 -e ASR_ACCESS_TOKEN=... \
      -e ASR_BASE_URL=http://vllm-host:8000/v1 asr-gateway

**Kubernetes.** Liveness: `/live`. Readiness: `/health`. Set `terminationGracePeriodSeconds: 60`,
because open streams may continue for `drain_sec` (30 s) and then get up to 20 s to finish.

**TLS.** The gateway speaks plain `ws://`. Put a proxy in front for `wss://`, for example nginx:

    upstream asr { least_conn; server gateway1:9000; server gateway2:9000; }
    location /ws {
        proxy_pass http://asr;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 1h;
        proxy_next_upstream error timeout http_503;
    }

Do not expose `/metrics` to the public. Turn `web_page` off.

**Watch** these at `/metrics` (Prometheus):

| Metric | Worry when |
|---|---|
| `asr_final_delay_seconds` | p95 is above 1 s: the GPU is too busy |
| `asr_worker_busy_ratio` | above 0.8: add workers or gateways |
| `asr_refused_total` | it grows: you are at the connection limit |
| `asr_request_failed_total` | it grows: vLLM has a problem |

**When something fails**

| Event | What happens |
|---|---|
| vLLM is down while someone speaks | Nothing is lost. The text comes when vLLM is back. After about 2 minutes of waiting speech, the connection ends with `asr_unavailable` |
| vLLM is down when the button is released | The gateway tries for 8 s. Then the last live text becomes the final (`source: live`), with a warning (`asr_unavailable`) |
| Too many people | New connections get 503. Open ones are not affected |
| Gateway restarts | Open connections get `drain_sec` to finish, then `restarting`. The Go client connects again and loses nothing. With two gateways nobody notices |
| A worker crashes | It restarts within a few seconds. The Go client connects again and sends the audio that has no final text yet |

Spoken text is never written to the log.

## Tuning

| Problem | Change |
|---|---|
| Noise is transcribed | Raise `threshold` to 0.6-0.7 |
| GPU is overloaded | Raise `interval_ms`, lower `max_parallel` |
| Wrong language at the start | Set `language` instead of `auto` |

Check the connection to vLLM at http://localhost:9000/health.
Tests: `pip install pytest`, `python -m pytest tests`, and `go test -race ./...` in `go-client`.
They include random conversations and random connection failures. In both, every word is a number in
the audio, so the tests see each word that gets lost, repeated or cut. For a longer run:
`CONVERSATIONS=50000 python -m pytest tests` and `CHAOS=20000 go test -run Chaos .`
`requirements.lock` has the exact versions that were tested.

Includes the Silero VAD model (MIT licence, see `gateway/silero_vad.LICENSE`).
