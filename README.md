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

## How a sentence is read

1. **Live.** While someone speaks, all audio of the current sentence is sent again about every
   0.5 s. More audio means more context, so the model corrects its earlier guesses.
2. **Short pause (0.4 s).** The complete audio so far is read: the second pass. The text is marked
   `settled`, but the sentence stays open. Cutting here would leave the model small pieces without
   context, and it gets those wrong.
3. **Long pause (1.5 s) or stop.** That text becomes `final`. If something was said after the last
   pause, the complete audio is read once more first.

After 15 s, the next short pause ends the sentence. Without any pause it is cut at a quiet moment
before 25 s, because vLLM itself splits audio longer than 30 s.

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
| Pause until final | `end_silence_ms` | 1500 for an open microphone, 10000 for push-to-talk |

**Push-to-talk:** set `end_silence_ms` to 10000 and send `stop` when the button is released. The
person can pause to think, the model keeps the full context, and the final comes right after release.

The LLM may only delete words. If it adds a word or drops a "not", its answer is ignored.
Every final event also has `raw_text`, the model's text before any clean-up.

## Use it from Go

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
| `speech_start` | A sentence began |
| `partial` | Live text. Show `text`, which replaces the previous one. `stable` + `draft` are its two parts: `stable` rarely changes. `settled` is true after a pause, when all audio so far was read |
| `final` | The finished sentence: `text`, `raw_text`, `start_ms`, `end_ms`, `source`. An empty `text` means it was only noise, so remove the live text |
| `polished` | Better text from the LLM. Replaces the final with the same `sentence` number |
| `error` | Something failed: `code` and `message`. With `fatal: true` the connection ends |

`source` is `live` when vLLM failed and the last live text was used instead.
A `partial` for the next sentence can arrive before the `final` of the previous one,
so always match events by their `sentence` number.

A refused connection gets HTTP 503 (full or restarting, try again) or 401 (wrong token).

## Production

**Settings.** Keep secrets out of `config.yaml` with these environment variables:
`ASR_ACCESS_TOKEN`, `ASR_API_KEY`, `ASR_BASE_URL`, `ASR_MODEL`, `ASR_HOST`, `SMOOTHING_LLM_API_KEY`.

**Size.** Plan one CPU core and one worker for each 100 people speaking at the same moment.
Set `workers` to your cores. For more, run several gateways. They share nothing, so any load
balancer works. The GPU is usually full before the gateway is, so measure it:

    cd go-client && go run ./cmd/loadtest -url ws://gateway:9000/ws -wav speech.wav -n 100

Raise `-n` until "complete text after last word" is too slow for you. That number is your limit.
0.4 s of it is the pause itself. If the GPU is the limit, raise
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
| vLLM is down for up to about 7 s | Nothing is lost. The text arrives late |
| vLLM is down for longer | Connections stay open. The last live text becomes the final (`source: live`), and the client gets a warning. Words spoken after that are lost |
| Too many people | New connections get 503. Open ones are not affected |
| Gateway restarts | New connections go elsewhere. Open ones finish their sentence, then get `restarting` |
| A worker crashes | Its connections break and it restarts within a few seconds. Other workers continue |

Spoken text is never written to the log.

## Tuning

| Problem | Change |
|---|---|
| Sentences are split while people think | Raise `end_silence_ms` |
| The final comes too late | Lower `end_silence_ms`, or show `settled` text, or send `stop` |
| Noise is transcribed | Raise `threshold` to 0.6-0.7 |
| GPU is overloaded | Raise `interval_ms`, lower `max_parallel` |
| Wrong language at the start | Set `language` instead of `auto` |

Check the connection to vLLM at http://localhost:9000/health.
Tests: `pip install pytest`, `python -m pytest tests`, and `go test -race ./...` in `go-client`.
`requirements.lock` has the exact versions that were tested.

Includes the Silero VAD model (MIT licence, see `gateway/silero_vad.LICENSE`).
