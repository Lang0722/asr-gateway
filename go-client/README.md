# Go client

The repository is private, so tell Go to fetch it directly from GitHub:

    go env -w GOPRIVATE=github.com/Lang0722/*
    go get github.com/Lang0722/asr-gateway/go-client

Then import it:

    import asr "github.com/Lang0722/asr-gateway/go-client"

It needs Go 1.26, because of the WebSocket library (`github.com/coder/websocket`).

## Rules

- Open one `Stream` for each speaker. Thousands can run in one process.
- Always read `Events()` until it closes, then check `Err()`. If nobody reads, the gateway drops the stream.
- Show `event.Text`. Each event replaces the text of its `Sentence`. An empty `Final` means it was only noise.
- Match events by `Sentence`. A `Polished` event replaces the `Final` with the same number.
- Use `DialRetry` with a deadline. It handles a full or restarting gateway.
- When a stream breaks, `Retryable(stream.Err())` tells you whether to open a new one. Sentence
  numbers then start at 1 again, and audio that was on its way is lost.
- Push-to-talk: set `EndSilenceMS: 10000`, open a stream when the button goes down, and call `Finish` when it is released.
- When the user is muted, keep sending silence, or the stream closes after 60 s without audio.

See `cmd/example` for a complete program.

## Tools

    go run ./cmd/simvllm                               # pretends to be vLLM, needs no GPU
    go run ./cmd/loadtest -wav speech.wav -n 200       # many people speaking at once
