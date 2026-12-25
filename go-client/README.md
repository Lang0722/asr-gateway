# Go client

    go get github.com/Lang0722/asr-gateway/go-client

It needs Go 1.26, because of the WebSocket library (`github.com/coder/websocket`).

One `Recording` is one press of the microphone button:

    import asr "github.com/Lang0722/asr-gateway/go-client"

    rec := asr.Start("ws://gateway:9000/ws", asr.Options{Language: "zh", Token: token})
    defer rec.Cancel()

    go func() {
        for u := range rec.Updates() {
            show(u.Final, u.Live)      // the whole text so far. Show Live dimmed
        }
    }()
    for pcm := range microphone {      // 16 kHz, mono, 16-bit, blocks of any size
        rec.Write(pcm)
    }
    text, err := rec.Stop(ctx)         // the whole text

- `Start` returns at once and connects in the background. Start writing audio immediately, so the
  first words are not lost.
- `Write` never waits for the network.
- Each `Update` replaces the last one. A slow reader only skips updates.
- `Stop` returns the text it has even when `err` is set. Then some words may be missing.
- `Cancel` drops the recording. Calling it after `Stop` does nothing.
- If the connection breaks or the gateway restarts, the client connects again and sends the audio
  that has no final text yet. The text stays on the screen meanwhile. It gives up after 60 s
  without progress.
- Write audio at speaking speed. `Write` returns `ErrOffline` when 2 minutes of audio wait for text.
- Use the gateway and the client from the same version of this repository.

See `cmd/example` for a complete program.

## Tools

    go run ./cmd/simvllm                               # pretends to be vLLM, needs no GPU
    go run ./cmd/loadtest -wav speech.wav -n 200       # many people dictating at once
