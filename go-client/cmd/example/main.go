// example sends a WAV file at speaking speed and prints the text.
//
//	go run ./cmd/example -wav speech.wav -language zh
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/signal"
	"time"

	asr "github.com/Lang0722/asr-gateway/go-client"
)

func main() {
	url := flag.String("url", "ws://127.0.0.1:9000/ws", "gateway address")
	path := flag.String("wav", "speech.wav", "16 kHz mono 16-bit WAV file")
	language := flag.String("language", "", "zh, en, ... (empty uses the gateway's setting)")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	file, err := os.Open(*path)
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	file.Seek(44, io.SeekStart) // Skip the header of a plain WAV file

	dialCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	stream, err := asr.DialRetry(dialCtx, *url, asr.Options{
		Language: *language,
		Token:    os.Getenv("ASR_ACCESS_TOKEN"),
	})
	if err != nil {
		log.Fatal(err)
	}
	defer stream.Close()

	// One goroutine sends audio, the main one reads events.
	go func() {
		tick := time.NewTicker(100 * time.Millisecond)
		defer tick.Stop()
		block := make([]byte, 3200) // 100 ms
		for {
			n, err := io.ReadFull(file, block)
			if n > 1 && stream.SendAudio(ctx, block[:n&^1]) != nil {
				return // stream.Err() has the reason
			}
			if err != nil {
				stream.Finish(ctx)
				return
			}
			select {
			case <-tick.C:
			case <-ctx.Done():
				stream.Close()
				return
			}
		}
	}()

	for e := range stream.Events() {
		switch e.Type {
		case asr.Partial:
			fmt.Printf("\r\033[K... %s", e.Text)
		case asr.Final:
			fmt.Printf("\r\033[K%d: %s\n", e.Sentence, e.Text)
		case asr.Polished: // Replaces the final with the same number
			fmt.Printf("\r\033[K%d: %s (polished)\n", e.Sentence, e.Text)
		case asr.Warning:
			log.Printf("warning: %s: %s", e.Code, e.Message)
		}
	}
	if err := stream.Err(); err != nil {
		log.Fatal(err)
	}
}
