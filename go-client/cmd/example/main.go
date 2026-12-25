// example sends a WAV file at speaking speed, shows the live text like a
// dictation tool, and prints the whole text at the end.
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
	"time"

	asr "github.com/Lang0722/asr-gateway/go-client"
)

func main() {
	url := flag.String("url", "ws://127.0.0.1:9000/ws", "gateway address")
	path := flag.String("wav", "speech.wav", "16 kHz mono 16-bit WAV file")
	language := flag.String("language", "", "zh, en, ... (empty uses the gateway's setting)")
	flag.Parse()

	file, err := os.Open(*path)
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	file.Seek(44, io.SeekStart) // Skip the header of a plain WAV file

	rec := asr.Start(*url, asr.Options{Language: *language, Token: os.Getenv("ASR_ACCESS_TOKEN")})
	defer rec.Cancel()

	shown := make(chan struct{})
	go func() {
		defer close(shown)
		for u := range rec.Updates() {
			fmt.Printf("\r\033[J%s\033[2m%s\033[0m", u.Final, u.Live) // Live text is dimmed
		}
	}()

	// Your microphone goes here.
	block := make([]byte, 3200) // 100 ms
	for {
		n, err := io.ReadFull(file, block)
		rec.Write(block[:n])
		if err != nil {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	text, err := rec.Stop(ctx)
	<-shown
	fmt.Printf("\n\n%s\n", text)
	if err != nil {
		log.Fatal("some words may be missing: ", err)
	}
}
