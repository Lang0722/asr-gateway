// simvllm pretends to be vLLM, for tests without a GPU. It returns one word
// per 0.4 s of audio and gets slower when more requests run than it has slots.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

func main() {
	addr := flag.String("addr", ":8000", "address")
	model := flag.String("model", "Qwen/Qwen3-ASR-1.7B", "model name")
	slots := flag.Int("slots", 128, "requests handled at once")
	base := flag.Duration("latency", 60*time.Millisecond, "time per request")
	perSec := flag.Duration("per-second", 8*time.Millisecond, "extra time per second of audio")
	flag.Parse()

	var requests, running, peak atomic.Int64
	queue := make(chan struct{}, *slots)
	http.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"data": []any{map[string]string{"id": *model}}})
	})
	http.HandleFunc("/stats", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, "requests=%d running=%d peak=%d\n", requests.Load(), running.Load(), peak.Load())
	})
	http.HandleFunc("/v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		n := running.Add(1)
		defer running.Add(-1)
		for p := peak.Load(); n > p && !peak.CompareAndSwap(p, n); p = peak.Load() {
		}
		file, _, err := r.FormFile("file")
		if err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		size, _ := io.Copy(io.Discard, file)
		seconds := float64(size-44) / 32000
		select {
		case queue <- struct{}{}:
			defer func() { <-queue }()
		case <-r.Context().Done():
			return
		}
		select {
		case <-time.After(*base + time.Duration(seconds*float64(*perSec))):
		case <-r.Context().Done():
			return
		}
		words := make([]string, max(1, int(seconds/0.4)))
		for i := range words {
			words[i] = fmt.Sprintf("word%d", i+1)
		}
		json.NewEncoder(w).Encode(map[string]string{"text": strings.Join(words, " ") + "."})
	})
	log.Fatal(http.ListenAndServe(*addr, nil))
}
