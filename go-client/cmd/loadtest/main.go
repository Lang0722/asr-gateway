// loadtest lets many people dictate at the same time and reports what they would
// notice. Run it against your own GPU before going live:
//
//	go run ./cmd/loadtest -wav speech.wav -n 200
package main

import (
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"os"
	"slices"
	"sync"
	"time"

	asr "github.com/Lang0722/asr-gateway/go-client"
)

type result struct {
	text      string
	first     time.Duration   // From the start until the first live text
	gaps      []time.Duration // Between live updates
	afterStop time.Duration   // From releasing the button until the whole text
	err       error
}

func main() {
	url := flag.String("url", "ws://127.0.0.1:9000/ws", "gateway address")
	path := flag.String("wav", "speech.wav", "16 kHz mono 16-bit WAV file with speech")
	n := flag.Int("n", 50, "number of people")
	ramp := flag.Duration("ramp", 10*time.Second, "time over which they start")
	loops := flag.Int("loops", 1, "times each person says the file")
	token := flag.String("token", "", "access token")
	flag.Parse()

	pcm, err := readWAV(*path)
	if err != nil {
		log.Fatal(err)
	}
	results := make([]result, *n)
	var wg sync.WaitGroup
	begin := time.Now()
	for i := range *n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			time.Sleep(time.Duration(i) * *ramp / time.Duration(*n))
			results[i] = dictate(*url, *token, pcm, *loops)
		}()
	}
	wg.Wait()

	var first, gaps, after []time.Duration
	failed, empty := map[string]int{}, 0
	for _, r := range results {
		if r.err != nil {
			failed[r.err.Error()]++
			continue
		}
		if r.text == "" {
			empty++
		}
		first, gaps, after = append(first, r.first), append(gaps, r.gaps...), append(after, r.afterStop)
	}
	fmt.Printf("%d people, took %v, without any text: %d\n", *n, time.Since(begin).Round(time.Second), empty)
	fmt.Printf("first live text after start  %s\n", percentiles(first))
	fmt.Printf("time between live updates    %s\n", percentiles(gaps))
	fmt.Printf("whole text after stop        %s\n", percentiles(after))
	for reason, count := range failed {
		fmt.Printf("FAILED %d: %s\n", count, reason)
	}
	if len(failed) > 0 {
		os.Exit(1)
	}
}

func dictate(url, token string, pcm []byte, loops int) (r result) {
	begin := time.Now()
	rec := asr.Start(url, asr.Options{Token: token})
	defer rec.Cancel()
	watched := make(chan struct{})
	go func() {
		defer close(watched)
		last := begin
		for u := range rec.Updates() {
			if u.Live != "" {
				if r.first == 0 {
					r.first = time.Since(begin)
				} else {
					r.gaps = append(r.gaps, time.Since(last))
				}
				last = time.Now()
			}
		}
	}()
	const block = 3200 // 100 ms
	sent := 0
	for range loops {
		for i := 0; i < len(pcm); i += block {
			sent++
			time.Sleep(time.Until(begin.Add(time.Duration(sent) * 100 * time.Millisecond)))
			if _, r.err = rec.Write(pcm[i:min(i+block, len(pcm))]); r.err != nil {
				return
			}
		}
	}
	released := time.Now()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	r.text, r.err = rec.Stop(ctx)
	r.afterStop = time.Since(released)
	<-watched
	return
}

func percentiles(d []time.Duration) string {
	if len(d) == 0 {
		return "no data"
	}
	slices.Sort(d)
	at := func(p float64) time.Duration { return d[int(p*float64(len(d)-1))].Round(time.Millisecond) }
	return fmt.Sprintf("p50 %-7v p95 %-7v p99 %-7v max %v", at(.5), at(.95), at(.99), at(1))
}

func readWAV(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 12 || string(b[:4]) != "RIFF" {
		return nil, fmt.Errorf("%s is not a WAV file", path)
	}
	for i := 12; i+8 <= len(b); {
		size := int(binary.LittleEndian.Uint32(b[i+4:]))
		body := b[i+8 : min(i+8+size, len(b))]
		switch string(b[i : i+4]) {
		case "fmt ":
			if len(body) < 16 || binary.LittleEndian.Uint16(body[2:]) != 1 ||
				binary.LittleEndian.Uint32(body[4:]) != asr.SampleRate || binary.LittleEndian.Uint16(body[14:]) != 16 {
				return nil, fmt.Errorf("convert it first: ffmpeg -i in -ar 16000 -ac 1 -c:a pcm_s16le out.wav")
			}
		case "data":
			return body[:len(body)&^1], nil
		}
		i += 8 + size + size%2
	}
	return nil, fmt.Errorf("%s has no audio", path)
}
