// loadtest opens many streams that all speak at once and reports what users
// would notice. Run it against your own GPU before going live:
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
	finals, partials, drafts, warnings int
	outOfOrder                         bool
	finalDelay, settled, gap, late     []time.Duration
	err                                error
}

func main() {
	url := flag.String("url", "ws://127.0.0.1:9000/ws", "gateway address")
	path := flag.String("wav", "speech.wav", "16 kHz mono 16-bit WAV file with speech")
	n := flag.Int("n", 50, "number of streams")
	ramp := flag.Duration("ramp", 10*time.Second, "time over which the streams start")
	loops := flag.Int("loops", 1, "times each stream plays the file")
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
			results[i] = run(*url, *token, pcm, *loops)
		}()
	}
	wg.Wait()

	var total result
	failed, disordered := map[string]int{}, 0
	fewest, most := -1, 0
	for _, r := range results {
		if r.err != nil {
			failed[r.err.Error()]++
			continue
		}
		if r.outOfOrder {
			disordered++
		}
		if fewest < 0 || r.finals < fewest {
			fewest = r.finals
		}
		most = max(most, r.finals)
		total.finals += r.finals
		total.partials += r.partials
		total.drafts += r.drafts
		total.warnings += r.warnings
		total.finalDelay = append(total.finalDelay, r.finalDelay...)
		total.settled = append(total.settled, r.settled...)
		total.gap = append(total.gap, r.gap...)
		total.late = append(total.late, r.late...)
	}
	fmt.Printf("streams %d, took %v\n", *n, time.Since(begin).Round(time.Second))
	fmt.Printf("sentences %d (%d-%d per stream), out of order %d, second pass failed %d, warnings %d\n",
		total.finals, fewest, most, disordered, total.drafts, total.warnings)
	fmt.Printf("complete text after last word %s\n", percentiles(total.settled))
	fmt.Printf("final text after last word    %s\n", percentiles(total.finalDelay))
	fmt.Printf("time between live updates     %s\n", percentiles(total.gap))
	fmt.Printf("audio accepted late by        %s\n", percentiles(total.late))
	bad := 0
	for reason, count := range failed {
		bad += count
		fmt.Printf("FAILED %d: %s\n", count, reason)
	}
	if bad > 0 {
		os.Exit(1)
	}
}

func run(url, token string, pcm []byte, loops int) (r result) {
	dialCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	s, err := asr.DialRetry(dialCtx, url, asr.Options{Token: token})
	if err != nil {
		r.err = err
		return
	}
	defer s.Close()

	ctx, stop := context.WithTimeout(context.Background(), 10*time.Minute+time.Duration(loops)*time.Duration(len(pcm)/32)*time.Millisecond)
	defer stop()
	begin := time.Now()
	const block = 3200 // 100 ms
	lateness := make(chan []time.Duration, 1)
	go func() {
		var late []time.Duration
		defer func() { lateness <- late }()
		sent := 0
		for range loops {
			for i := 0; i < len(pcm); i += block {
				sent++
				due := begin.Add(time.Duration(sent) * 100 * time.Millisecond)
				time.Sleep(time.Until(due))
				if s.SendAudio(ctx, pcm[i:min(i+block, len(pcm))]) != nil {
					return
				}
				late = append(late, time.Since(due))
			}
		}
		s.Finish(ctx)
	}()

	last := 0
	var lastPartial asr.Event
	var lastAt, settledAt time.Time
	for e := range s.Events() {
		switch e.Type {
		case asr.Partial:
			r.partials++
			if lastPartial.Sentence == e.Sentence {
				r.gap = append(r.gap, time.Since(lastAt))
			}
			lastPartial, lastAt = e, time.Now()
			if e.Settled {
				settledAt = lastAt
			}
		case asr.Final:
			r.finals++
			if e.Source == "live" {
				r.drafts++
			}
			if e.Sentence != last+1 {
				r.outOfOrder = true
			}
			last = e.Sentence
			// EndMS includes 200 ms of silence after the last word.
			lastWord := begin.Add(time.Duration(e.EndMS-200) * time.Millisecond)
			r.finalDelay = append(r.finalDelay, time.Since(lastWord))
			if settledAt.After(lastWord) {
				r.settled = append(r.settled, settledAt.Sub(lastWord))
			}
		case asr.Warning:
			r.warnings++
		}
	}
	r.err = s.Err()
	r.late = <-lateness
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
