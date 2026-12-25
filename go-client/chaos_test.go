package asrgateway

import (
	"context"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"
)

// Random recordings against a gateway that breaks all the time. Every word is a number in
// the audio, so the test sees each word that is lost, repeated, or leaves the screen.
// CHAOS=20000 go test -run Chaos . runs more of them.

const frameSize = 32 * bytesPerMS

// speech returns audio in which every sample is the number of its word. 0 is silence.
func speech(rng *rand.Rand, words int) []byte {
	var audio []byte
	add := func(number, frames int) {
		for range frames * frameSize / 2 {
			audio = binary.LittleEndian.AppendUint16(audio, uint16(number))
		}
	}
	add(0, rng.IntN(20))
	for w := 1; w <= words; w++ {
		add(w, 3+rng.IntN(8))
		add(0, 1+rng.IntN(4))
		if rng.IntN(15) == 0 {
			add(0, 10+rng.IntN(300)) // A pause
		}
	}
	add(0, 2)
	return audio
}

// recogniser finds the words like the real gateway: sentences begin and end in silence.
type recogniser struct {
	audio    []byte
	start    int // First frame of the open sentence
	sentence int // Its number
	speech   int // The last frame with a word
}

func (g *recogniser) hear(data []byte) {
	n := g.frames()
	g.audio = append(g.audio, data...)
	for ; n < g.frames(); n++ {
		if g.word(n) != 0 {
			g.speech = n
		}
	}
}

// speaking reports whether the open sentence has any sound yet.
func (g *recogniser) speaking() bool { return g.speech > g.start }

// quiet reports whether the last word is complete.
func (g *recogniser) quiet() bool { return g.speech < g.frames()-1 }

func (g *recogniser) frames() int { return len(g.audio) / frameSize }

func (g *recogniser) word(i int) int { return int(binary.LittleEndian.Uint16(g.audio[i*frameSize:])) }

// text returns the words that are complete between two frames.
func (g *recogniser) text(from, to int) string {
	var words []string
	for i := from; i < to; i++ {
		if g.word(i) != 0 && i+1 < g.frames() && g.word(i+1) == 0 && i+1 <= to {
			words = append(words, strconv.Itoa(g.word(i)))
		}
	}
	return strings.Join(words, " ")
}

func (g *recogniser) partial() string {
	return fmt.Sprintf(`{"type":"partial","sentence":%d,"text":%q,"heard_ms":%d}`,
		g.sentence, g.text(g.start, g.frames()), g.frames()*32)
}

// cut makes everything before this frame final.
func (g *recogniser) cut(end int, more bool) string {
	text, n := g.text(g.start, end), g.sentence
	g.start, g.sentence = end, n+1
	next := ""
	if more {
		next = `,"next":` + g.partial()
	}
	return fmt.Sprintf(`{"type":"final","sentence":%d,"text":%q,"end_ms":%d,"heard_ms":%d%s}`, n, text, end*32, end*32, next)
}

func brokenGateway(rng *rand.Rand) http.HandlerFunc {
	var mu sync.Mutex // rand.Rand is not safe for several connections
	dice := func(n int) int { mu.Lock(); defer mu.Unlock(); return rng.IntN(n) }
	return func(w http.ResponseWriter, r *http.Request) {
		switch dice(12) {
		case 0:
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		case 1:
			panic(http.ErrAbortHandler) // Drops the connection
		}
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer ws.CloseNow()
		send := func(e string) { ws.Write(r.Context(), websocket.MessageText, []byte(e)) }
		if _, _, err := ws.Read(r.Context()); err != nil || dice(12) == 0 {
			return
		}
		send(`{"type":"ready"}`)
		g := &recogniser{sentence: 1, speech: -1}
		life := 1 + dice(400) // Blocks until this connection breaks
		if dice(4) == 0 {
			life = 1 << 30
		}
		for {
			kind, data, err := ws.Read(r.Context())
			if err != nil {
				return
			}
			life--
			if kind == websocket.MessageText { // Stop
				if dice(3) == 0 {
					return
				}
				send(g.cut(g.frames(), false))
				if dice(3) == 0 {
					return
				}
				send(fmt.Sprintf(`{"type":"silence","end_ms":%d}`, (len(g.audio)+bytesPerMS-1)/bytesPerMS))
				if dice(3) == 0 {
					return
				}
				send(`{"type":"done"}`)
				return
			}
			g.hear(data)
			if life <= 0 {
				switch dice(5) {
				case 0:
					send(`{"type":"error","code":"restarting","fatal":true}`)
				case 1:
					send(`{"type":"error","code":"internal","fatal":true}`)
				case 2: // The microphone was off for a long time
					if g.speaking() && g.quiet() {
						send(g.cut(g.frames(), false))
						send(fmt.Sprintf(`{"type":"silence","end_ms":%d}`, len(g.audio)/bytesPerMS))
						send(`{"type":"error","code":"idle_timeout","fatal":true}`)
					}
				case 3: // Hangs, so it does not answer pings either
					time.Sleep(500 * time.Millisecond)
				}
				return
			}
			switch {
			case !g.speaking():
				if g.quiet() && dice(5) == 0 {
					g.start = g.frames()
					send(fmt.Sprintf(`{"type":"silence","end_ms":%d}`, g.start*32))
				}
			case dice(4) == 0:
				send(g.partial())
			case dice(20) == 0:
				if end := g.gap(dice); end > 0 {
					send(g.cut(end, true))
				}
			}
		}
	}
}

// gap returns a random silent frame of the open sentence, or 0.
func (g *recogniser) gap(dice func(int) int) int {
	for range 20 {
		if i := g.start + 1 + dice(g.frames()-g.start); i < g.frames() && g.word(i) == 0 {
			return i
		}
	}
	return 0
}

func numbers(text string) (n []int) {
	for _, w := range strings.Fields(text) {
		i, _ := strconv.Atoi(w)
		n = append(n, i)
	}
	return
}

func chaos(seed uint64) error {
	rng := rand.New(rand.NewPCG(seed, 1))
	total := 1 + rng.IntN([]int{10, 100, 300}[rng.IntN(3)])
	audio := speech(rng, total)
	srv := httptest.NewServer(brokenGateway(rand.New(rand.NewPCG(seed, 2))))
	defer srv.Close()
	srv.Config.ErrorLog = nil
	r := start("ws"+strings.TrimPrefix(srv.URL, "http"), Options{}, timing{2 * time.Minute, time.Second})
	defer r.Cancel()

	problems := make(chan error, 1)
	go func() {
		defer close(problems)
		var err error
		before := Update{}
		for u := range r.Updates() {
			n := numbers(u.Text())
			for i, w := range n {
				if w != i+1 && err == nil {
					err = fmt.Errorf("screen shows %v", n[max(0, i-5):min(len(n), i+5)])
				}
			}
			if len(n) < len(numbers(before.Text())) && err == nil {
				err = fmt.Errorf("words left the screen: %d before, now %d", len(numbers(before.Text())), len(n))
			}
			if !strings.HasPrefix(u.Final, before.Final) && err == nil {
				err = fmt.Errorf("final text changed")
			}
			before = u
			if len(n)%7 == 0 {
				time.Sleep(time.Millisecond) // A slow reader
			}
		}
		if err != nil {
			problems <- err
		}
	}()
	for rest := audio; len(rest) > 0; {
		n := min(len(rest), 1+rng.IntN(9000))
		if _, err := r.Write(rest[:n]); err != nil {
			if err == ErrOffline {
				time.Sleep(time.Millisecond)
				continue
			}
			return fmt.Errorf("Write: %w", err)
		}
		rest = rest[n:]
		if rng.IntN(4) == 0 {
			time.Sleep(time.Duration(rng.IntN(3000)) * time.Microsecond)
		}
		if rng.IntN(200) == 0 {
			time.Sleep(50 * time.Millisecond)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	text, err := r.Stop(ctx)
	if err != nil {
		return fmt.Errorf("Stop: %w", err)
	}
	if n := numbers(text); len(n) != total || !slices.IsSorted(n) || n[0] != 1 || n[total-1] != total {
		return fmt.Errorf("%d words, but the text is %v", total, n)
	}
	return <-problems
}

func TestChaos(t *testing.T) {
	count := 100
	if n, err := strconv.Atoi(os.Getenv("CHAOS")); err == nil {
		count = n
	}
	first := uint64(0)
	if n, err := strconv.Atoi(os.Getenv("SEED")); err == nil {
		first = uint64(n)
	}
	seeds := make(chan uint64)
	var wg sync.WaitGroup
	for range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for seed := range seeds {
				if err := chaos(seed); err != nil {
					t.Errorf("seed %d: %v", seed, err)
				}
			}
		}()
	}
	for i := range count {
		seeds <- first + uint64(i)
	}
	close(seeds)
	wg.Wait()
}
