// Package asrgateway turns speech into text through the ASR gateway.
//
// One Recording is one press of the microphone button:
//
//	rec := asr.Start("ws://gateway:9000/ws", asr.Options{Language: "zh"})
//	defer rec.Cancel()
//
//	go func() {
//		for u := range rec.Updates() {
//			show(u.Final, u.Live) // Show Live dimmed: it may still change
//		}
//	}()
//	for pcm := range microphone { // 16 kHz, mono, 16-bit little-endian
//		rec.Write(pcm)
//	}
//	text, err := rec.Stop(ctx) // The whole text
//
// Start returns at once and connects in the background, so the first words are
// never lost. If the connection breaks, the client connects again and sends the
// audio that has no final text yet. A server can hold thousands of recordings.
package asrgateway

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"slices"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

// SampleRate is the only sample rate the gateway accepts.
const SampleRate = 16000

const (
	bytesPerMS  = SampleRate * 2 / 1000
	blockSize   = 100 * bytesPerMS     // One message
	maxUnsaved  = 120_000 * bytesPerMS // Audio kept while there is no final text for it
	dialTimeout = 10 * time.Second
	firstPause  = 100 * time.Millisecond // Before connecting again
	longPause   = 3 * time.Second
)

type timing struct {
	giveUp time.Duration // After this long without any progress
	ping   time.Duration // Finds a dead network within about four intervals
}

// Options for one recording. Nil and empty fields use the gateway's config.yaml.
type Options struct {
	Language     string   `json:"language,omitempty"` // zh, en, ... More reliable than auto
	Hotwords     []string `json:"hotwords,omitempty"`
	Punctuation  *bool    `json:"punctuation,omitempty"`
	Smoothing    *bool    `json:"smoothing,omitempty"`
	NumberFormat *bool    `json:"number_format,omitempty"`

	Token      string       `json:"-"`
	HTTPClient *http.Client `json:"-"` // Optional, for custom TLS. Must have no Timeout
}

// Bool returns a pointer, for the optional fields of Options.
func Bool(v bool) *bool { return &v }

// Update is the text of the whole recording so far. Each one replaces the last.
type Update struct {
	Final string // Will not change any more, except for an optional polish by an LLM
	Live  string // Follows Final and may still change
}

// Text returns all text.
func (u Update) Text() string { return u.Final + u.Live }

var (
	// ErrClosed is returned by Write after Stop or Cancel.
	ErrClosed = errors.New("asr gateway: recording is closed")
	// ErrOffline means that there was no working connection for too long. Write also
	// returns it while two minutes of audio are waiting for their text.
	ErrOffline = errors.New("asr gateway: no connection")
)

// Recording is safe for use by several goroutines.
type Recording struct {
	url     string
	opt     Options
	wait    timing
	ctx     context.Context
	cancel  context.CancelFunc
	updates chan Update
	done    chan struct{} // Closed when run has ended

	mu       sync.Mutex
	wake     chan struct{} // Closed and replaced when there is something to send
	audio    []byte        // Audio that has no final text yet
	start    int64         // Position of audio[0] in the recording, in bytes
	sent     int64         // Position up to which this connection has the audio
	everSent int64         // The furthest position that any connection had
	progress time.Time     // When new audio was sent or audio got its final text
	stopping bool

	sentences []string // Finished sentences
	final     string   // All of them together
	live      string   // Text of the open sentence
	covered   int64    // This text covers the audio up to here
	shown     Update   // What the user sees ...
	shownTo   int64    // ... and the audio it covers
	problem   error    // Why the next final text may miss some words
	err       error
}

// Start begins a recording. It never blocks and never fails; problems with the
// connection are reported by Stop and Err.
func Start(url string, opt Options) *Recording {
	return start(url, opt, timing{giveUp: time.Minute, ping: 5 * time.Second})
}

func start(url string, opt Options, wait timing) *Recording {
	ctx, cancel := context.WithCancel(context.Background())
	r := &Recording{url: url, opt: opt, wait: wait, ctx: ctx, cancel: cancel, updates: make(chan Update, 1),
		done: make(chan struct{}), wake: make(chan struct{}), progress: time.Now()}
	go r.run()
	return r
}

// Write adds audio: 16 kHz, mono, 16-bit little-endian, in blocks of any size.
// It copies pcm and does not wait for the network.
func (r *Recording) Write(pcm []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	switch {
	case r.stopping || r.ctx.Err() != nil:
		if r.err != nil {
			return 0, r.err
		}
		return 0, ErrClosed
	case len(r.audio)+len(pcm) > maxUnsaved:
		return 0, ErrOffline
	}
	r.audio = append(r.audio, pcm...)
	r.signal()
	return len(pcm), nil
}

// Updates delivers the newest text. A slow reader skips older updates and never
// holds up the recording. The channel closes when the recording has ended.
func (r *Recording) Updates() <-chan Update { return r.updates }

// Text returns the newest text at any time, also after an error.
func (r *Recording) Text() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.shown.Text()
}

// Err returns why the recording ended early or may miss some words, or nil.
func (r *Recording) Err() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.err
}

// Stop ends the recording and returns the whole text. If something failed, it
// returns the error together with the text recognised until then. When ctx ends
// first, the recording is cancelled.
func (r *Recording) Stop(ctx context.Context) (string, error) {
	r.mu.Lock()
	r.stopping = true
	r.signal()
	r.mu.Unlock()
	select {
	case <-r.done:
		return r.Text(), r.Err()
	case <-ctx.Done():
		r.Cancel()
		return r.Text(), ctx.Err()
	}
}

// Cancel drops the recording at once. It does nothing after the end.
func (r *Recording) Cancel() {
	r.cancel()
	<-r.done
}

// signal wakes the sender. The caller holds mu.
func (r *Recording) signal() {
	close(r.wake)
	r.wake = make(chan struct{})
}

// publish shows the newest text, instead of an update that nobody has read yet.
// After a reconnect it waits until the new connection has read as much audio as
// the old one, so no words leave the screen. The caller holds mu.
func (r *Recording) publish() {
	if r.covered < r.shownTo {
		return
	}
	r.shown = Update{Final: r.final, Live: join(r.final, r.live)[len(r.final):]}
	r.shownTo = r.covered
	select {
	case <-r.updates:
	default:
	}
	r.updates <- r.shown
}

// run connects, and connects again after a failure, until the text is complete.
func (r *Recording) run() {
	defer close(r.done)
	defer close(r.updates)
	defer r.cancel()
	pause := firstPause
	for {
		if r.nothingLeft() {
			r.finish()
			return
		}
		began := time.Now()
		err := r.session()
		if err == nil || r.ctx.Err() != nil {
			return
		}
		var e *Error
		if errors.As(err, &e) && e.Code == "idle_timeout" {
			r.waitForAudio() // The microphone was paused
			continue
		}
		if !retryable(err) {
			r.fail(err)
			return
		}
		r.mu.Lock()
		progress := r.progress
		r.mu.Unlock()
		if time.Since(progress) > r.wait.giveUp {
			r.fail(fmt.Errorf("%w: %w", ErrOffline, err))
			return
		}
		if progress.After(began) {
			pause = firstPause
		}
		select {
		case <-r.ctx.Done():
			return
		case <-time.After(pause/2 + rand.N(pause)):
		}
		pause = min(pause*2, longPause)
	}
}

func (r *Recording) fail(err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.err = err
}

// finish shows the final text only.
func (r *Recording) finish() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.live, r.covered = "", r.shownTo
	r.publish()
}

// nothingLeft reports whether the recording is complete without a connection.
func (r *Recording) nothingLeft() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.stopping && len(r.audio) < 2
}

// waitForAudio returns when there is something to send, and after Stop or Cancel.
func (r *Recording) waitForAudio() {
	for {
		r.mu.Lock()
		wake, ready := r.wake, r.stopping || len(r.audio) >= blockSize
		r.progress = time.Now()
		r.mu.Unlock()
		if ready {
			return
		}
		select {
		case <-wake:
		case <-r.ctx.Done():
			return
		}
	}
}

// session runs one connection. It returns nil when the text is complete.
func (r *Recording) session() error {
	dialCtx, cancelDial := context.WithTimeout(r.ctx, dialTimeout)
	defer cancelDial()
	c, err := dial(dialCtx, r.url, r.opt)
	if err != nil {
		return err
	}

	r.mu.Lock()
	first, earlier := r.start, len(r.sentences) // What this connection continues
	r.sent, r.covered = first, first
	r.live, r.problem = "", nil
	r.mu.Unlock()

	ctx, cancel := context.WithCancel(r.ctx)
	var helpers sync.WaitGroup
	helpers.Add(2)
	go func() { defer helpers.Done(); r.send(ctx, c) }() // If it fails, reading fails too
	go func() { defer helpers.Done(); c.keepAlive(ctx, r.wait.ping) }()
	defer func() { // Nothing of this connection may touch the next one
		cancel()
		c.close()
		helpers.Wait()
	}()
	for {
		e, err := c.read(r.ctx)
		if err != nil {
			return err
		}
		if e.Type == "done" {
			r.finish()
			return nil
		}
		r.handle(e, first, earlier)
	}
}

// handle takes one event. Its times count from position first, and its sentence
// numbers continue after the earlier sentences.
func (r *Recording) handle(e event, first int64, earlier int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	end := first + e.EndMS*bytesPerMS
	switch e.Type {
	case "partial":
		r.live = e.Text
	case "final":
		r.sentences = append(r.sentences, e.Text)
		r.final, r.live = join(r.final, e.Text), ""
		if e.Next != nil { // The sentence was cut while the person was speaking
			r.live, e.HeardMS = e.Next.Text, e.Next.HeardMS
		}
		if r.problem != nil {
			r.err, r.problem = r.problem, nil
		}
		r.drop(end)
	case "polished":
		if i := earlier + e.Sentence - 1; i >= earlier && i < len(r.sentences) {
			r.sentences[i], r.final = e.Text, ""
			for _, text := range r.sentences {
				r.final = join(r.final, text)
			}
		}
	case "silence":
		r.drop(end)
		return
	case "error": // The gateway did what it could
		r.problem = &Error{e.Code, e.Message}
		return
	default:
		return
	}
	r.covered = max(r.covered, first+e.HeardMS*bytesPerMS)
	r.publish()
}

// drop forgets the audio before position end, so it is never sent again. The caller holds mu.
func (r *Recording) drop(end int64) {
	if n := min(end, r.sent) - r.start; n > 0 {
		r.audio = r.audio[n:] // append frees this part when it needs more room
		r.start += n
		r.progress = time.Now()
	}
}

// send streams the audio that this connection does not have yet, then says stop.
func (r *Recording) send(ctx context.Context, c *conn) {
	for {
		r.mu.Lock()
		wake, stopping := r.wake, r.stopping
		waiting := r.audio[r.sent-r.start:]
		waiting = waiting[:len(waiting)&^1] // Whole samples only
		var block []byte
		if len(waiting) >= blockSize || stopping {
			block = slices.Clone(waiting[:min(len(waiting), blockSize)])
			// Counted before it is sent, because the answer can overtake this goroutine.
			r.sent += int64(len(block))
			if r.sent > r.everSent {
				r.everSent, r.progress = r.sent, time.Now()
			}
		}
		r.mu.Unlock()

		switch {
		case len(block) > 0:
			if c.sendAudio(ctx, block) != nil {
				return
			}
		case stopping:
			c.sendStop(ctx)
			return
		default:
			select {
			case <-wake:
			case <-ctx.Done():
				return
			}
		}
	}
}

// join adds a sentence. Chinese and Japanese text needs no space in between.
func join(a, b string) string {
	if a == "" || b == "" {
		return a + b
	}
	last, _ := utf8.DecodeLastRuneInString(a)
	first, _ := utf8.DecodeRuneInString(b)
	if unicode.IsSpace(last) || unicode.IsSpace(first) || wide(last) || wide(first) {
		return a + b
	}
	return a + " " + b
}

func wide(c rune) bool {
	return unicode.In(c, unicode.Han, unicode.Hiragana, unicode.Katakana) ||
		c >= 0x3000 && c <= 0x303F || c >= 0xFF00 && c <= 0xFFEF
}
