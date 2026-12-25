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
	silenceKept = 10_000 * bytesPerMS  // Audio kept while nobody speaks
	dialTimeout = 10 * time.Second
)

type timing struct {
	giveUp time.Duration // After this long without any progress
	ping   time.Duration // Finds a dead network within two intervals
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

type sentence struct {
	text  string
	final bool
}

// Text returns all text.
func (u Update) Text() string { return u.Final + u.Live }

var (
	// ErrClosed is returned by Write after Stop or Cancel.
	ErrClosed = errors.New("asr gateway: recording is closed")
	// ErrOffline means the gateway could not be reached for too long.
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

	mu        sync.Mutex
	wake      chan struct{} // Closed and replaced when there is something to send
	audio     []byte        // Audio without final text
	start     int64         // Position of audio[0] in the recording, in bytes
	sent      int64         // Position up to which this connection has the audio
	lastWrite time.Time
	stopping  bool
	speaking  bool // The gateway has heard speech that has no final text yet
	sentences []sentence
	err       error
}

// Start begins a recording. It never blocks and never fails; problems with the
// connection are reported by Stop and Err.
func Start(url string, opt Options) *Recording {
	return start(url, opt, timing{giveUp: 30 * time.Second, ping: 5 * time.Second})
}

func start(url string, opt Options, wait timing) *Recording {
	ctx, cancel := context.WithCancel(context.Background())
	r := &Recording{url: url, opt: opt, wait: wait, ctx: ctx, cancel: cancel, updates: make(chan Update, 1),
		done: make(chan struct{}), wake: make(chan struct{})}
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
	r.lastWrite = time.Now()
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
	return r.current().Text()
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

// current joins the text. The caller holds mu.
func (r *Recording) current() Update {
	text, final := "", 0
	for i, sentence := range r.sentences {
		text = join(text, sentence.text)
		if sentence.final && final == i {
			final++
		}
	}
	u := Update{}
	for _, sentence := range r.sentences[:final] {
		u.Final = join(u.Final, sentence.text)
	}
	u.Live = text[len(u.Final):]
	return u
}

// publish replaces an update that nobody has read yet. The caller holds mu.
func (r *Recording) publish() {
	select {
	case <-r.updates:
	default:
	}
	r.updates <- r.current()
}

// run connects, and connects again after a failure, until the text is complete.
func (r *Recording) run() {
	defer close(r.done)
	defer close(r.updates)
	defer r.cancel()
	lastProgress, pause := time.Now(), 100*time.Millisecond
	for {
		progress, err := r.session()
		if err == nil || r.ctx.Err() != nil {
			return
		}
		var e *Error
		if errors.As(err, &e) && e.Code == "idle_timeout" {
			if !r.waitForAudio() { // The microphone was paused. Connect again when it goes on
				return
			}
			progress = true
		} else if !retryable(err) {
			r.fail(err)
			return
		}
		if progress {
			lastProgress, pause = time.Now(), 100*time.Millisecond
		}
		if time.Since(lastProgress) > r.wait.giveUp {
			r.fail(fmt.Errorf("%w: %w", ErrOffline, err))
			return
		}
		select {
		case <-r.ctx.Done():
			return
		case <-time.After(pause/2 + rand.N(pause)):
		}
		pause = min(pause*2, 3*time.Second)
	}
}

func (r *Recording) fail(err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.err = err
}

// waitForAudio returns false when the recording ends without any more audio.
func (r *Recording) waitForAudio() bool {
	for {
		r.mu.Lock()
		wake, stopping := r.wake, r.stopping
		// Audio written a moment ago may have crossed with the gateway's goodbye.
		more := r.start+int64(len(r.audio)) > r.sent+1 || time.Since(r.lastWrite) < 5*time.Second
		r.mu.Unlock()
		if more || stopping {
			return more
		}
		select {
		case <-wake:
		case <-r.ctx.Done():
			return false
		}
	}
}

// session runs one connection. It returns nil when the text is complete.
// progress reports whether some text became final.
func (r *Recording) session() (progress bool, err error) {
	dialCtx, cancelDial := context.WithTimeout(r.ctx, dialTimeout)
	defer cancelDial()
	c, err := dial(dialCtx, r.url, r.opt)
	if err != nil {
		return false, err
	}

	r.mu.Lock()
	first := r.start // This connection's audio begins here
	r.sent = first
	earlier := 0 // Its sentence 1 follows these sentences
	for earlier < len(r.sentences) && r.sentences[earlier].final {
		earlier++
	}
	// Keep showing the live text until the new connection replaces it.
	r.sentences = r.sentences[:min(len(r.sentences), earlier+1)]
	r.speaking = false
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
			return progress, err
		}
		if e.Type == "done" {
			r.finish()
			return true, nil
		}
		progress = r.handle(e, first, earlier) || progress
	}
}

// finish removes live text that never became final.
func (r *Recording) finish() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sentences = slices.DeleteFunc(r.sentences, func(s sentence) bool { return !s.final })
	r.publish()
}

// handle returns true when a sentence became final.
func (r *Recording) handle(e event, first int64, earlier int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if e.Type == "error" {
		// The gateway did what it could, but words may be missing.
		r.err = &Error{e.Code, e.Message}
		return false
	}
	index := earlier + e.Sentence - 1
	if e.Sentence < 1 || index > len(r.sentences)+8 {
		return false
	}
	for len(r.sentences) <= index {
		r.sentences = append(r.sentences, sentence{})
	}
	s := &r.sentences[index]
	switch e.Type {
	case "speech_start":
		r.speaking = true
		return false
	case "partial":
		if !s.final {
			s.text = e.Text
		}
	case "polished":
		s.text = e.Text
	case "final":
		s.text, s.final = e.Text, true
		r.speaking = index < len(r.sentences)-1
		// This audio has its text now, so it never has to be sent again.
		r.drop(first + int64(e.EndMS)*bytesPerMS)
	default:
		return false
	}
	r.publish()
	return e.Type == "final"
}

// drop forgets the audio before position end. The caller holds mu.
func (r *Recording) drop(end int64) {
	if n := min(end, r.sent) - r.start; n > 0 {
		r.audio = slices.Clone(r.audio[n:])
		r.start += n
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
		}
		r.mu.Unlock()

		switch {
		case len(block) > 0:
			if c.sendAudio(ctx, block) != nil {
				return
			}
			r.markSent(len(block))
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

func (r *Recording) markSent(n int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sent += int64(n)
	if !r.speaking && r.sent-r.start > 2*silenceKept { // Nobody speaks, so save memory
		r.drop(r.sent - silenceKept)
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
