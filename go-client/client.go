// Package asrgateway is the Go client for the ASR gateway.
//
// Open one Stream per speaker. Streams are independent, so a server can hold
// thousands of them at once.
//
//	stream, err := asrgateway.Dial(ctx, "ws://gateway:9000/ws", asrgateway.Options{Language: "zh"})
//	if err != nil { ... }
//	defer stream.Close()
//
//	go func() {
//		for pcm := range audio {           // 16 kHz, mono, 16-bit little-endian
//			if stream.SendAudio(ctx, pcm) != nil { return }
//		}
//		stream.Finish(ctx)
//	}()
//	for event := range stream.Events() { ... }
//	if err := stream.Err(); err != nil { ... }
package asrgateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"sync"
	"time"

	"github.com/coder/websocket"
)

// SampleRate is the only sample rate the gateway accepts.
const SampleRate = 16000

// Event types.
const (
	SpeechStart = "speech_start" // A sentence began
	Partial     = "partial"      // Live text. Each one replaces the last one
	Final       = "final"        // The finished sentence
	Polished    = "polished"     // Replaces the Final with the same Sentence number
	Warning     = "error"        // One sentence or refresh failed; the stream continues
)

// Error codes the gateway can send.
const (
	CodeBusy           = "busy"            // At its connection limit
	CodeRestarting     = "restarting"      // Shutting down; all received audio was handled
	CodeUnauthorized   = "unauthorized"    // Wrong or missing token
	CodeBadRequest     = "bad_request"     // Invalid options or audio
	CodeIdleTimeout    = "idle_timeout"    // No audio arrived for too long
	CodeSessionLimit   = "session_limit"   // The stream was open for too long
	CodeSlowClient     = "slow_client"     // Events were not read quickly enough
	CodeASRUnavailable = "asr_unavailable" // The speech model did not answer
	CodeASRRejected    = "asr_rejected"    // The speech model does not accept the options
	CodeInternal       = "internal"
)

// Event is one message from the gateway.
type Event struct {
	Type     string `json:"type"`
	Sentence int    `json:"sentence"`
	Text     string `json:"text"`     // What to show. Empty in a Final means it was only noise
	Stable   string `json:"stable"`   // Partial: the beginning of Text, which rarely changes
	Draft    string `json:"draft"`    // Partial: the rest of Text
	Settled  bool   `json:"settled"`  // Partial: made from all audio so far, after a short pause
	RawText  string `json:"raw_text"` // Final and Polished: the model's text before any clean-up
	StartMS  int    `json:"start_ms"`
	EndMS    int    `json:"end_ms"`
	Source   string `json:"source"` // "second_pass", or "live" when the second pass failed
	Code     string `json:"code"`
	Message  string `json:"message"`
	Fatal    bool   `json:"fatal"`
}

// Options for one stream. Nil and empty fields use the gateway's config.yaml.
type Options struct {
	Language     string   `json:"language,omitempty"`
	Hotwords     []string `json:"hotwords,omitempty"`
	Punctuation  *bool    `json:"punctuation,omitempty"`
	Smoothing    *bool    `json:"smoothing,omitempty"`
	NumberFormat *bool    `json:"number_format,omitempty"`

	// EndSilenceMS is the pause that makes a sentence final (300 to 30000).
	// For push-to-talk use 10000 and call Finish when the button is released.
	EndSilenceMS int `json:"end_silence_ms,omitempty"`

	Token      string       `json:"-"`
	HTTPClient *http.Client `json:"-"` // Optional, for custom TLS. Must have no Timeout
}

// Bool returns a pointer, for the optional fields of Options.
func Bool(v bool) *bool { return &v }

// Error is a problem reported by the gateway.
type Error struct {
	Code    string
	Message string
}

func (e *Error) Error() string { return fmt.Sprintf("asr gateway: %s: %s", e.Code, e.Message) }

// ErrConnectionLost means the connection ended without a reason from the gateway.
var ErrConnectionLost = errors.New("asr gateway: connection lost")

// Retryable reports whether opening a new stream may succeed after err.
func Retryable(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var e *Error
	if errors.As(err, &e) {
		switch e.Code {
		case CodeBusy, CodeRestarting, CodeInternal, CodeSessionLimit:
			return true
		}
		return false
	}
	return true // A network problem
}

// Stream is one connection. SendAudio, Finish and Close are safe to call from
// different goroutines. Events must be read until the channel closes.
type Stream struct {
	conn   *websocket.Conn
	events chan Event
	cancel context.CancelFunc
	ctx    context.Context

	mu     sync.Mutex
	err    error
	closed bool
}

// Dial opens a stream. ctx limits only the opening, not the stream itself.
func Dial(ctx context.Context, url string, opt Options) (*Stream, error) {
	header := http.Header{}
	if opt.Token != "" {
		header.Set("Authorization", "Bearer "+opt.Token)
	}
	conn, resp, err := websocket.Dial(ctx, url, &websocket.DialOptions{
		HTTPHeader: header, HTTPClient: opt.HTTPClient,
	})
	if err != nil {
		if resp != nil {
			switch resp.StatusCode {
			case http.StatusServiceUnavailable:
				return nil, &Error{CodeBusy, "the gateway accepts no new connections right now"}
			case http.StatusUnauthorized:
				return nil, &Error{CodeUnauthorized, "wrong or missing token"}
			}
		}
		return nil, fmt.Errorf("asr gateway: dial: %w", err)
	}
	conn.SetReadLimit(1 << 20)

	start, err := json.Marshal(struct {
		Type string `json:"type"`
		Options
	}{"start", opt})
	if err == nil {
		err = conn.Write(ctx, websocket.MessageText, start)
	}
	var first Event
	if err == nil {
		first, err = read(ctx, conn)
	}
	if err == nil && first.Type != "ready" {
		err = &Error{first.Code, first.Message}
	}
	if err != nil {
		conn.CloseNow()
		return nil, err
	}

	life, cancel := context.WithCancel(context.Background())
	s := &Stream{conn: conn, events: make(chan Event, 64), ctx: life, cancel: cancel}
	go s.listen()
	return s, nil
}

// DialRetry is Dial with growing, randomised pauses while the error is
// Retryable. It gives up when ctx ends, so always pass a ctx with a deadline.
func DialRetry(ctx context.Context, url string, opt Options) (*Stream, error) {
	pause := 100 * time.Millisecond
	for {
		s, err := Dial(ctx, url, opt)
		if err == nil || !Retryable(err) {
			return s, err
		}
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("%w (last error: %w)", ctx.Err(), err)
		case <-time.After(pause/2 + rand.N(pause)):
		}
		pause = min(pause*2, 5*time.Second)
	}
}

func read(ctx context.Context, conn *websocket.Conn) (Event, error) {
	var e Event
	_, data, err := conn.Read(ctx)
	if err == nil {
		err = json.Unmarshal(data, &e)
	}
	return e, err
}

func (s *Stream) listen() {
	defer close(s.events)
	defer s.cancel()
	defer s.conn.CloseNow()
	for {
		e, err := read(s.ctx, s.conn)
		switch {
		case err != nil:
			s.fail(fmt.Errorf("%w: %v", ErrConnectionLost, err))
			return
		case e.Type == "done":
			s.conn.Close(websocket.StatusNormalClosure, "")
			return
		case e.Type == Warning && e.Fatal:
			s.fail(&Error{e.Code, e.Message})
			return
		}
		select {
		case s.events <- e:
		case <-s.ctx.Done():
			return
		}
	}
}

func (s *Stream) fail(err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err == nil && !s.closed {
		s.err = err
	}
}

// Events delivers results in order. The channel closes when the stream ends;
// then check Err. If nobody reads it, the gateway ends the stream.
func (s *Stream) Events() <-chan Event { return s.events }

// Err returns why the stream ended, or nil after a normal end or Close.
func (s *Stream) Err() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.err
}

// SendAudio sends 16 kHz mono 16-bit little-endian PCM. About 100 ms (3200
// bytes) at a time works best. pcm can be reused once SendAudio returns.
// If ctx ends during a write, the connection can no longer be used.
func (s *Stream) SendAudio(ctx context.Context, pcm []byte) error {
	if len(pcm) == 0 {
		return nil
	}
	if len(pcm)%2 != 0 {
		return &Error{CodeBadRequest, "16-bit audio needs an even number of bytes"}
	}
	return s.write(ctx, websocket.MessageBinary, pcm)
}

// Finish says that no more audio follows. The remaining results still arrive
// on Events, which then closes.
func (s *Stream) Finish(ctx context.Context) error {
	return s.write(ctx, websocket.MessageText, []byte(`{"type":"stop"}`))
}

func (s *Stream) write(ctx context.Context, kind websocket.MessageType, data []byte) error {
	err := s.conn.Write(ctx, kind, data)
	if err != nil {
		if reason := s.Err(); reason != nil {
			return reason // More useful than "use of closed connection"
		}
	}
	return err
}

// Close ends the stream at once and drops unfinished results. It is safe to
// call more than once, and after a normal end.
func (s *Stream) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.cancel()
	return s.conn.CloseNow()
}
