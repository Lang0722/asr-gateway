package asrgateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
)

// fakeGateway accepts a stream, checks the start message, then runs handle.
func fakeGateway(t *testing.T, handle func(ctx context.Context, c *websocket.Conn, start map[string]any)) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer c.CloseNow()
		_, data, err := c.Read(r.Context())
		if err != nil {
			return
		}
		var start map[string]any
		json.Unmarshal(data, &start)
		send(r.Context(), c, `{"type":"ready"}`)
		handle(r.Context(), c, start)
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

func send(ctx context.Context, c *websocket.Conn, s string) {
	c.Write(ctx, websocket.MessageText, []byte(s))
}

func dial(t *testing.T, url string, opt Options) *Stream {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s, err := Dial(ctx, url, opt)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func TestConversation(t *testing.T) {
	var audio atomic.Int64
	url := fakeGateway(t, func(ctx context.Context, c *websocket.Conn, start map[string]any) {
		if start["language"] != "zh" || start["smoothing"] != false || start["end_silence_ms"] != 800.0 {
			t.Errorf("start = %v", start)
		}
		if _, sent := start["punctuation"]; sent {
			t.Error("unset options must not be sent")
		}
		for {
			kind, data, err := c.Read(ctx)
			if err != nil {
				return
			}
			if kind == websocket.MessageText {
				send(ctx, c, `{"type":"final","sentence":1,"text":"你好。","start_ms":10,"end_ms":20,"source":"second_pass"}`)
				send(ctx, c, `{"type":"done"}`)
				c.Close(websocket.StatusNormalClosure, "")
				return
			}
			audio.Add(int64(len(data)))
		}
	})
	s := dial(t, url, Options{Language: "zh", Smoothing: Bool(false), EndSilenceMS: 800})
	ctx := context.Background()
	for range 5 {
		if err := s.SendAudio(ctx, make([]byte, 3200)); err != nil {
			t.Fatal(err)
		}
	}
	if s.SendAudio(ctx, make([]byte, 3)) == nil {
		t.Error("odd-sized audio must be refused")
	}
	if err := s.Finish(ctx); err != nil {
		t.Fatal(err)
	}
	var got []Event
	for e := range s.Events() {
		got = append(got, e)
	}
	if len(got) != 1 || got[0].Text != "你好。" || got[0].EndMS != 20 || s.Err() != nil {
		t.Fatalf("events %+v, err %v", got, s.Err())
	}
	if audio.Load() != 16000 {
		t.Errorf("gateway got %d bytes", audio.Load())
	}
	s.Close()
	s.Close()
}

func TestFatalErrorKeepsItsReason(t *testing.T) {
	url := fakeGateway(t, func(ctx context.Context, c *websocket.Conn, _ map[string]any) {
		send(ctx, c, `{"type":"error","code":"asr_unavailable","message":"m"}`)
		send(ctx, c, `{"type":"error","code":"restarting","message":"m","fatal":true}`)
		c.Close(websocket.StatusServiceRestart, "")
	})
	s := dial(t, url, Options{})
	n := 0
	for e := range s.Events() {
		if n++; e.Type != Warning || e.Code != CodeASRUnavailable {
			t.Errorf("event %+v", e)
		}
	}
	var e *Error
	if n != 1 || !errors.As(s.Err(), &e) || e.Code != CodeRestarting || !Retryable(s.Err()) {
		t.Fatalf("n=%d err=%v", n, s.Err())
	}
	if err := s.SendAudio(context.Background(), make([]byte, 2)); !errors.As(err, &e) {
		t.Errorf("SendAudio should explain why: %v", err)
	}
}

func TestLostConnection(t *testing.T) {
	url := fakeGateway(t, func(_ context.Context, c *websocket.Conn, _ map[string]any) { c.CloseNow() })
	s := dial(t, url, Options{})
	for range s.Events() {
	}
	if !errors.Is(s.Err(), ErrConnectionLost) || !Retryable(s.Err()) {
		t.Fatal(s.Err())
	}
}

func TestCloseDoesNotHangWithUnreadEvents(t *testing.T) {
	url := fakeGateway(t, func(ctx context.Context, c *websocket.Conn, _ map[string]any) {
		for ctx.Err() == nil {
			if c.Write(ctx, websocket.MessageText, []byte(`{"type":"partial"}`)) != nil {
				return
			}
		}
	})
	s := dial(t, url, Options{})
	time.Sleep(50 * time.Millisecond)
	s.Close()
	timeout := time.After(3 * time.Second)
	for {
		select {
		case _, open := <-s.Events():
			if !open {
				if s.Err() != nil {
					t.Error("Close is not a failure:", s.Err())
				}
				return
			}
		case <-timeout:
			t.Fatal("Events was never closed")
		}
	}
}

func TestDialRetry(t *testing.T) {
	var calls atomic.Int64
	status := http.StatusServiceUnavailable
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) <= 2 || status == http.StatusUnauthorized {
			w.WriteHeader(status)
			return
		}
		if r.Header.Get("Authorization") != "Bearer s3" {
			t.Error("token missing")
		}
		c, _ := websocket.Accept(w, r, nil)
		defer c.CloseNow()
		c.Read(r.Context())
		send(r.Context(), c, `{"type":"ready"}`)
		c.Read(r.Context())
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s, err := DialRetry(ctx, srv.URL, Options{Token: "s3"})
	if err != nil || calls.Load() != 3 {
		t.Fatal(err, calls.Load())
	}
	s.Close()

	status = http.StatusUnauthorized
	calls.Store(0)
	if _, err := DialRetry(ctx, srv.URL, Options{}); err == nil || calls.Load() != 1 {
		t.Fatal("a wrong token must not be retried:", err, calls.Load())
	}
}

func TestManyStreamsAtOnce(t *testing.T) {
	url := fakeGateway(t, func(ctx context.Context, c *websocket.Conn, _ map[string]any) {
		for {
			kind, _, err := c.Read(ctx)
			if err != nil {
				return
			}
			if kind == websocket.MessageText {
				send(ctx, c, `{"type":"done"}`)
				return
			}
			send(ctx, c, `{"type":"partial"}`)
		}
	})
	var wg sync.WaitGroup
	for range 100 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			s, err := Dial(ctx, url, Options{})
			if err != nil {
				t.Error(err)
				return
			}
			defer s.Close()
			go func() {
				for range 20 {
					s.SendAudio(ctx, make([]byte, 320))
				}
				s.Finish(ctx)
			}()
			n := 0
			for range s.Events() {
				n++
			}
			if n != 20 || s.Err() != nil {
				t.Errorf("n=%d err=%v", n, s.Err())
			}
		}()
	}
	wg.Wait()
}
