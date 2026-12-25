package asrgateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
)

// Error is a problem reported by the gateway.
type Error struct {
	Code    string // For example unauthorized, bad_request or idle_timeout
	Message string
}

func (e *Error) Error() string { return fmt.Sprintf("asr gateway: %s: %s", e.Code, e.Message) }

// retryable reports whether a new connection may succeed after err.
func retryable(err error) bool {
	var e *Error
	if !errors.As(err, &e) {
		return true // A network problem
	}
	switch e.Code {
	case "busy", "restarting", "internal", "session_limit", "slow_client", "asr_unavailable":
		return true
	}
	return false
}

type event struct {
	Type     string `json:"type"`
	Sentence int    `json:"sentence"`
	Text     string `json:"text"`
	EndMS    int64  `json:"end_ms"`   // Audio before this is not needed any more
	HeardMS  int64  `json:"heard_ms"` // Audio before this is in the text
	Next     *event `json:"next"`
	Code     string `json:"code"`
	Message  string `json:"message"`
	Fatal    bool   `json:"fatal"`
}

// conn is one WebSocket connection to the gateway.
type conn struct {
	ws    *websocket.Conn
	heard atomic.Value // The time.Time of the last sign of life
}

func dial(ctx context.Context, url string, opt Options) (*conn, error) {
	header := http.Header{}
	if opt.Token != "" {
		header.Set("Authorization", "Bearer "+opt.Token)
	}
	ws, resp, err := websocket.Dial(ctx, url, &websocket.DialOptions{
		HTTPHeader: header, HTTPClient: opt.HTTPClient,
	})
	if err != nil {
		if resp != nil {
			switch resp.StatusCode {
			case http.StatusServiceUnavailable:
				return nil, &Error{"busy", "the gateway accepts no new connections right now"}
			case http.StatusUnauthorized:
				return nil, &Error{"unauthorized", "wrong or missing token"}
			}
		}
		return nil, err
	}
	ws.SetReadLimit(1 << 20)
	c := &conn{ws: ws}
	start, err := json.Marshal(struct {
		Type      string `json:"type"`
		Resumable bool   `json:"resumable"` // See Recording.session
		Options
	}{"start", true, opt})
	if err == nil {
		err = ws.Write(ctx, websocket.MessageText, start)
	}
	if err == nil {
		_, err = c.read(ctx) // "ready", or the reason why not
	}
	if err != nil {
		c.close()
		return nil, err
	}
	return c, nil
}

// read returns the next event. A fatal event becomes an *Error.
func (c *conn) read(ctx context.Context) (event, error) {
	var e event
	_, data, err := c.ws.Read(ctx)
	if err == nil {
		c.heard.Store(time.Now())
		err = json.Unmarshal(data, &e)
	}
	if err == nil && e.Fatal {
		err = &Error{e.Code, e.Message}
	}
	return e, err
}

func (c *conn) sendAudio(ctx context.Context, pcm []byte) error {
	return c.ws.Write(ctx, websocket.MessageBinary, pcm)
}

func (c *conn) sendStop(ctx context.Context) error {
	return c.ws.Write(ctx, websocket.MessageText, []byte(`{"type":"stop"}`))
}

// keepAlive closes the connection when nothing comes from the gateway any more, for
// example after the network changed. Reading then fails, and the recording reconnects.
func (c *conn) keepAlive(ctx context.Context, interval time.Duration) {
	tick := time.NewTicker(interval)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		pingCtx, cancel := context.WithTimeout(ctx, 3*interval)
		err := c.ws.Ping(pingCtx)
		cancel()
		if err == nil {
			c.heard.Store(time.Now())
		} else if time.Since(c.heard.Load().(time.Time)) > 3*interval {
			// A busy gateway may answer late, but then it still sends text.
			c.close()
			return
		}
	}
}

func (c *conn) close() { c.ws.CloseNow() }
