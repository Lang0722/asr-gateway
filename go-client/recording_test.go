package asrgateway

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
)

// gateway is a fake. script runs for each connection; n counts them from 1.
func gateway(t *testing.T, script func(n int, c *client)) string {
	t.Helper()
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := int(count.Add(1))
		if r.Header.Get("Authorization") == "Bearer wrong" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer ws.CloseNow()
		c := &client{t: t, ctx: r.Context(), ws: ws}
		_, data, err := ws.Read(c.ctx)
		if err != nil {
			return
		}
		json.Unmarshal(data, &c.start)
		c.send(`{"type":"ready"}`)
		script(n, c)
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

type client struct {
	t     *testing.T
	ctx   context.Context
	ws    *websocket.Conn
	start map[string]any
	audio []byte
}

func (c *client) send(format string, args ...any) {
	c.ws.Write(c.ctx, websocket.MessageText, fmt.Appendf(nil, format, args...))
}

// readUntil collects audio until it has size bytes, or until stop. It returns false on stop.
func (c *client) readUntil(size int) bool {
	for len(c.audio) < size {
		kind, data, err := c.ws.Read(c.ctx)
		if err != nil || kind == websocket.MessageText {
			return false
		}
		c.audio = append(c.audio, data...)
	}
	return true
}

const all = 1 << 40

func (c *client) finish(sentence int, text string) {
	c.send(`{"type":"final","sentence":%d,"text":%q,"end_ms":%d}`, sentence, text, len(c.audio)/bytesPerMS)
	c.send(`{"type":"done"}`)
}

// sound returns samples that count up, so that lost or repeated audio is visible.
func sound(ms int) []byte {
	b := make([]byte, 0, ms*bytesPerMS)
	for i := range ms * bytesPerMS / 2 {
		b = binary.LittleEndian.AppendUint16(b, uint16(i))
	}
	return b
}

func stop(t *testing.T, r *Recording) (string, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return r.Stop(ctx)
}

func TestWholeRecording(t *testing.T) {
	audio := sound(1234)
	url := gateway(t, func(_ int, c *client) {
		if c.start["language"] != "en" || c.start["smoothing"] != false || c.start["punctuation"] != nil || c.start["resumable"] != true {
			t.Errorf("start = %v", c.start)
		}
		c.readUntil(all)
		if !bytes.Equal(c.audio, audio) {
			t.Error("the gateway got different audio")
		}
		c.send(`{"type":"partial","sentence":1,"text":"hello"}`)
		c.finish(1, "Hello.")
	})
	r := Start(url, Options{Language: "en", Smoothing: Bool(false)})
	for i := 0; i < len(audio); i += 777 { // Odd sizes, written before the connection exists
		if _, err := r.Write(audio[i:min(i+777, len(audio))]); err != nil {
			t.Fatal(err)
		}
	}
	if text, err := stop(t, r); text != "Hello." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
	last := Update{}
	for u := range r.Updates() {
		last = u
	}
	if last != (Update{Final: "Hello."}) {
		t.Errorf("last update %+v", last)
	}
	if _, err := r.Write(audio); !errors.Is(err, ErrClosed) {
		t.Error("Write after Stop:", err)
	}
	r.Cancel()
}

func TestLongSpeechIsCut(t *testing.T) {
	step := make(chan struct{})
	url := gateway(t, func(_ int, c *client) {
		for _, e := range []string{
			`{"type":"partial","sentence":1,"text":"One two three"}`,
			`{"type":"final","sentence":1,"text":"One, two.","next":{"type":"partial","sentence":2,"text":"three"}}`,
			`{"type":"polished","sentence":1,"text":"Two."}`,
			`{"type":"partial","sentence":2,"text":"three four"}`,
		} {
			c.send("%s", e)
			step <- struct{}{}
		}
		c.readUntil(all)
		c.finish(2, "Three four.")
	})
	r := Start(url, Options{})
	for _, want := range []Update{{"", "One two three"}, {"One, two.", " three"}, {"Two.", " three"}, {"Two.", " three four"}} {
		<-step
		if got := <-r.Updates(); got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
	}
	if text, err := stop(t, r); text != "Two. Three four." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestReconnectKeepsTheTextOnTheScreen(t *testing.T) {
	step := make(chan struct{})
	url := gateway(t, func(n int, c *client) {
		c.readUntil(1000 * bytesPerMS)
		if n == 1 {
			c.send(`{"type":"partial","sentence":1,"text":"one two three","heard_ms":1000}`)
			<-step
			return
		}
		c.send(`{"type":"partial","sentence":1,"text":"one","heard_ms":300}`)
		c.send(`{"type":"final","sentence":1,"text":"One two.","end_ms":600,"heard_ms":600}`)
		c.send(`{"type":"partial","sentence":2,"text":"three","heard_ms":1000}`)
		c.readUntil(all)
		c.finish(2, "Three.")
	})
	r := Start(url, Options{})
	r.Write(sound(1000))
	for i, want := range []Update{{"", "one two three"}, {"One two.", " three"}} {
		if got := <-r.Updates(); got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
		if i == 0 {
			close(step)
		}
	}
	if text, err := stop(t, r); text != "One two. Three." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestBreakAfterALongTimeWithoutText(t *testing.T) {
	url := gateway(t, func(n int, c *client) {
		if n == 1 {
			c.readUntil(6000 * bytesPerMS)
			return
		}
		c.readUntil(all)
		c.finish(1, "All of it.")
	})
	r := start(url, Options{}, timing{300 * time.Millisecond, time.Second})
	for range 6 { // Longer than giveUp
		r.Write(sound(1000))
		time.Sleep(100 * time.Millisecond)
	}
	if text, err := stop(t, r); text != "All of it." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestReconnectSendsOnlyAudioWithoutText(t *testing.T) {
	for name, end := range map[string]func(c *client){
		"broken":     func(c *client) { c.ws.CloseNow() },
		"restarting": func(c *client) { c.send(`{"type":"error","code":"restarting","fatal":true}`) },
	} {
		t.Run(name, func(t *testing.T) {
			audio := sound(3000)
			url := gateway(t, func(n int, c *client) {
				if n == 1 {
					c.readUntil(2000 * bytesPerMS)
					c.send(`{"type":"final","sentence":1,"text":"First.","end_ms":1000}`)
					c.send(`{"type":"partial","sentence":2,"text":"sec"}`)
					end(c)
					return
				}
				c.readUntil(all)
				if !bytes.Equal(c.audio, audio[1000*bytesPerMS:]) {
					t.Errorf("connection 2 got %d ms", len(c.audio)/bytesPerMS)
				}
				c.finish(1, "Second.")
			})
			r := Start(url, Options{})
			r.Write(audio)
			if text, err := stop(t, r); text != "First. Second." || err != nil {
				t.Fatalf("%q %v", text, err)
			}
		})
	}
}

func TestGatewayStartsLate(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := l.Addr().String()
	l.Close()
	target := gateway(t, func(_ int, c *client) { c.readUntil(all); c.finish(1, "Late.") })
	r := Start("ws://"+address, Options{})
	r.Write(sound(500))
	time.Sleep(300 * time.Millisecond)
	l, err = net.Listen("tcp", address)
	if err != nil {
		t.Skip(err)
	}
	go http.Serve(l, http.RedirectHandler("http"+strings.TrimPrefix(target, "ws"), http.StatusTemporaryRedirect))
	defer l.Close()
	if text, err := stop(t, r); text != "Late." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestGivesUpWithTheTextItHas(t *testing.T) {
	var tries atomic.Int64
	url := gateway(t, func(n int, c *client) {
		tries.Add(1)
		if n == 1 {
			c.readUntil(500 * bytesPerMS)
			c.send(`{"type":"final","sentence":1,"text":"Kept.","end_ms":500}`)
			c.send(`{"type":"partial","sentence":2,"text":"also this"}`)
		}
		c.send(`{"type":"error","code":"internal","message":"again and again","fatal":true}`)
	})
	r := start(url, Options{}, timing{300 * time.Millisecond, time.Second})
	r.Write(sound(2000))
	text, err := stop(t, r)
	if text != "Kept. also this" || !errors.Is(err, ErrOffline) || tries.Load() > 20 {
		t.Fatalf("%q %v after %d tries", text, err, tries.Load())
	}
}

func TestWrongToken(t *testing.T) {
	r := Start(gateway(t, nil), Options{Token: "wrong"})
	r.Write(sound(10))
	_, err := stop(t, r)
	var e *Error
	if !errors.As(err, &e) || e.Code != "unauthorized" {
		t.Fatal(err)
	}
}

func TestMissingWordsAreReported(t *testing.T) {
	const problem = `{"type":"error","code":"asr_unavailable","message":"m","sentence":1}`
	url := gateway(t, func(n int, c *client) {
		c.readUntil(all)
		c.send(problem)
		c.finish(1, "Half a")
	})
	r := Start(url, Options{})
	r.Write(sound(100))
	text, err := stop(t, r)
	var e *Error
	if text != "Half a" || !errors.As(err, &e) || e.Code != "asr_unavailable" {
		t.Fatalf("%q %v", text, err)
	}

	url = gateway(t, func(n int, c *client) {
		c.readUntil(all)
		if n == 1 { // Breaks before the text, so the next connection gets the chance to do better
			c.send(problem)
			return
		}
		c.finish(1, "Whole.")
	})
	r = Start(url, Options{})
	r.Write(sound(100))
	if text, err := stop(t, r); text != "Whole." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestPausedMicrophone(t *testing.T) {
	audio := sound(1000)
	url := gateway(t, func(n int, c *client) {
		if n == 1 {
			c.readUntil(500 * bytesPerMS)
			c.send(`{"type":"final","sentence":1,"text":"One.","end_ms":300}`)
			c.send(`{"type":"silence","end_ms":500}`)
			c.send(`{"type":"error","code":"idle_timeout","fatal":true}`)
			return
		}
		c.readUntil(all)
		if !bytes.Equal(c.audio, audio[500*bytesPerMS:]) {
			t.Errorf("connection 2 got %d ms", len(c.audio)/bytesPerMS)
		}
		c.finish(1, "Two.")
	})
	r := Start(url, Options{})
	r.Write(audio[:500*bytesPerMS])
	time.Sleep(200 * time.Millisecond)
	r.Write(audio[500*bytesPerMS:])
	if text, err := stop(t, r); text != "One. Two." || err != nil {
		t.Fatalf("%q %v", text, err)
	}

	var connections atomic.Int64
	r = Start(gateway(t, func(_ int, c *client) {
		connections.Add(1)
		c.send(`{"type":"error","code":"idle_timeout","fatal":true}`)
	}), Options{})
	time.Sleep(100 * time.Millisecond)
	if text, err := stop(t, r); text != "" || err != nil || connections.Load() != 1 {
		t.Fatalf("stop while paused: %q %v", text, err)
	}
}

func TestDeadNetworkIsNoticed(t *testing.T) {
	url := gateway(t, func(n int, c *client) {
		if n == 1 { // Never reads again, so it never answers a ping
			<-c.ctx.Done()
			return
		}
		c.readUntil(all)
		c.finish(1, "Back.")
	})
	r := start(url, Options{}, timing{10 * time.Second, 50 * time.Millisecond})
	r.Write(sound(300))
	time.Sleep(500 * time.Millisecond)
	if text, err := stop(t, r); text != "Back." || err != nil {
		t.Fatalf("%q %v", text, err)
	}
}

func TestSilenceNeedsNoMemory(t *testing.T) {
	url := gateway(t, func(_ int, c *client) {
		for ms := 1000; c.readUntil(ms * bytesPerMS); ms += 1000 {
			c.send(`{"type":"silence","end_ms":%d}`, ms)
		}
		c.finish(1, "")
	})
	r := Start(url, Options{})
	for range 150 { // More than maxUnsaved, written much faster than real time
		for {
			if _, err := r.Write(make([]byte, 1000*bytesPerMS)); err == nil {
				break
			}
			time.Sleep(time.Millisecond)
		}
	}
	size := all
	for end := time.Now().Add(5 * time.Second); size > 1000*bytesPerMS && time.Now().Before(end); time.Sleep(time.Millisecond) {
		r.mu.Lock()
		size = len(r.audio)
		r.mu.Unlock()
	}
	if size > 1000*bytesPerMS {
		t.Errorf("%d ms kept", size/bytesPerMS)
	}
	if _, err := stop(t, r); err != nil {
		t.Fatal(err)
	}
}

func TestCancel(t *testing.T) {
	url := gateway(t, func(_ int, c *client) {
		for c.ctx.Err() == nil {
			c.send(`{"type":"partial","sentence":1,"text":"x"}`)
		}
	})
	r := Start(url, Options{})
	time.Sleep(50 * time.Millisecond)
	r.Cancel()
	r.Cancel()
	if _, err := r.Write(sound(10)); !errors.Is(err, ErrClosed) {
		t.Error(err)
	}
	Start("ws://127.0.0.1:1", Options{}).Cancel() // While it is still connecting
}

func TestJoin(t *testing.T) {
	for _, c := range [][3]string{
		{"One.", "Two.", "One. Two."}, {"好的。", "取消。", "好的。取消。"},
		{"用这个 server", "Then go.", "用这个 server Then go."}, {"Done.", "好的。", "Done.好的。"}, {"", "a", "a"}, {"a", "", "a"},
	} {
		if got := join(c[0], c[1]); got != c[2] {
			t.Errorf("%q", got)
		}
	}
}

func TestManyRecordings(t *testing.T) {
	audio := sound(2000)
	url := gateway(t, func(_ int, c *client) {
		c.readUntil(all)
		if !bytes.Equal(c.audio, audio) {
			t.Error("mixed up audio")
		}
		c.finish(1, "ok")
	})
	var wg sync.WaitGroup
	for range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r := Start(url, Options{})
			go func() {
				for range r.Updates() {
				}
			}()
			for i := 0; i < len(audio); i += 3200 {
				r.Write(audio[i:min(i+3200, len(audio))])
			}
			if text, err := stop(t, r); text != "ok" || err != nil {
				t.Errorf("%q %v", text, err)
			}
		}()
	}
	wg.Wait()
}
