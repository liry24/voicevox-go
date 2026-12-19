package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
)

type stubWorkerEngine struct {
	closed atomic.Int32
}

func (e *stubWorkerEngine) Version() string                             { return "0.17.1-test" }
func (e *stubWorkerEngine) LoadVoiceModel(string) (core.ModelID, error) { return core.ModelID{}, nil }
func (e *stubWorkerEngine) UnloadVoiceModel(core.ModelID) error         { return nil }
func (e *stubWorkerEngine) IsLoadedVoiceModel(core.ModelID) bool        { return false }
func (e *stubWorkerEngine) CreateAudioQuery(string, uint32) ([]byte, error) {
	return []byte(`{}`), nil
}
func (e *stubWorkerEngine) Synthesis([]byte, uint32, bool) ([]byte, error) { return nil, nil }
func (e *stubWorkerEngine) TTS(string, uint32, bool) ([]byte, error)       { return nil, nil }
func (e *stubWorkerEngine) RenderPCM([]byte, uint32, bool) ([]byte, error) { return nil, nil }
func (e *stubWorkerEngine) Close() error {
	e.closed.Add(1)
	return nil
}

func TestDumpSpeakersWithoutEngineInit(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "0.vvm"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "custom.vvm"), []byte("custom"), 0o644); err != nil {
		t.Fatal(err)
	}

	var engineCalled atomic.Bool
	var inspected []string
	customID, _ := core.ParseModelID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
	deps := runtimeDeps{
		NewEngine: func(core.Config) (core.Engine, error) {
			engineCalled.Store(true)
			t.Fatal("NewEngine must NOT be called for --dump-speakers")
			return nil, nil
		},
		Inspector: catalog.InspectorFunc(func(path string) (core.ModelID, string, error) {
			inspected = append(inspected, filepath.Base(path))
			return customID, `[{"name":"Custom","speaker_uuid":"custom-u","version":"1.0","styles":[{"id":999,"name":"N","type":"talk"}]}]`, nil
		}),
	}

	// 1. Local only (tier="") -> 0.vvm (4 speakers) + custom.vvm (1 speaker) = 5; only custom.vvm inspected.
	var stdout, stderr bytes.Buffer
	env := map[string]string{"VV_MODELS_DIR": dir}
	if err := runWithDeps([]string{"--dump-speakers"}, func(k string) string { return env[k] }, nil, &stdout, &stderr, deps); err != nil {
		t.Fatalf("runWithDeps --dump-speakers: %v stderr=%s", err, stderr.String())
	}
	if engineCalled.Load() {
		t.Fatal("engine should never be initialized")
	}
	if len(inspected) != 1 || inspected[0] != "custom.vvm" {
		t.Fatalf("inspected = %v, want [custom.vvm]", inspected)
	}
	var speakers []catalog.Speaker
	if err := json.Unmarshal(stdout.Bytes(), &speakers); err != nil {
		t.Fatalf("decode speakers JSON: %v raw=%s", err, stdout.String())
	}
	if len(speakers) != 5 {
		t.Fatalf("len(speakers) = %d, want 5", len(speakers))
	}

	// 2. Commercial tier -> includes all 19 commercial VVMs (strictly > 5 speakers).
	stdout.Reset()
	stderr.Reset()
	inspected = nil
	env["VV_LAZY_VVM_TIER"] = "commercial"
	if err := runWithDeps([]string{"--dump-speakers"}, func(k string) string { return env[k] }, nil, &stdout, &stderr, deps); err != nil {
		t.Fatalf("runWithDeps --dump-speakers commercial: %v stderr=%s", err, stderr.String())
	}
	var commSpeakers []catalog.Speaker
	if err := json.Unmarshal(stdout.Bytes(), &commSpeakers); err != nil {
		t.Fatalf("decode commercial speakers JSON: %v", err)
	}
	if len(commSpeakers) <= 10 {
		t.Fatalf("expected many commercial speakers, got %d", len(commSpeakers))
	}
}

func TestWorkerLifecycleTriggersRunDefers(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "0.vvm"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("idle_exit_ttl", func(t *testing.T) {
		eng := &stubWorkerEngine{}
		var stdout, stderr bytes.Buffer
		env := map[string]string{
			"VV_HOST":          "127.0.0.1",
			"VV_PORT":          pickFreeTCPPort(t),
			"VV_MODELS_DIR":    dir,
			"VV_IDLE_EXIT_TTL": "100ms",
		}
		done := make(chan error, 1)
		go func() {
			done <- runWithDeps(nil, func(k string) string { return env[k] }, nil, &stdout, &stderr, runtimeDeps{
				NewEngine: func(core.Config) (core.Engine, error) { return eng, nil },
				Inspector: catalog.InspectorFunc(func(string) (core.ModelID, string, error) { return core.ModelID{}, "", nil }),
			})
		}()
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("idle_exit_ttl returned error: %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("worker did not exit on VV_IDLE_EXIT_TTL")
		}
		if eng.closed.Load() != 1 {
			t.Fatalf("expected synth.Close() called once, got %d", eng.closed.Load())
		}
	})

	t.Run("watch_stdin_eof", func(t *testing.T) {
		eng := &stubWorkerEngine{}
		var stdout, stderr bytes.Buffer
		pr, pw := io.Pipe()
		ready := make(chan string, 1)
		env := map[string]string{
			"VV_HOST":        "127.0.0.1",
			"VV_PORT":        pickFreeTCPPort(t),
			"VV_MODELS_DIR":  dir,
			"VV_WATCH_STDIN": "true",
		}
		done := make(chan error, 1)
		go func() {
			done <- runWithDeps(nil, func(k string) string { return env[k] }, pr, &stdout, &stderr, runtimeDeps{
				NewEngine: func(core.Config) (core.Engine, error) { return eng, nil },
				OnReady:   func(addr string) { ready <- addr },
			})
		}()
		<-ready
		_ = pw.Close()
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("watch_stdin_eof returned error: %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("worker did not exit on stdin EOF")
		}
		if eng.closed.Load() != 1 {
			t.Fatalf("expected synth.Close() called once, got %d", eng.closed.Load())
		}
	})

	t.Run("unload_exit_when_idle", func(t *testing.T) {
		eng := &stubWorkerEngine{}
		var stdout, stderr bytes.Buffer
		ready := make(chan string, 1)
		env := map[string]string{
			"VV_HOST":                 "127.0.0.1",
			"VV_PORT":                 pickFreeTCPPort(t),
			"VV_MODELS_DIR":           dir,
			"VV_ALLOW_EXIT_ON_UNLOAD": "true",
		}
		done := make(chan error, 1)
		go func() {
			done <- runWithDeps(nil, func(k string) string { return env[k] }, nil, &stdout, &stderr, runtimeDeps{
				NewEngine: func(core.Config) (core.Engine, error) { return eng, nil },
				OnReady:   func(addr string) { ready <- addr },
			})
		}()
		addr := <-ready
		resp, err := http.Post("http://"+addr+"/v1/unload", "application/json", strings.NewReader(`{"all":true,"exit_when_idle":true}`))
		if err != nil {
			t.Fatalf("POST /v1/unload: %v", err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"exiting":true`) {
			t.Fatalf("unexpected unload response: status=%d body=%s", resp.StatusCode, string(body))
		}
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("unload_exit_when_idle returned error: %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("worker did not exit on exit_when_idle")
		}
		if eng.closed.Load() != 1 {
			t.Fatalf("expected synth.Close() called once, got %d", eng.closed.Load())
		}
	})
}

func pickFreeTCPPort(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	_, port, err := net.SplitHostPort(ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	return port
}

func TestWorkerDrainKeepsBgCtxAliveUntilShutdownCompletes(t *testing.T) {
	dir := t.TempDir()
	cacheDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "0.vvm"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	var style1 uint32
	found := false
	for _, e := range catalog.EmbeddedManifest().Entries {
		if e.FileName == "1.vvm" && len(e.Speakers) > 0 && len(e.Speakers[0].Styles) > 0 {
			style1 = e.Speakers[0].Styles[0].ID
			found = true
			break
		}
	}
	if !found {
		t.Fatal("failed to find style ID for 1.vvm in embedded manifest")
	}

	dlStarted := make(chan context.Context, 1)
	dlRelease := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(dlRelease) }) }
	defer release()

	dlSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		dlStarted <- r.Context()
		select {
		case <-dlRelease:
			http.Error(w, "synthetic error", http.StatusInternalServerError)
		case <-r.Context().Done():
		}
	}))
	defer dlSrv.Close()

	eng := &stubWorkerEngine{}
	var stdout, stderr bytes.Buffer
	ready := make(chan string, 1)
	env := map[string]string{
		"VV_HOST":                 "127.0.0.1",
		"VV_PORT":                 pickFreeTCPPort(t),
		"VV_MODELS_DIR":           dir,
		"VV_LAZY_VVM_TIER":        "commercial",
		"VV_LAZY_CACHE_DIR":       cacheDir,
		"VV_VVM_BASE_URL":         dlSrv.URL,
		"VV_ALLOW_EXIT_ON_UNLOAD": "true",
	}

	done := make(chan error, 1)
	go func() {
		done <- runWithDeps(nil, func(k string) string { return env[k] }, nil, &stdout, &stderr, runtimeDeps{
			NewEngine: func(core.Config) (core.Engine, error) { return eng, nil },
			OnReady:   func(addr string) { ready <- addr },
		})
	}()
	addr := <-ready

	prewarmDone := make(chan int, 1)
	go func() {
		resp, err := http.Post("http://"+addr+"/v1/prewarm", "application/json",
			strings.NewReader(fmt.Sprintf(`{"style_ids":[%d]}`, style1)))
		if err != nil {
			prewarmDone <- -1
			return
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		prewarmDone <- resp.StatusCode
	}()

	dlCtx := <-dlStarted

	// Trigger graceful drain while /v1/prewarm's background download is in flight.
	unloadResp, err := http.Post("http://"+addr+"/v1/unload", "application/json", strings.NewReader(`{"all":true,"exit_when_idle":true}`))
	if err != nil {
		t.Fatalf("POST /v1/unload: %v", err)
	}
	uBody, _ := io.ReadAll(unloadResp.Body)
	unloadResp.Body.Close()
	if unloadResp.StatusCode != http.StatusOK || !strings.Contains(string(uBody), `"exiting":true`) {
		t.Fatalf("unexpected unload response: status=%d body=%s", unloadResp.StatusCode, string(uBody))
	}

	// bgCtx must remain alive while srv.Shutdown waits for the in-flight request.
	select {
	case <-dlCtx.Done():
		t.Fatal("bgCtx was canceled before in-flight request drained")
	case <-time.After(100 * time.Millisecond):
	}

	// Worker must still be waiting for the in-flight request rather than returning early.
	select {
	case err := <-done:
		t.Fatalf("worker exited before in-flight request completed: err=%v", err)
	default:
	}

	release()
	if status := <-prewarmDone; status != http.StatusInternalServerError {
		t.Fatalf("prewarm status = %d, want 500 from synthetic download error (not premature cancel)", status)
	}

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("worker returned error: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("worker did not exit after in-flight request completed")
	}

	// After drain completes, bgCtx must be canceled and synth.Close() must have executed.
	select {
	case <-dlCtx.Done():
	case <-time.After(time.Second):
		t.Fatal("expected bgCtx canceled after shutdown completed")
	}
	if eng.closed.Load() != 1 {
		t.Fatalf("expected synth.Close() called once, got %d", eng.closed.Load())
	}
}
