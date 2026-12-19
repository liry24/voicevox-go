//go:build unix

package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

func shortSockDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "vv-sock-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func TestUnixSocketRefusesRegularFile(t *testing.T) {
	dir := shortSockDir(t)
	sockPath := filepath.Join(dir, "vv.sock")
	if err := os.WriteFile(sockPath, []byte("keep-me"), 0o644); err != nil {
		t.Fatal(err)
	}

	guard, err := acquireUnixSocketLock(sockPath)
	if err != nil {
		t.Fatalf("acquireUnixSocketLock: %v", err)
	}
	defer func() { _ = guard.Cleanup() }()

	if _, err := guard.Listen(0o600); err == nil {
		t.Fatal("expected Listen to refuse regular file at socket path")
	}

	data, err := os.ReadFile(sockPath)
	if err != nil || string(data) != "keep-me" {
		t.Fatalf("regular file was modified or removed: data=%q err=%v", string(data), err)
	}
}

func TestUnixSocketFlockPreventsSecondInstance(t *testing.T) {
	dir := shortSockDir(t)
	sockPath := filepath.Join(dir, "vv.sock")

	g1, err := acquireUnixSocketLock(sockPath)
	if err != nil {
		t.Fatalf("first acquireUnixSocketLock: %v", err)
	}
	ln, err := g1.Listen(0o660)
	if err != nil {
		_ = g1.Cleanup()
		t.Fatalf("first Listen: %v", err)
	}

	fi, err := os.Lstat(sockPath)
	if err != nil {
		_ = ln.Close()
		_ = g1.Cleanup()
		t.Fatalf("lstat socket: %v", err)
	}
	if fi.Mode().Perm() != 0o660 {
		t.Fatalf("socket perm = %04o, want 0660", fi.Mode().Perm())
	}

	// Second process attempt must fail immediately without touching active socket.
	if _, err := acquireUnixSocketLock(sockPath); err == nil {
		t.Fatal("expected second acquireUnixSocketLock to fail while first holds flock")
	}
	if _, err := os.Lstat(sockPath); err != nil {
		t.Fatalf("active socket must remain intact after rejected second startup: %v", err)
	}

	// Cleanup after listener close removes socket.
	_ = ln.Close()
	if err := g1.Cleanup(); err != nil {
		t.Fatalf("Cleanup: %v", err)
	}
	if _, err := os.Lstat(sockPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected socket removed on Cleanup, err=%v", err)
	}
}

func TestUnixSocketReclaimsStaleSocketAndChecksInodeOnCleanup(t *testing.T) {
	dir := shortSockDir(t)
	sockPath := filepath.Join(dir, "vv.sock")

	// Create a stale socket file with no lock held.
	staleLn, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatal(err)
	}
	if ul, ok := staleLn.(*net.UnixListener); ok {
		ul.SetUnlinkOnClose(false)
	}
	_ = staleLn.Close()
	if _, err := os.Lstat(sockPath); err != nil {
		t.Fatalf("expected stale socket to exist: %v", err)
	}

	guard, err := acquireUnixSocketLock(sockPath)
	if err != nil {
		t.Fatalf("acquireUnixSocketLock: %v", err)
	}
	ln, err := guard.Listen(0o600)
	if err != nil {
		_ = guard.Cleanup()
		t.Fatalf("Listen should reclaim stale socket: %v", err)
	}
	_ = ln.Close()

	// Replace socket via rename from a concurrently-created file so the kernel assigns a distinct inode.
	otherPath := filepath.Join(dir, "replacement")
	if err := os.WriteFile(otherPath, []byte("replacement"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(otherPath, sockPath); err != nil {
		t.Fatal(err)
	}
	if err := guard.Cleanup(); err != nil {
		t.Fatalf("Cleanup: %v", err)
	}
	data, err := os.ReadFile(sockPath)
	if err != nil || string(data) != "replacement" {
		t.Fatalf("expected replacement file preserved (inode mismatch), data=%q err=%v", string(data), err)
	}
}

func TestWorkerUnixSocketExitWhenIdleCleansSocket(t *testing.T) {
	dir := shortSockDir(t)
	sockPath := filepath.Join(dir, "worker.sock")
	modelsDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modelsDir, "0.vvm"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	eng := &stubWorkerEngine{}
	var stdout, stderr bytes.Buffer
	ready := make(chan string, 1)
	env := map[string]string{
		"VV_UNIX_SOCKET":      sockPath,
		"VV_UNIX_SOCKET_MODE": "0600",
		"VV_MODELS_DIR":       modelsDir,
	}
	done := make(chan error, 1)
	go func() {
		done <- runWithDeps(nil, func(k string) string { return env[k] }, nil, &stdout, &stderr, runtimeDeps{
			NewEngine: func(core.Config) (core.Engine, error) { return eng, nil },
			OnReady:   func(addr string) { ready <- addr },
		})
	}()
	<-ready

	client := &http.Client{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				var d net.Dialer
				return d.DialContext(ctx, "unix", sockPath)
			},
		},
	}
	defer client.CloseIdleConnections()

	resp, err := client.Post("http://localhost/v1/unload", "application/json", strings.NewReader(`{"all":true,"exit_when_idle":true}`))
	if err != nil {
		t.Fatalf("unix POST /v1/unload: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"exiting":true`) {
		t.Fatalf("unexpected response: status=%d body=%s", resp.StatusCode, string(body))
	}

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("worker returned error: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("unix worker did not exit after exit_when_idle")
	}
	if eng.closed.Load() != 1 {
		t.Fatalf("expected synth.Close() called once, got %d", eng.closed.Load())
	}
	if _, err := os.Lstat(sockPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected unix socket deleted after clean return, err=%v", err)
	}
}
