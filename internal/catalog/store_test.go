package catalog

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

func testManifestWithPayloads(payloads map[string][]byte) (*Manifest, map[string]core.ModelID) {
	entries := make([]ManifestEntry, 0, len(payloads))
	ids := make(map[string]core.ModelID, len(payloads))
	var idx byte = 1
	for name, data := range payloads {
		sum := sha256.Sum256(data)
		var id core.ModelID
		id[15] = idx
		idx++
		ids[name] = id
		entries = append(entries, ManifestEntry{
			FileName:          name,
			ModelID:           id.String(),
			SHA256:            hex.EncodeToString(sum[:]),
			SizeBytes:         int64(len(data)),
			CommercialAllowed: true,
			Speakers: []RawCharacterMeta{
				{
					Name:        name,
					SpeakerUUID: "uuid-" + name,
					Version:     "0.17.1",
					Styles:      []RawStyleMeta{{ID: uint32(idx), Name: "Normal", Type: "streaming_talk"}},
				},
			},
		})
	}
	return &Manifest{Version: "test", Entries: entries}, ids
}

func TestModelStoreStartupCleansTempAndCorruptFiles(t *testing.T) {
	modelsDir := t.TempDir()
	cacheDir := t.TempDir()

	data0 := []byte("pinned-model-0")
	data1 := []byte("cached-model-1-valid")
	if err := os.WriteFile(filepath.Join(modelsDir, "0.vvm"), data0, 0o644); err != nil {
		t.Fatal(err)
	}
	manifest, ids := testManifestWithPayloads(map[string][]byte{"0.vvm": data0, "1.vvm": data1, "2.vvm": []byte("cached-model-2")})

	// Leave a stale .part file, a size-mismatched 2.vvm, and a valid 1.vvm in cacheDir.
	stalePart := filepath.Join(cacheDir, ".vvm-12345.part")
	wrongSizeVVM := filepath.Join(cacheDir, "2.vvm")
	validVVM := filepath.Join(cacheDir, "1.vvm")
	if err := os.WriteFile(stalePart, []byte("partial"), 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(wrongSizeVVM, []byte("short"), 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(validVVM, data1, 0o640); err != nil {
		t.Fatal(err)
	}

	cat, err := Build(BuildOptions{ModelsDir: modelsDir, Tier: TierFull, Manifest: manifest})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	store, err := NewModelStore(StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: 1024,
	})
	if err != nil {
		t.Fatalf("NewModelStore: %v", err)
	}

	if _, err := os.Stat(stalePart); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale .part removed, err=%v", err)
	}
	if _, err := os.Stat(wrongSizeVVM); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected size-mismatched 2.vvm removed, err=%v", err)
	}
	if _, err := os.Stat(validVVM); err != nil {
		t.Fatalf("expected valid 1.vvm kept, err=%v", err)
	}
	// Valid cached 1.vvm starts unverified until first ResolvePath.
	if store.cached[ids["1.vvm"]].verified {
		t.Fatal("expected cached 1.vvm to defer SHA-256 verification until first ResolvePath")
	}

	// Pinned 0.vvm resolves immediately; cached 1.vvm verifies lazily on first ResolvePath.
	p0, err := store.ResolvePath(context.Background(), ids["0.vvm"])
	if err != nil || p0 != filepath.Join(modelsDir, "0.vvm") {
		t.Fatalf("ResolvePath(0.vvm) = (%q, %v)", p0, err)
	}
	p1, err := store.ResolvePath(context.Background(), ids["1.vvm"])
	if err != nil || p1 != validVVM {
		t.Fatalf("ResolvePath(1.vvm) = (%q, %v)", p1, err)
	}
	if !store.cached[ids["1.vvm"]].verified {
		t.Fatal("expected cached 1.vvm marked verified after first ResolvePath")
	}
}

func TestModelStoreLazySHA256DetectsSameSizeCorruptionAndRedownloads(t *testing.T) {
	payload := []byte("valid-model-1-payload")
	tampered := []byte("BAD!!-model-1-payload")
	if len(tampered) != len(payload) {
		t.Fatal("tampered payload must have identical byte length")
	}
	manifest, ids := testManifestWithPayloads(map[string][]byte{"1.vvm": payload})

	cacheDir := t.TempDir()
	cachedPath := filepath.Join(cacheDir, "1.vvm")
	if err := os.WriteFile(cachedPath, tampered, 0o640); err != nil {
		t.Fatal(err)
	}

	var downloadCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		downloadCount.Add(1)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	cat, err := Build(BuildOptions{Tier: TierFull, Manifest: manifest})
	if err != nil {
		t.Fatal(err)
	}

	store, err := NewModelStore(StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: 1 << 20,
		BaseURL:       srv.URL,
	})
	if err != nil {
		t.Fatalf("NewModelStore: %v", err)
	}

	// Same-size tampered file survives the fast size-only startup scan.
	if _, err := os.Stat(cachedPath); err != nil {
		t.Fatalf("expected same-size file to survive startup scan, err=%v", err)
	}

	// Concurrent first ResolvePath calls coalesce verification, remove tampered file, and re-download once.
	const callers = 4
	var wg sync.WaitGroup
	errs := make(chan error, callers)
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p, err := store.ResolvePath(context.Background(), ids["1.vvm"])
			if err != nil {
				errs <- err
				return
			}
			got, readErr := os.ReadFile(p)
			if readErr != nil || string(got) != string(payload) {
				errs <- errors.New("resolved file content mismatch after redownload")
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent ResolvePath failed: %v", err)
	}
	if downloadCount.Load() != 1 {
		t.Fatalf("downloadCount = %d, want 1", downloadCount.Load())
	}
	if !store.cached[ids["1.vvm"]].verified {
		t.Fatal("expected re-downloaded 1.vvm to be marked verified")
	}
}

func TestModelStoreCoalescedDownloadSurvivesCallerCancel(t *testing.T) {
	payload := []byte(strings.Repeat("vvm-bytes-", 100))
	manifest, ids := testManifestWithPayloads(map[string][]byte{"1.vvm": payload})

	var reqCount atomic.Int32
	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqCount.Add(1)
		close(started)
		<-release
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	cat, err := Build(BuildOptions{Tier: TierFull, Manifest: manifest})
	if err != nil {
		t.Fatal(err)
	}
	cacheDir := t.TempDir()
	store, err := NewModelStore(StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: 1 << 20,
		BaseURL:       srv.URL,
		WorkerCtx:     context.Background(),
	})
	if err != nil {
		t.Fatal(err)
	}

	ctx1, cancel1 := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel1()
	err1Ch := make(chan error, 1)
	go func() {
		_, err := store.ResolvePath(ctx1, ids["1.vvm"])
		err1Ch <- err
	}()
	<-started

	// Caller 2 joins the same in-flight download.
	res2Ch := make(chan struct {
		path string
		err  error
	}, 1)
	go func() {
		p, err := store.ResolvePath(context.Background(), ids["1.vvm"])
		res2Ch <- struct {
			path string
			err  error
		}{path: p, err: err}
	}()

	// Wait for caller 1 to time out at 50ms, then release the server response.
	if err := <-err1Ch; !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("caller 1 err = %v, want DeadlineExceeded", err)
	}
	close(release)

	res2 := <-res2Ch
	if res2.err != nil {
		t.Fatalf("caller 2 failed after caller 1 canceled: %v", res2.err)
	}
	if got, err := os.ReadFile(res2.path); err != nil || string(got) != string(payload) {
		t.Fatalf("downloaded payload mismatch: len=%d err=%v", len(got), err)
	}
	if reqCount.Load() != 1 {
		t.Fatalf("expected exactly 1 HTTP request, got %d", reqCount.Load())
	}
}

func TestModelStoreWorkerCancelAndSHA256MismatchRemovePart(t *testing.T) {
	payload := []byte("expected-payload-bytes")
	manifest, ids := testManifestWithPayloads(map[string][]byte{"1.vvm": payload, "2.vvm": payload})

	started := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/1.vvm":
			// Return corrupted bytes of matching length.
			_, _ = w.Write([]byte("tampered-payload-bytes"))
		case "/2.vvm":
			started <- struct{}{}
			<-r.Context().Done()
		}
	}))
	defer srv.Close()

	cat, err := Build(BuildOptions{Tier: TierFull, Manifest: manifest})
	if err != nil {
		t.Fatal(err)
	}
	cacheDir := t.TempDir()
	workerCtx, cancelWorker := context.WithCancel(context.Background())
	defer cancelWorker()

	store, err := NewModelStore(StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: 1 << 20,
		BaseURL:       srv.URL,
		WorkerCtx:     workerCtx,
	})
	if err != nil {
		t.Fatal(err)
	}

	// SHA-256 mismatch must fail and leave no .part or final file.
	if _, err := store.ResolvePath(context.Background(), ids["1.vvm"]); err == nil || !strings.Contains(err.Error(), "sha256 mismatch") {
		t.Fatalf("expected sha256 mismatch error, got %v", err)
	}
	assertNoPartFiles(t, cacheDir)

	// Worker shutdown cancels active download and leaves no .part file.
	errCh := make(chan error, 1)
	go func() {
		_, err := store.ResolvePath(context.Background(), ids["2.vvm"])
		errCh <- err
	}()
	<-started
	cancelWorker()
	if err := <-errCh; err == nil {
		t.Fatal("expected error when worker context canceled")
	}
	assertNoPartFiles(t, cacheDir)
}

func TestModelStoreSoftCapAndEvictOnUnload(t *testing.T) {
	p1 := []byte(strings.Repeat("1", 100))
	p2 := []byte(strings.Repeat("2", 100))
	p3 := []byte(strings.Repeat("3", 100))
	manifest, ids := testManifestWithPayloads(map[string][]byte{
		"1.vvm": p1,
		"2.vvm": p2,
		"3.vvm": p3,
	})

	dataByPath := map[string][]byte{
		"/1.vvm": p1,
		"/2.vvm": p2,
		"/3.vvm": p3,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, ok := dataByPath[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(b)
	}))
	defer srv.Close()

	cat, err := Build(BuildOptions{Tier: TierFull, Manifest: manifest})
	if err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	active := map[core.ModelID]bool{}
	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	cacheDir := t.TempDir()

	store, err := NewModelStore(StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: 200, // fits 2 models; 3rd while all active forces soft-cap overshoot
		BaseURL:       srv.URL,
		Clock:         func() time.Time { mu.Lock(); defer mu.Unlock(); return now },
		IsModelActive: func(id core.ModelID) bool { mu.Lock(); defer mu.Unlock(); return active[id] },
	})
	if err != nil {
		t.Fatal(err)
	}

	// Load 1.vvm (t=0), 2.vvm (t=1), 3.vvm (t=2) while all are active.
	for i, name := range []string{"1.vvm", "2.vvm", "3.vvm"} {
		mu.Lock()
		now = now.Add(time.Duration(i+1) * time.Second)
		active[ids[name]] = true
		mu.Unlock()
		if _, err := store.ResolvePath(context.Background(), ids[name]); err != nil {
			t.Fatalf("ResolvePath(%s): %v", name, err)
		}
	}

	stats := store.Stats()
	if stats.CachedFiles != 3 || stats.CachedBytes != 300 {
		t.Fatalf("expected temporary soft-cap overshoot (3 files / 300 bytes), got %+v", stats)
	}

	// Unload oldest model (1.vvm): OnModelUnloaded must immediately evict it back under cap (200 bytes).
	mu.Lock()
	active[ids["1.vvm"]] = false
	mu.Unlock()
	store.OnModelUnloaded(ids["1.vvm"])

	stats = store.Stats()
	if stats.CachedFiles != 2 || stats.CachedBytes != 200 {
		t.Fatalf("expected eviction back to cap (2 files / 200 bytes), got %+v", stats)
	}
	if _, err := os.Stat(filepath.Join(cacheDir, "1.vvm")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected 1.vvm evicted from disk, err=%v", err)
	}
}

func assertNoPartFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".part") {
			t.Fatalf("unexpected leftover temp file: %s", e.Name())
		}
	}
}
