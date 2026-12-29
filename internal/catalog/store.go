package catalog

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/version"
)

const (
	// DefaultVVMBaseURL is the default release download base URL for voicevox_vvm.
	DefaultVVMBaseURL = "https://github.com/VOICEVOX/voicevox_vvm/releases/download/" + version.CoreVersion
	// DefaultLazyCacheDir is the default directory for lazily downloaded .vvm files.
	DefaultLazyCacheDir = "/var/cache/voicevox/models"
	// DefaultLazyCacheMaxMB is the default disk cache target cap in MiB.
	DefaultLazyCacheMaxMB = 512
	// DefaultDownloadTimeout bounds a single independent VVM download attempt.
	DefaultDownloadTimeout = 60 * time.Second
	// DefaultMaxDownloadBytes caps a single downloaded .vvm file size (256 MiB).
	DefaultMaxDownloadBytes = int64(256 << 20)
)

// StoreConfig configures ModelStore local path resolution, lazy downloading, and LRU disk caching.
type StoreConfig struct {
	Catalog          *Catalog
	CacheDir         string
	MaxCacheBytes    int64
	BaseURL          string
	DownloadTimeout  time.Duration
	MaxDownloadBytes int64
	VerifyMode       string
	WorkerCtx        context.Context
	HTTPClient       *http.Client
	Clock            func() time.Time
	IsModelActive    func(core.ModelID) bool
	Logger           *slog.Logger
}

// StoreStats reports a point-in-time snapshot of ModelStore disk cache usage.
type StoreStats struct {
	CachedFiles   int
	CachedBytes   int64
	ReservedBytes int64
	MaxCacheBytes int64
}

type cachedEntry struct {
	id         core.ModelID
	fileName   string
	path       string
	sizeBytes  int64
	lastUsedAt time.Time
	verified   bool
}

// ModelStore resolves VVM model IDs to local file paths, downloading missing manifest models
// into an LRU-managed disk cache with SHA-256 verification and caller-independent contexts.
type ModelStore struct {
	catalog          *Catalog
	cacheDir         string
	maxCacheBytes    int64
	baseURL          string
	downloadTimeout  time.Duration
	maxDownloadBytes int64
	verifyMode       string
	fullVerifyCalls  atomic.Int64
	workerCtx        context.Context
	httpClient       *http.Client
	now              func() time.Time
	logger           *slog.Logger

	mu            sync.Mutex
	pinned        map[core.ModelID]string
	cached        map[core.ModelID]*cachedEntry
	verifying     map[core.ModelID]chan struct{}
	inFlight      map[core.ModelID]*downloadJob
	cachedBytes   int64
	reservedBytes int64
	isModelActive func(core.ModelID) bool
}

// NewModelStore constructs a ModelStore, registers local pinned files, cleans stale temp files,
// and validates existing cached .vvm archives when CacheDir is enabled.
func NewModelStore(cfg StoreConfig) (*ModelStore, error) {
	if cfg.Catalog == nil {
		return nil, errors.New("ModelStore requires a non-nil Catalog")
	}
	verifyMode, err := ValidateVerifyMode(cfg.VerifyMode)
	if err != nil {
		return nil, err
	}
	workerCtx := cfg.WorkerCtx
	if workerCtx == nil {
		workerCtx = context.Background()
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{}
	}
	clock := cfg.Clock
	if clock == nil {
		clock = time.Now
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}

	s := &ModelStore{
		catalog:          cfg.Catalog,
		cacheDir:         strings.TrimSpace(cfg.CacheDir),
		maxCacheBytes:    cfg.MaxCacheBytes,
		baseURL:          cmp.Or(strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/"), DefaultVVMBaseURL),
		downloadTimeout:  cmp.Or(max(0, cfg.DownloadTimeout), DefaultDownloadTimeout),
		maxDownloadBytes: cmp.Or(max(0, cfg.MaxDownloadBytes), DefaultMaxDownloadBytes),
		verifyMode:       verifyMode,
		workerCtx:        workerCtx,
		httpClient:       httpClient,
		now:              clock,
		logger:           logger,
		pinned:           make(map[core.ModelID]string),
		cached:           make(map[core.ModelID]*cachedEntry),
		verifying:        make(map[core.ModelID]chan struct{}),
		inFlight:         make(map[core.ModelID]*downloadJob),
		isModelActive:    cfg.IsModelActive,
	}

	byCacheName := make(map[string]VVMRecord)
	for _, rec := range cfg.Catalog.VVMs() {
		if rec.LocalPinned && rec.FilePath != "" {
			s.pinned[rec.ModelID] = rec.FilePath
			continue
		}
		byCacheName[rec.FileName] = rec
	}

	if s.cacheDir != "" {
		if err := os.MkdirAll(s.cacheDir, 0o750); err != nil {
			return nil, fmt.Errorf("create lazy VVM cache dir %q: %w", s.cacheDir, err)
		}
		if err := s.scanCacheDir(byCacheName); err != nil {
			return nil, err
		}
		s.mu.Lock()
		s.evictOverCapLocked(nil)
		s.mu.Unlock()
	}

	return s, nil
}

func (s *ModelStore) scanCacheDir(byCacheName map[string]VVMRecord) error {
	entries, err := os.ReadDir(s.cacheDir)
	if err != nil {
		return fmt.Errorf("read lazy VVM cache dir %q: %w", s.cacheDir, err)
	}

	pinnedPaths := make(map[string]struct{}, len(s.pinned))
	pinnedInfos := make([]os.FileInfo, 0, len(s.pinned))
	for _, pinnedPath := range s.pinned {
		cleanPinned := filepath.Clean(pinnedPath)
		pinnedPaths[cleanPinned] = struct{}{}
		if fi, statErr := os.Stat(cleanPinned); statErr == nil {
			pinnedInfos = append(pinnedInfos, fi)
		}
	}
	isPinnedVVM := func(vvmPath string) bool {
		cleanPath := filepath.Clean(vvmPath)
		if _, ok := pinnedPaths[cleanPath]; ok {
			return true
		}
		if len(pinnedInfos) == 0 {
			return false
		}
		fi, statErr := os.Stat(cleanPath)
		if statErr != nil {
			return false
		}
		for _, pfi := range pinnedInfos {
			if os.SameFile(fi, pfi) {
				return true
			}
		}
		return false
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		fullPath := filepath.Join(s.cacheDir, name)

		if (strings.HasPrefix(name, ".vvm-") && strings.HasSuffix(name, ".part")) ||
			(strings.HasPrefix(name, sidecarTempPrefix) && strings.HasSuffix(name, sidecarTempSuffix)) {
			if err := os.Remove(fullPath); err != nil && !errors.Is(err, os.ErrNotExist) {
				s.logger.Warn("failed to remove stale VVM temp file", "path", fullPath, "error", err)
			}
			continue
		}

		if strings.HasSuffix(name, sidecarSuffix) {
			vvmName := strings.TrimSuffix(name, sidecarSuffix)
			if strings.EqualFold(filepath.Ext(vvmName), ".vvm") {
				if _, ok := byCacheName[vvmName]; !ok && !isPinnedVVM(filepath.Join(s.cacheDir, vvmName)) {
					if rmErr := os.Remove(fullPath); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
						s.logger.Warn("failed to remove orphaned VVM sidecar", "path", fullPath, "error", rmErr)
					}
				}
			}
			continue
		}

		if !strings.EqualFold(filepath.Ext(name), ".vvm") {
			continue
		}
		rec, ok := byCacheName[name]
		if !ok {
			if isPinnedVVM(fullPath) {
				continue
			}
			s.logger.Info("removing orphaned cached VVM outside active lazy catalog", "file", name)
			if rmErr := os.Remove(fullPath); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
				s.logger.Warn("failed to remove orphaned cached VVM", "path", fullPath, "error", rmErr)
			}
			removeSidecar(fullPath)
			continue
		}
		fi, err := entry.Info()
		if err != nil {
			s.logger.Warn("failed to stat cached VVM", "path", fullPath, "error", err)
			continue
		}
		// Only check file size and optional sidecar metadata at startup so cold-disk SHA-256 reads
		// never delay Listen. Full SHA-256 verification runs lazily on first ResolvePath when needed.
		if rec.SizeBytes > 0 && fi.Size() != rec.SizeBytes {
			s.logger.Warn("removing size-mismatched cached VVM", "file", name, "actual_bytes", fi.Size(), "expected_bytes", rec.SizeBytes)
			if rmErr := os.Remove(fullPath); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
				s.logger.Warn("failed to remove size-mismatched cached VVM", "path", fullPath, "error", rmErr)
			}
			removeSidecar(fullPath)
			continue
		}

		verified := rec.SHA256 == "" || (s.verifyMode == VerifyModeMtime && checkVerifiedSidecar(fullPath, fi, rec))
		s.cached[rec.ModelID] = &cachedEntry{
			id:         rec.ModelID,
			fileName:   rec.FileName,
			path:       fullPath,
			sizeBytes:  fi.Size(),
			lastUsedAt: fi.ModTime(),
			verified:   verified,
		}
		s.cachedBytes += fi.Size()
	}
	return nil
}

// SetActiveChecker installs the callback used to avoid evicting models currently active in the pool.
func (s *ModelStore) SetActiveChecker(fn func(core.ModelID) bool) {
	s.mu.Lock()
	s.isModelActive = fn
	s.mu.Unlock()
}

// ResolvePath returns a verified local file path for model id, downloading it lazily if needed.
// Downloads run on WorkerCtx rather than ctx so a single caller's cancellation never aborts shared fetches.
func (s *ModelStore) ResolvePath(ctx context.Context, id core.ModelID) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	for {
		s.mu.Lock()
		if p, ok := s.pinned[id]; ok {
			s.mu.Unlock()
			return p, nil
		}
		if e, ok := s.cached[id]; ok {
			if e.verified {
				e.lastUsedAt = s.now()
				path := e.path
				s.mu.Unlock()
				if _, err := os.Stat(path); err == nil {
					return path, nil
				}
				// Cached file disappeared externally; purge metadata and retry via download.
				removeSidecar(path)
				s.mu.Lock()
				s.removeCachedEntryLocked(id, path)
				s.mu.Unlock()
				continue
			}

			if waitCh, busy := s.verifying[id]; busy {
				s.mu.Unlock()
				select {
				case <-waitCh:
					continue
				case <-ctx.Done():
					return "", ctx.Err()
				}
			}

			waitCh := make(chan struct{})
			s.verifying[id] = waitCh
			path := e.path
			rec, _ := s.catalog.LookupModel(id)
			s.mu.Unlock()

			verifyErr := s.verifyLazyEntry(path, rec)

			s.mu.Lock()
			delete(s.verifying, id)
			if verifyErr == nil {
				if cur, still := s.cached[id]; still && cur.path == path {
					cur.verified = true
					cur.lastUsedAt = s.now()
				}
				close(waitCh)
				s.mu.Unlock()
				return path, nil
			}
			removeSidecar(path)
			s.removeCachedEntryLocked(id, path)
			close(waitCh)
			s.mu.Unlock()
			continue
		}

		rec, ok := s.catalog.LookupModel(id)
		if !ok {
			s.mu.Unlock()
			return "", fmt.Errorf("%w: %s", core.ErrModelNotFound, id.String())
		}
		if s.cacheDir == "" {
			s.mu.Unlock()
			return "", fmt.Errorf("lazy VVM fetching disabled; model %s (%s) is not available locally", rec.FileName, id.String())
		}

		job, exists := s.inFlight[id]
		if !exists {
			if !isSafeFileName(rec.FileName) {
				s.mu.Unlock()
				return "", fmt.Errorf("unsafe VVM filename %q", rec.FileName)
			}
			reserve := cmp.Or(max(0, rec.SizeBytes), s.maxDownloadBytes)
			job = &downloadJob{done: make(chan struct{})}
			s.reservedBytes += reserve
			s.inFlight[id] = job
			s.evictOverCapLocked(nil)
			go s.runDownload(rec, reserve, job)
		}
		s.mu.Unlock()

		select {
		case <-job.done:
			if job.err != nil {
				return "", job.err
			}
			s.mu.Lock()
			if e, ok := s.cached[id]; ok {
				e.lastUsedAt = s.now()
			}
			s.mu.Unlock()
			return job.path, nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
}

func (s *ModelStore) removeCachedEntryLocked(id core.ModelID, expectedPath string) {
	if cur, still := s.cached[id]; still && cur.path == expectedPath {
		s.cachedBytes = max(0, s.cachedBytes-cur.sizeBytes)
		delete(s.cached, id)
	}
}

// OnModelUnloaded triggers deferred LRU eviction after a model leaves active pool slots.
func (s *ModelStore) OnModelUnloaded(_ core.ModelID) {
	s.mu.Lock()
	s.evictOverCapLocked(nil)
	s.mu.Unlock()
}

// Stats returns a snapshot of current cache occupancy and reservation bytes.
func (s *ModelStore) Stats() StoreStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return StoreStats{
		CachedFiles:   len(s.cached),
		CachedBytes:   s.cachedBytes,
		ReservedBytes: s.reservedBytes,
		MaxCacheBytes: s.maxCacheBytes,
	}
}

func (s *ModelStore) evictOverCapLocked(keepID *core.ModelID) {
	if s.maxCacheBytes <= 0 || s.cachedBytes+s.reservedBytes <= s.maxCacheBytes {
		return
	}

	candidates := make([]*cachedEntry, 0, len(s.cached))
	for id, e := range s.cached {
		if keepID != nil && id == *keepID {
			continue
		}
		if _, downloading := s.inFlight[id]; downloading {
			continue
		}
		if _, verifying := s.verifying[id]; verifying {
			continue
		}
		if s.isModelActive != nil && s.isModelActive(id) {
			continue
		}
		candidates = append(candidates, e)
	}

	slices.SortFunc(candidates, func(a, b *cachedEntry) int {
		if c := a.lastUsedAt.Compare(b.lastUsedAt); c != 0 {
			return c
		}
		return bytes.Compare(a.id[:], b.id[:])
	})

	for _, e := range candidates {
		if s.cachedBytes+s.reservedBytes <= s.maxCacheBytes {
			break
		}
		if err := os.Remove(e.path); err != nil && !errors.Is(err, os.ErrNotExist) {
			s.logger.Warn("failed to evict cached VVM", "file", e.fileName, "error", err)
			continue
		}
		removeSidecar(e.path)
		s.cachedBytes = max(0, s.cachedBytes-e.sizeBytes)
		delete(s.cached, e.id)
		s.logger.Info("evicted cached VVM", "file", e.fileName, "freed_bytes", e.sizeBytes)
	}

	if s.cachedBytes+s.reservedBytes > s.maxCacheBytes {
		s.logger.Warn("lazy VVM cache temporarily exceeds soft cap; all cached models are active",
			"cached_bytes", s.cachedBytes,
			"reserved_bytes", s.reservedBytes,
			"max_cache_bytes", s.maxCacheBytes,
		)
	}
}
