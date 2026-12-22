package catalog

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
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
	// VerifyModeMtime skips full SHA-256 rehashing when size, mtime, and sidecar hash match.
	VerifyModeMtime = "mtime"
	// VerifyModeAlways forces full SHA-256 verification on first ResolvePath after startup.
	VerifyModeAlways = "always"
	// DefaultCacheVerifyMode is the default VV_CACHE_VERIFY_MODE policy.
	DefaultCacheVerifyMode = VerifyModeMtime

	sidecarSuffix      = ".verified"
	sidecarTempPrefix  = ".vvm-verified-"
	sidecarTempSuffix  = ".tmp"
	maxSidecarFileSize = 4096
)

var sha256BufPool = sync.Pool{
	New: func() any {
		buf := make([]byte, 1<<20) // 1 MiB
		return &buf
	},
}

type verifiedSidecar struct {
	Size          int64  `json:"size"`
	MtimeUnixNano int64  `json:"mtime_unix_nano"`
	SHA256        string `json:"sha256"`
}

// ValidateVerifyMode normalizes and validates VV_CACHE_VERIFY_MODE values.
func ValidateVerifyMode(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", VerifyModeMtime:
		return VerifyModeMtime, nil
	case VerifyModeAlways:
		return VerifyModeAlways, nil
	default:
		return "", fmt.Errorf("invalid VV_CACHE_VERIFY_MODE %q: must be %q or %q", raw, VerifyModeMtime, VerifyModeAlways)
	}
}

func verifiedSidecarPath(vvmPath string) string {
	return vvmPath + sidecarSuffix
}

func removeSidecar(vvmPath string) {
	_ = os.Remove(verifiedSidecarPath(vvmPath))
}

func writeVerifiedSidecar(vvmPath string, fi os.FileInfo, sha256Hex string) error {
	payload, err := json.Marshal(verifiedSidecar{
		Size:          fi.Size(),
		MtimeUnixNano: fi.ModTime().UnixNano(),
		SHA256:        strings.ToLower(sha256Hex),
	})
	if err != nil {
		return err
	}
	dir := filepath.Dir(vvmPath)
	tmpFile, err := os.CreateTemp(dir, sidecarTempPrefix+"*"+sidecarTempSuffix)
	if err != nil {
		return err
	}
	tmpPath := tmpFile.Name()
	committed := false
	defer func() {
		if tmpFile != nil {
			_ = tmpFile.Close()
		}
		if !committed {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmpFile.Write(payload); err != nil {
		return err
	}
	if err := tmpFile.Close(); err != nil {
		tmpFile = nil
		return err
	}
	tmpFile = nil
	if err := os.Chmod(tmpPath, 0o640); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, verifiedSidecarPath(vvmPath)); err != nil {
		return err
	}
	committed = true
	return nil
}

func checkVerifiedSidecar(vvmPath string, fi os.FileInfo, rec VVMRecord) bool {
	if fi == nil || !fi.Mode().IsRegular() {
		return false
	}
	if rec.SizeBytes > 0 && fi.Size() != rec.SizeBytes {
		return false
	}
	if rec.SHA256 == "" {
		return true
	}
	f, err := os.Open(verifiedSidecarPath(vvmPath))
	if err != nil {
		return false
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxSidecarFileSize+1))
	if err != nil || len(data) == 0 || len(data) > maxSidecarFileSize {
		return false
	}
	var sc verifiedSidecar
	if err := json.Unmarshal(data, &sc); err != nil {
		return false
	}
	return sc.Size == fi.Size() &&
		sc.MtimeUnixNano == fi.ModTime().UnixNano() &&
		strings.ToLower(sc.SHA256) == strings.ToLower(rec.SHA256)
}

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

type downloadJob struct {
	done chan struct{}
	path string
	err  error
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
	baseURL := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if baseURL == "" {
		baseURL = DefaultVVMBaseURL
	}
	downloadTimeout := cfg.DownloadTimeout
	if downloadTimeout <= 0 {
		downloadTimeout = DefaultDownloadTimeout
	}
	maxDownloadBytes := cfg.MaxDownloadBytes
	if maxDownloadBytes <= 0 {
		maxDownloadBytes = DefaultMaxDownloadBytes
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
		baseURL:          baseURL,
		downloadTimeout:  downloadTimeout,
		maxDownloadBytes: maxDownloadBytes,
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

		if !strings.EqualFold(filepath.Ext(name), ".vvm") {
			continue
		}
		rec, ok := byCacheName[name]
		if !ok {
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

func verifyCachedFileOnDisk(path string, rec VVMRecord) (os.FileInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("cached VVM %q is not a regular file", path)
	}
	if rec.SizeBytes > 0 && fi.Size() != rec.SizeBytes {
		return nil, fmt.Errorf("size mismatch: got %d, want %d", fi.Size(), rec.SizeBytes)
	}
	if rec.SHA256 == "" {
		return fi, nil
	}

	bufPtr := sha256BufPool.Get().(*[]byte)
	defer sha256BufPool.Put(bufPtr)

	h := sha256.New()
	if _, err := io.CopyBuffer(h, f, *bufPtr); err != nil {
		return nil, err
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if sum != strings.ToLower(rec.SHA256) {
		return nil, fmt.Errorf("sha256 mismatch: got %s, want %s", sum, strings.ToLower(rec.SHA256))
	}
	return fi, nil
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
				if cur, still := s.cached[id]; still && cur.path == path {
					s.cachedBytes -= cur.sizeBytes
					if s.cachedBytes < 0 {
						s.cachedBytes = 0
					}
					delete(s.cached, id)
				}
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

			var (
				verifiedFI os.FileInfo
				verifyErr  error
			)
			if s.verifyMode == VerifyModeMtime {
				if fi, statErr := os.Stat(path); statErr == nil && checkVerifiedSidecar(path, fi, rec) {
					verifiedFI = fi
				}
			}
			if verifiedFI == nil {
				s.fullVerifyCalls.Add(1)
				verifiedFI, verifyErr = verifyCachedFileOnDisk(path, rec)
				if verifyErr == nil && rec.SHA256 != "" {
					if scErr := writeVerifiedSidecar(path, verifiedFI, rec.SHA256); scErr != nil {
						s.logger.Warn("failed to write VVM verification sidecar", "file", rec.FileName, "error", scErr)
					}
				}
			}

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
			if !errors.Is(verifyErr, os.ErrNotExist) {
				s.logger.Warn("removing corrupt cached VVM after lazy verification", "file", rec.FileName, "error", verifyErr)
				if rmErr := os.Remove(path); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
					s.logger.Warn("failed to remove corrupt cached VVM", "path", path, "error", rmErr)
				}
			}
			removeSidecar(path)
			if cur, still := s.cached[id]; still && cur.path == path {
				s.cachedBytes -= cur.sizeBytes
				if s.cachedBytes < 0 {
					s.cachedBytes = 0
				}
				delete(s.cached, id)
			}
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
			reserve := rec.SizeBytes
			if reserve <= 0 {
				reserve = s.maxDownloadBytes
			}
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

func (s *ModelStore) runDownload(rec VVMRecord, reserve int64, job *downloadJob) {
	path, err := s.downloadAndVerify(rec)

	s.mu.Lock()
	s.reservedBytes -= reserve
	if s.reservedBytes < 0 {
		s.reservedBytes = 0
	}
	delete(s.inFlight, rec.ModelID)

	if err != nil {
		job.err = err
		s.mu.Unlock()
		close(job.done)
		return
	}

	fi, statErr := os.Stat(path)
	if statErr != nil {
		job.err = fmt.Errorf("stat downloaded VVM %s: %w", path, statErr)
		s.mu.Unlock()
		close(job.done)
		return
	}
	if prev, ok := s.cached[rec.ModelID]; ok {
		s.cachedBytes -= prev.sizeBytes
	}
	s.cached[rec.ModelID] = &cachedEntry{
		id:         rec.ModelID,
		fileName:   rec.FileName,
		path:       path,
		sizeBytes:  fi.Size(),
		lastUsedAt: s.now(),
		verified:   true,
	}
	s.cachedBytes += fi.Size()
	keep := rec.ModelID
	s.evictOverCapLocked(&keep)
	job.path = path
	s.mu.Unlock()
	close(job.done)
}

func (s *ModelStore) downloadAndVerify(rec VVMRecord) (string, error) {
	if !isSafeFileName(rec.FileName) {
		return "", fmt.Errorf("unsafe VVM filename %q", rec.FileName)
	}
	downloadURL := s.baseURL + "/" + rec.FileName
	downloadCtx, cancel := context.WithTimeout(s.workerCtx, s.downloadTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(downloadCtx, http.MethodGet, downloadURL, nil)
	if err != nil {
		return "", fmt.Errorf("build request for %s: %w", rec.FileName, err)
	}

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("download %s: %w", rec.FileName, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download %s: unexpected HTTP status %d", rec.FileName, resp.StatusCode)
	}

	tmpFile, err := os.CreateTemp(s.cacheDir, ".vvm-*.part")
	if err != nil {
		return "", fmt.Errorf("create temp file for %s: %w", rec.FileName, err)
	}
	tmpPath := tmpFile.Name()
	committed := false
	defer func() {
		if tmpFile != nil {
			_ = tmpFile.Close()
		}
		if !committed {
			_ = os.Remove(tmpPath)
		}
	}()

	hasher := sha256.New()
	limited := io.LimitReader(resp.Body, s.maxDownloadBytes+1)
	written, err := io.Copy(io.MultiWriter(tmpFile, hasher), limited)
	if err != nil {
		return "", fmt.Errorf("write temp file for %s: %w", rec.FileName, err)
	}
	if written > s.maxDownloadBytes {
		return "", fmt.Errorf("download %s exceeds maximum size of %d bytes", rec.FileName, s.maxDownloadBytes)
	}
	if rec.SizeBytes > 0 && written != rec.SizeBytes {
		return "", fmt.Errorf("download %s size mismatch: got %d, want %d", rec.FileName, written, rec.SizeBytes)
	}

	if err := tmpFile.Close(); err != nil {
		tmpFile = nil
		return "", fmt.Errorf("close temp file for %s: %w", rec.FileName, err)
	}
	tmpFile = nil

	sum := hex.EncodeToString(hasher.Sum(nil))
	if rec.SHA256 != "" && sum != strings.ToLower(rec.SHA256) {
		return "", fmt.Errorf("download %s sha256 mismatch: got %s, want %s", rec.FileName, sum, strings.ToLower(rec.SHA256))
	}

	if err := os.Chmod(tmpPath, 0o640); err != nil {
		return "", fmt.Errorf("chmod temp file for %s: %w", rec.FileName, err)
	}

	finalPath := filepath.Join(s.cacheDir, rec.FileName)
	if err := os.Rename(tmpPath, finalPath); err != nil {
		return "", fmt.Errorf("commit VVM %s: %w", rec.FileName, err)
	}
	committed = true
	if fi, statErr := os.Stat(finalPath); statErr == nil {
		if scErr := writeVerifiedSidecar(finalPath, fi, sum); scErr != nil {
			s.logger.Warn("failed to write VVM verification sidecar", "file", rec.FileName, "error", scErr)
		}
	} else {
		s.logger.Warn("failed to stat downloaded VVM for sidecar", "file", rec.FileName, "error", statErr)
	}
	s.logger.Info("downloaded lazy VVM", "file", rec.FileName, "size_bytes", written, "sha256", sum)
	return finalPath, nil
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

	sort.Slice(candidates, func(i, j int) bool {
		if !candidates[i].lastUsedAt.Equal(candidates[j].lastUsedAt) {
			return candidates[i].lastUsedAt.Before(candidates[j].lastUsedAt)
		}
		return candidates[i].id.String() < candidates[j].id.String()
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
		s.cachedBytes -= e.sizeBytes
		if s.cachedBytes < 0 {
			s.cachedBytes = 0
		}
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
