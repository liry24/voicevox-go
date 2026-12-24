package catalog

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/liry24/voicevox-go/internal/mem"
)

const downloadEvictWindowBytes int64 = 8 * 1024 * 1024 // flush+evict every 8 MiB to cap cgroup page-cache spikes

type downloadJob struct {
	done chan struct{}
	path string
	err  error
}

func (s *ModelStore) runDownload(rec VVMRecord, reserve int64, job *downloadJob) {
	path, err := s.downloadAndVerify(rec)

	s.mu.Lock()
	s.reservedBytes = max(0, s.reservedBytes-reserve)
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
	written, err := copyAndEvictPageCache(tmpFile, hasher, limited, downloadEvictWindowBytes)
	if err != nil {
		return "", fmt.Errorf("write temp file for %s: %w", rec.FileName, err)
	}
	if written > s.maxDownloadBytes {
		return "", fmt.Errorf("download %s exceeds maximum size of %d bytes", rec.FileName, s.maxDownloadBytes)
	}
	if rec.SizeBytes > 0 && written != rec.SizeBytes {
		return "", fmt.Errorf("download %s size mismatch: got %d, want %d", rec.FileName, written, rec.SizeBytes)
	}

	// Ensure all remaining dirty bytes are flushed to backing storage and evicted from
	// Linux page cache before closing/renaming so subsequent LoadVoiceModel / DropPageCache
	// never leaves ~60 MiB of downloaded VVM pages stuck in cgroup memory.current.
	_ = mem.FlushAndDropPageCache(tmpFile, 0, 0)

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

func copyAndEvictPageCache(dst *os.File, hasher io.Writer, src io.Reader, windowBytes int64) (int64, error) {
	buf := make([]byte, 64*1024)
	var (
		total        int64
		flushedUntil int64
	)
	for {
		nr, rErr := src.Read(buf)
		if nr > 0 {
			chunk := buf[:nr]
			if _, wErr := dst.Write(chunk); wErr != nil {
				return total, wErr
			}
			_, _ = hasher.Write(chunk)
			total += int64(nr)
			if windowBytes > 0 && total-flushedUntil >= windowBytes {
				_ = mem.FlushAndDropPageCache(dst, flushedUntil, total-flushedUntil)
				flushedUntil = total
			}
		}
		if rErr != nil {
			if rErr == io.EOF {
				return total, nil
			}
			return total, rErr
		}
	}
}
