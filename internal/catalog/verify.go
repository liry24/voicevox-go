package catalog

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/liry24/voicevox-go/internal/mem"
)

const (
	// VerifyModeMtime skips full SHA-256 rehashing when size, mtime, and sidecar hash match.
	VerifyModeMtime = "mtime"
	// VerifyModeAlways forces full SHA-256 verification on first ResolvePath after startup.
	VerifyModeAlways = "always"
	// DefaultCacheVerifyMode is the default cache verification policy.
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

// ValidateVerifyMode normalizes and validates cache verification mode values.
func ValidateVerifyMode(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", VerifyModeMtime:
		return VerifyModeMtime, nil
	case VerifyModeAlways:
		return VerifyModeAlways, nil
	default:
		return "", fmt.Errorf("invalid cache verify mode %q: must be %q or %q", raw, VerifyModeMtime, VerifyModeAlways)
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
	tmpFile, err := os.CreateTemp(filepath.Dir(vvmPath), sidecarTempPrefix+"*"+sidecarTempSuffix)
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
	_ = mem.DropFilePageCache(f)
	sum := hex.EncodeToString(h.Sum(nil))
	if sum != strings.ToLower(rec.SHA256) {
		return nil, fmt.Errorf("sha256 mismatch: got %s, want %s", sum, strings.ToLower(rec.SHA256))
	}
	return fi, nil
}

func (s *ModelStore) verifyLazyEntry(path string, rec VVMRecord) error {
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
	if verifyErr != nil && !errors.Is(verifyErr, os.ErrNotExist) {
		s.logger.Warn("removing corrupt cached VVM after lazy verification", "file", rec.FileName, "error", verifyErr)
		if rmErr := os.Remove(path); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
			s.logger.Warn("failed to remove corrupt cached VVM", "path", path, "error", rmErr)
		}
	}
	return verifyErr
}
