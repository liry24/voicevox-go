//go:build linux

package mem

import (
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

// DropPageCache issues POSIX_FADV_DONTNEED for the file at path so loaded .vvm files
// do not remain pinned in the container cgroup file cache.
func DropPageCache(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open %s for fadvise: %w", path, err)
	}
	defer f.Close()

	if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED); err != nil {
		return fmt.Errorf("fadvise POSIX_FADV_DONTNEED on %s: %w", path, err)
	}
	return nil
}
