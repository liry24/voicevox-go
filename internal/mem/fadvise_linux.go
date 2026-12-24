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

	return DropFilePageCache(f)
}

// DropFilePageCache issues POSIX_FADV_DONTNEED on an already-open file descriptor.
func DropFilePageCache(f *os.File) error {
	if f == nil {
		return nil
	}
	if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED); err != nil {
		return fmt.Errorf("fadvise POSIX_FADV_DONTNEED on %s: %w", f.Name(), err)
	}
	return nil
}

// FlushAndDropPageCache flushes dirty pages via fdatasync before calling POSIX_FADV_DONTNEED.
// On Linux OverlayFS (container rootfs), sync_file_range is a silent no-op and FADV_DONTNEED
// ignores dirty pages, so fdatasync is required to ensure freshly written bytes are evicted
// from cgroup memory.current immediately.
func FlushAndDropPageCache(f *os.File, offset, length int64) error {
	if f == nil {
		return nil
	}
	fd := int(f.Fd())
	if err := unix.Fdatasync(fd); err != nil {
		return fmt.Errorf("fdatasync %s: %w", f.Name(), err)
	}
	if err := unix.Fadvise(fd, offset, length, unix.FADV_DONTNEED); err != nil {
		return fmt.Errorf("fadvise POSIX_FADV_DONTNEED on %s: %w", f.Name(), err)
	}
	return nil
}
