package mem

import (
	"fmt"
	"runtime/debug"
	"strconv"
	"strings"
)

// Reclaimer manages OS-level memory reclamation and process RSS inspection.
type Reclaimer interface {
	Purge() error
	PurgeAllocator() error
	DropPageCache(path string) error
	CurrentRSSMB() (float64, error)
	Allocator() string
}

// DefaultReclaimer delegates to platform-specific memory reclamation and RSS measurement.
type DefaultReclaimer struct{}

// Purge returns unused native and Go runtime allocator pages to the OS immediately.
func (DefaultReclaimer) Purge() error {
	return Purge()
}

// PurgeAllocator returns unused native allocator pages without running debug.FreeOSMemory().
func (DefaultReclaimer) PurgeAllocator() error {
	return PurgeAllocator()
}

// DropPageCache advises the kernel to drop page cache entries for the given file.
func (DefaultReclaimer) DropPageCache(path string) error {
	return DropPageCache(path)
}

// CurrentRSSMB returns the process resident set size in MiB.
func (DefaultReclaimer) CurrentRSSMB() (float64, error) {
	return CurrentRSSMB()
}

// Allocator reports the active native memory allocator name.
func (DefaultReclaimer) Allocator() string {
	return Allocator()
}

// PurgeAll purges native allocator arenas and prompts the Go runtime to return unused heap spans to the OS.
func PurgeAll() error {
	err := PurgeAllocator()
	debug.FreeOSMemory()
	return err
}

// Purge synchronously purges native allocator arenas and Go runtime heap spans.
func Purge() error {
	return PurgeAll()
}

// parseStatmRSSBytes parses the second field (resident pages) of Linux /proc/self/statm.
func parseStatmRSSBytes(content string, pageSize int) (uint64, error) {
	if pageSize <= 0 {
		return 0, fmt.Errorf("invalid page size: %d", pageSize)
	}
	fields := strings.Fields(content)
	if len(fields) < 2 {
		return 0, fmt.Errorf("unexpected /proc/self/statm format: %q", strings.TrimSpace(content))
	}
	residentPages, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("parse resident pages from /proc/self/statm: %w", err)
	}
	return residentPages * uint64(pageSize), nil
}
