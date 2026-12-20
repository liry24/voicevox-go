//go:build !linux || !cgo

package mem

import "runtime/debug"

// PurgeAllocator is a no-op on non-Linux or non-CGO builds without a native C allocator purge hook.
func PurgeAllocator() error {
	return nil
}

// PurgeAll frees Go runtime heap memory to the OS on non-Linux or non-CGO builds.
func PurgeAll() error {
	debug.FreeOSMemory()
	return nil
}

// Purge frees Go runtime heap memory to the OS on non-Linux or non-CGO builds.
func Purge() error {
	return PurgeAll()
}

// Allocator reports "go" on non-Linux or non-CGO builds where only the Go runtime allocator is purged.
func Allocator() string {
	return "go"
}
