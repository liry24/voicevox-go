//go:build !linux || !cgo

package mem

// PurgeAllocator is a no-op on non-Linux or non-CGO builds without a native C allocator purge hook.
func PurgeAllocator() error {
	return nil
}

// Allocator reports "go" on non-Linux or non-CGO builds where only the Go runtime allocator is purged.
func Allocator() string {
	return "go"
}
