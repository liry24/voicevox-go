//go:build !linux || !cgo

package mem

import "runtime/debug"

// Purge frees Go runtime heap memory to the OS on non-Linux or non-CGO builds.
func Purge() error {
	debug.FreeOSMemory()
	return nil
}
