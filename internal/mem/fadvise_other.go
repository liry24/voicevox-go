//go:build !linux

package mem

import "os"

// DropPageCache is a no-op on non-Linux platforms.
func DropPageCache(string) error {
	return nil
}

// DropFilePageCache is a no-op on non-Linux platforms.
func DropFilePageCache(*os.File) error {
	return nil
}

// FlushAndDropPageCache is a no-op on non-Linux platforms.
func FlushAndDropPageCache(*os.File, int64, int64) error {
	return nil
}
