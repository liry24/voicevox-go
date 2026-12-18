//go:build !linux

package mem

// DropPageCache is a no-op on non-Linux platforms.
func DropPageCache(string) error {
	return nil
}
