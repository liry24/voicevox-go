//go:build !linux

package mem

// CurrentRSSMB returns 0 on non-Linux platforms where /proc/self/statm is unavailable.
func CurrentRSSMB() (float64, error) {
	return 0, nil
}
