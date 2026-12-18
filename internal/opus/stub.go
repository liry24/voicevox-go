//go:build !linux || !cgo

package opus

// NewEncoder returns ErrUnsupportedPlatform on non-Linux or non-CGO builds.
func NewEncoder(int) (Encoder, error) {
	return nil, ErrUnsupportedPlatform
}
