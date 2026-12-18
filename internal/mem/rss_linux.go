//go:build linux

package mem

import (
	"fmt"
	"os"
)

// CurrentRSSMB reads /proc/self/statm and returns resident set size in MiB.
func CurrentRSSMB() (float64, error) {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, fmt.Errorf("read /proc/self/statm: %w", err)
	}
	rssBytes, err := parseStatmRSSBytes(string(data), os.Getpagesize())
	if err != nil {
		return 0, err
	}
	return float64(rssBytes) / (1024 * 1024), nil
}
