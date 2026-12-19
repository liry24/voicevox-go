//go:build linux && cgo

package mem

/*
#cgo LDFLAGS: -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <malloc.h>
#include <stddef.h>

typedef int (*vv_mallctl_fn)(const char *, void *, size_t *, void *, size_t);

// vv_purge_allocator synchronously returns unused pages to the OS via jemalloc
// (when LD_PRELOAD=libjemalloc.so.2 is active) or falls back to glibc malloc_trim.
// Returns: 1 = jemalloc arena.4096.purge succeeded, 0 = malloc_trim fallback, <0 = -errno.
static int vv_has_jemalloc(void) {
	return dlsym(RTLD_DEFAULT, "mallctl") != NULL ? 1 : 0;
}

static int vv_purge_allocator(void) {
	vv_mallctl_fn fn = (vv_mallctl_fn)dlsym(RTLD_DEFAULT, "mallctl");
	if (fn != NULL) {
		int rc = fn("arena.4096.purge", NULL, NULL, NULL, 0);
		return (rc == 0) ? 1 : -rc;
	}
	malloc_trim(0);
	return 0;
}
*/
import "C"

import (
	"fmt"
	"runtime/debug"
)

// Purge synchronously purges jemalloc dirty pages (arena.4096.purge) or falls back to malloc_trim(0),
// then prompts the Go runtime to return unused heap spans to the OS.
func Purge() error {
	rc := int(C.vv_purge_allocator())
	debug.FreeOSMemory()
	if rc < 0 {
		return fmt.Errorf("jemalloc mallctl arena.4096.purge failed with errno %d", -rc)
	}
	return nil
}

// Allocator reports "jemalloc" when libjemalloc's mallctl symbol is loaded (e.g. via LD_PRELOAD),
// or "glibc" when falling back to glibc malloc_trim.
func Allocator() string {
	if C.vv_has_jemalloc() != 0 {
		return "jemalloc"
	}
	return "glibc"
}
