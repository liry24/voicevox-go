//go:build unix

package main

import (
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"sync"
	"syscall"

	"golang.org/x/sys/unix"
)

var umaskMu sync.Mutex

type unixSocketGuard struct {
	path        string
	lockPath    string
	lockFile    *os.File
	createdInfo os.FileInfo
	cleanupOnce sync.Once
	cleanupErr  error
}

// acquireUnixSocketLock creates the socket parent directory if missing and acquires a non-blocking
// exclusive flock on path+".lock" without touching any existing socket file.
func acquireUnixSocketLock(path string) (*unixSocketGuard, error) {
	sockDir := filepath.Dir(path)
	if err := os.MkdirAll(sockDir, 0o700); err != nil {
		return nil, fmt.Errorf("create unix socket dir %q: %w", sockDir, err)
	}

	lockPath := path + ".lock"
	lockFile, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open unix socket lock %q: %w", lockPath, err)
	}

	if err := unix.Flock(int(lockFile.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		_ = lockFile.Close()
		if errors.Is(err, unix.EWOULDBLOCK) || errors.Is(err, unix.EAGAIN) {
			return nil, fmt.Errorf("unix socket %q is already locked by another running instance", path)
		}
		return nil, fmt.Errorf("flock unix socket lock %q: %w", lockPath, err)
	}

	return &unixSocketGuard{
		path:     path,
		lockPath: lockPath,
		lockFile: lockFile,
	}, nil
}

// Listen removes a stale socket file (never non-socket files or symlinks), binds under a
// restrictive umask, applies mode before serving, and records the created socket inode.
func (g *unixSocketGuard) Listen(mode os.FileMode) (net.Listener, error) {
	fi, err := os.Lstat(g.path)
	if err == nil {
		if fi.Mode()&os.ModeSocket == 0 {
			return nil, fmt.Errorf("refusing to remove non-socket path %q (mode=%v)", g.path, fi.Mode())
		}
		if rmErr := os.Remove(g.path); rmErr != nil {
			return nil, fmt.Errorf("remove stale unix socket %q: %w", g.path, rmErr)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("lstat unix socket %q: %w", g.path, err)
	}

	umaskMu.Lock()
	oldMask := syscall.Umask(0o177)
	ln, err := net.Listen("unix", g.path)
	syscall.Umask(oldMask)
	umaskMu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("listen unix socket %q: %w", g.path, err)
	}

	// Prevent net.UnixListener.Close from unconditionally unlinking without inode verification.
	if ul, ok := ln.(*net.UnixListener); ok {
		ul.SetUnlinkOnClose(false)
	}

	if err := os.Chmod(g.path, mode); err != nil {
		_ = ln.Close()
		_ = os.Remove(g.path)
		return nil, fmt.Errorf("chmod unix socket %q to %04o: %w", g.path, mode, err)
	}

	createdInfo, err := os.Lstat(g.path)
	if err != nil {
		_ = ln.Close()
		_ = os.Remove(g.path)
		return nil, fmt.Errorf("lstat created unix socket %q: %w", g.path, err)
	}
	g.createdInfo = createdInfo
	return ln, nil
}

// Cleanup removes the socket only if its inode still matches the socket created by this process,
// then releases the flock and closes the lock file.
func (g *unixSocketGuard) Cleanup() error {
	if g == nil {
		return nil
	}
	g.cleanupOnce.Do(func() {
		var firstErr error
		if g.createdInfo != nil {
			curInfo, err := os.Lstat(g.path)
			if err == nil && os.SameFile(g.createdInfo, curInfo) {
				if rmErr := os.Remove(g.path); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
					firstErr = fmt.Errorf("remove unix socket %q: %w", g.path, rmErr)
				}
			}
		}
		if g.lockFile != nil {
			if err := unix.Flock(int(g.lockFile.Fd()), unix.LOCK_UN); err != nil && firstErr == nil {
				firstErr = fmt.Errorf("unlock unix socket lock %q: %w", g.lockPath, err)
			}
			if err := g.lockFile.Close(); err != nil && firstErr == nil {
				firstErr = fmt.Errorf("close unix socket lock %q: %w", g.lockPath, err)
			}
			g.lockFile = nil
		}
		g.cleanupErr = firstErr
	})
	return g.cleanupErr
}
