//go:build !unix

package main

import (
	"errors"
	"net"
	"os"
)

type unixSocketGuard struct{}

func acquireUnixSocketLock(string) (*unixSocketGuard, error) {
	return nil, errors.New("VV_UNIX_SOCKET requires a unix platform")
}

func (*unixSocketGuard) Listen(os.FileMode) (net.Listener, error) {
	return nil, errors.New("VV_UNIX_SOCKET requires a unix platform")
}

func (*unixSocketGuard) Cleanup() error {
	return nil
}
