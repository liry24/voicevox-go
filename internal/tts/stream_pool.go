package tts

import "sync"

const (
	streamPCMBufInitialCap = 64 * 1024
	streamPCMBufMaxCap     = 512 * 1024
)

var streamPCMBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 0, streamPCMBufInitialCap)
		return &b
	},
}

func getStreamPCMBuf(n int) *[]byte {
	if n <= 0 {
		return nil
	}
	if n > streamPCMBufMaxCap {
		b := make([]byte, n)
		return &b
	}
	bp := streamPCMBufPool.Get().(*[]byte)
	b := *bp
	if cap(b) < n {
		b = make([]byte, n)
	} else {
		b = b[:n]
	}
	*bp = b
	return bp
}

func putStreamPCMBuf(bp *[]byte) {
	putStreamPCMBufTo(&streamPCMBufPool, bp)
}

func putStreamPCMBufTo(pool *sync.Pool, bp *[]byte) bool {
	if bp == nil || cap(*bp) > streamPCMBufMaxCap {
		return false
	}
	*bp = (*bp)[:0]
	pool.Put(bp)
	return true
}
