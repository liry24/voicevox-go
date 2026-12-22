package tts

import "testing"

func TestStreamPCMBufPoolBounds(t *testing.T) {
	// Oversized buffer is dropped instead of pooled.
	oversized := make([]byte, streamPCMBufMaxCap+1024)
	putStreamPCMBuf(&oversized)
	bp := getStreamPCMBuf(128)
	if cap(*bp) > streamPCMBufMaxCap {
		t.Fatalf("expected oversized buffer dropped from pool, got cap=%d", cap(*bp))
	}
	putStreamPCMBuf(bp)
}
