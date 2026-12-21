//go:build linux && cgo

package opus

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

func countLE32Frames(t *testing.T, stream []byte) int {
	t.Helper()
	offset := 0
	frames := 0
	for offset < len(stream) {
		if offset+4 > len(stream) {
			t.Fatalf("truncated length prefix at offset %d", offset)
		}
		pktLen := int(binary.LittleEndian.Uint32(stream[offset : offset+4]))
		offset += 4
		if pktLen <= 0 || pktLen > MaxPacketBytes || offset+pktLen > len(stream) {
			t.Fatalf("invalid packet len %d at offset %d (total %d)", pktLen, offset, len(stream))
		}
		offset += pktLen
		frames++
	}
	return frames
}

func TestCGOEncoderVoiceTuningAndMultiBatch(t *testing.T) {
	encIface, err := NewEncoder(0)
	if err != nil {
		t.Fatalf("NewEncoder(0): %v", err)
	}
	enc := encIface.(*cgoEncoder)
	defer func() { _ = enc.Close() }()

	complexity, err := enc.complexity()
	if err != nil || complexity != DefaultComplexity {
		t.Fatalf("complexity = %d (err=%v), want %d", complexity, err, DefaultComplexity)
	}
	signal, err := enc.signal()
	if err != nil || signal != opusSignalVoice {
		t.Fatalf("signal = %d (err=%v), want OPUS_SIGNAL_VOICE(%d)", signal, err, opusSignalVoice)
	}

	// 115 full frames + 123 trailing samples (> maxBatchFrames=100) verifies multi-batch loop.
	const totalSamples = 115*FrameSamples + 123
	pcm := make([]byte, totalSamples*2)
	for i := 0; i < totalSamples; i++ {
		s := int16(12000 * math.Sin(2*math.Pi*440*float64(i)/float64(SampleRate)))
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(s))
	}

	singleShot, err := enc.EncodePCMToLengthPrefixed(pcm)
	if err != nil {
		t.Fatalf("EncodePCMToLengthPrefixed: %v", err)
	}
	if got := countLE32Frames(t, singleShot); got != 116 {
		t.Fatalf("single-shot frames = %d, want 116", got)
	}

	if err := enc.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	se := NewStreamEncoder(enc)
	var streamed []byte
	splits := []int{0, 200, 200 + 105*FrameBytes, len(pcm)}
	for i := 0; i < len(splits)-1; i++ {
		streamed, err = se.WritePCM(pcm[splits[i]:splits[i+1]], streamed)
		if err != nil {
			t.Fatalf("WritePCM(%d:%d): %v", splits[i], splits[i+1], err)
		}
	}
	streamed, err = se.Flush(streamed)
	if err != nil {
		t.Fatalf("Flush: %v", err)
	}
	if !bytes.Equal(streamed, singleShot) {
		t.Fatalf("streamed batch output differs from single-shot (len %d vs %d)", len(streamed), len(singleShot))
	}
}
