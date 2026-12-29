package opus

import (
	"bytes"
	"encoding/binary"
	"errors"
	"sync"
	"testing"
)

func TestValidateBitrate(t *testing.T) {
	if DefaultBitrate != 32000 {
		t.Fatalf("DefaultBitrate = %d, want 32000", DefaultBitrate)
	}
	br, err := ValidateBitrate(0)
	if err != nil || br != DefaultBitrate {
		t.Fatalf("ValidateBitrate(0) = (%d, %v), want (%d, nil)", br, err, DefaultBitrate)
	}
	if _, err := ValidateBitrate(1000); !errors.Is(err, ErrInvalidBitrate) {
		t.Fatalf("expected ErrInvalidBitrate, got %v", err)
	}
	if _, err := ValidateBitrate(600000); !errors.Is(err, ErrInvalidBitrate) {
		t.Fatalf("expected ErrInvalidBitrate, got %v", err)
	}
}

func TestEncodeLengthPrefixed(t *testing.T) {
	t.Run("empty input", func(t *testing.T) {
		out, err := EncodeLengthPrefixed(nil, func([]int16) ([]byte, error) {
			t.Fatal("encodeFrame should not be called for empty input")
			return nil, nil
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(out) != 0 {
			t.Fatalf("expected empty output, got %d bytes", len(out))
		}
	})

	t.Run("odd byte length", func(t *testing.T) {
		_, err := EncodeLengthPrefixed([]byte{1, 2, 3}, func([]int16) ([]byte, error) {
			return nil, nil
		})
		if !errors.Is(err, ErrInvalidPCM) {
			t.Fatalf("expected ErrInvalidPCM, got %v", err)
		}
	})

	t.Run("partial final frame zero padded to 480 samples", func(t *testing.T) {
		const totalSamples = 500 // 480 + 20 -> 2 frames
		pcm := make([]byte, totalSamples*2)
		for i := 0; i < totalSamples; i++ {
			binary.LittleEndian.PutUint16(pcm[i*2:], uint16(int16(i+1)))
		}

		var frames [][]int16
		out, err := EncodeLengthPrefixed(pcm, func(samples []int16) ([]byte, error) {
			if len(samples) != FrameSamples {
				t.Fatalf("frame length = %d, want %d", len(samples), FrameSamples)
			}
			cp := append([]int16(nil), samples...)
			frames = append(frames, cp)
			return []byte{0xAA, 0xBB, byte(len(frames))}, nil
		})
		if err != nil {
			t.Fatalf("EncodeLengthPrefixed: %v", err)
		}

		if len(frames) != 2 {
			t.Fatalf("got %d frames, want 2", len(frames))
		}
		if frames[0][0] != 1 || frames[0][479] != 480 {
			t.Fatalf("unexpected first frame boundary samples: first=%d last=%d", frames[0][0], frames[0][479])
		}
		if frames[1][0] != 481 || frames[1][19] != 500 {
			t.Fatalf("unexpected second frame prefix samples: first=%d lastReal=%d", frames[1][0], frames[1][19])
		}
		for i := 20; i < FrameSamples; i++ {
			if frames[1][i] != 0 {
				t.Fatalf("expected zero padding at sample %d, got %d", i, frames[1][i])
			}
		}

		// Verify 2 length-prefixed packets: [4-byte LE len][3 bytes] * 2 = 14 bytes.
		if len(out) != 14 {
			t.Fatalf("encoded stream len = %d, want 14", len(out))
		}
		if got := binary.LittleEndian.Uint32(out[0:4]); got != 3 {
			t.Fatalf("frame 0 header len = %d, want 3", got)
		}
		if got := binary.LittleEndian.Uint32(out[7:11]); got != 3 {
			t.Fatalf("frame 1 header len = %d, want 3", got)
		}
		if out[6] != 1 || out[13] != 2 {
			t.Fatalf("unexpected payload bytes: %x", out)
		}
	})
}

type fakeFrameEncoder struct {
	frameCalls int
	resetCalls int
	closeCalls int
	resetErr   error
}

func (e *fakeFrameEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	return EncodeLengthPrefixed(pcm, func(samples []int16) ([]byte, error) {
		return []byte{byte(samples[0] & 0xff), byte(samples[FrameSamples-1] & 0xff)}, nil
	})
}

func (e *fakeFrameEncoder) EncodeFrameAppend(dst []byte, samples []int16) ([]byte, error) {
	e.frameCalls++
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], 2)
	dst = append(dst, lenBuf[:]...)
	return append(dst, byte(samples[0]&0xff), byte(samples[FrameSamples-1]&0xff)), nil
}

func (e *fakeFrameEncoder) Reset() error {
	e.resetCalls++
	return e.resetErr
}

func (e *fakeFrameEncoder) Close() error {
	e.closeCalls++
	return nil
}

func TestStreamEncoderMatchesSingleShotAcrossUnalignedChunks(t *testing.T) {
	const totalSamples = 1234
	pcm := make([]byte, totalSamples*2)
	for i := 0; i < totalSamples; i++ {
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(i+1))
	}

	singleEnc := &fakeFrameEncoder{}
	want, err := singleEnc.EncodePCMToLengthPrefixed(pcm)
	if err != nil {
		t.Fatal(err)
	}

	// Split at arbitrary unaligned even-byte boundaries including sub-frame chunks.
	splits := []int{0, 100, 300, 960, 1200, 2000, len(pcm)}
	streamEnc := &fakeFrameEncoder{}
	se := NewStreamEncoder(streamEnc)
	var got []byte
	for i := 0; i < len(splits)-1; i++ {
		got, err = se.WritePCM(pcm[splits[i]:splits[i+1]], got)
		if err != nil {
			t.Fatalf("WritePCM(%d:%d): %v", splits[i], splits[i+1], err)
		}
	}
	got, err = se.Flush(got)
	if err != nil {
		t.Fatalf("Flush: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("stream output mismatch:\ngot:  %x\nwant: %x", got, want)
	}
}

type fakeBatchEncoder struct {
	fakeFrameEncoder
	batchCalls int
	batchBytes int
}

func (e *fakeBatchEncoder) EncodePCMFramesAppend(dst []byte, pcm []byte) ([]byte, error) {
	if len(pcm)%FrameBytes != 0 {
		return dst, errors.New("non-frame-multiple PCM")
	}
	e.batchCalls++
	e.batchBytes += len(pcm)
	var lenBuf [4]byte
	for off := 0; off < len(pcm); off += FrameBytes {
		binary.LittleEndian.PutUint32(lenBuf[:], 2)
		dst = append(dst, lenBuf[:]...)
		first := pcm[off]
		last := pcm[off+FrameBytes-2]
		dst = append(dst, first, last)
	}
	return dst, nil
}

func TestStreamEncoderDispatchesBatchAndMatchesSingleShot(t *testing.T) {
	const totalSamples = 2100 // 4 full frames (1920 samples) + 180 trailing samples
	pcm := make([]byte, totalSamples*2)
	for i := 0; i < totalSamples; i++ {
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(i+1))
	}

	singleEnc := &fakeFrameEncoder{}
	want, err := singleEnc.EncodePCMToLengthPrefixed(pcm)
	if err != nil {
		t.Fatal(err)
	}

	// Unaligned split containing a 3-frame contiguous slice in a single WritePCM call.
	splits := []int{0, 200, 200 + 3*FrameBytes + 120, len(pcm)}
	batchEnc := &fakeBatchEncoder{}
	se := NewStreamEncoder(batchEnc)
	var got []byte
	for i := 0; i < len(splits)-1; i++ {
		got, err = se.WritePCM(pcm[splits[i]:splits[i+1]], got)
		if err != nil {
			t.Fatalf("WritePCM(%d:%d): %v", splits[i], splits[i+1], err)
		}
	}
	got, err = se.Flush(got)
	if err != nil {
		t.Fatalf("Flush: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("batch stream output mismatch:\ngot:  %x\nwant: %x", got, want)
	}
	if batchEnc.batchCalls != 1 || batchEnc.batchBytes != 2*FrameBytes {
		t.Fatalf("expected 1 batch call with %d bytes, got calls=%d bytes=%d", 2*FrameBytes, batchEnc.batchCalls, batchEnc.batchBytes)
	}
	// 2 carried frames completed during WritePCM + 1 zero-padded final frame on Flush.
	if batchEnc.frameCalls != 3 {
		t.Fatalf("expected 3 per-frame fallback calls for carried/flushed frames, got %d", batchEnc.frameCalls)
	}
}

func TestPoolReuseCapacityAndClose(t *testing.T) {
	var created []*fakeFrameEncoder
	p := NewPool(func(bitrate int) (Encoder, error) {
		e := &fakeFrameEncoder{}
		created = append(created, e)
		return e, nil
	}, 2)

	e1, err := p.Acquire(0)
	if err != nil {
		t.Fatal(err)
	}
	e2, err := p.Acquire(0)
	if err != nil {
		t.Fatal(err)
	}
	e3, err := p.Acquire(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(created) != 3 {
		t.Fatalf("created = %d, want 3", len(created))
	}

	p.Release(0, e1)
	p.Release(0, e2)
	// Pool cap is 2, so e3 must be closed immediately.
	p.Release(0, e3)
	if created[2].closeCalls != 1 {
		t.Fatalf("expected overflow encoder closed immediately, got %d", created[2].closeCalls)
	}

	reused, err := p.Acquire(0)
	if err != nil {
		t.Fatal(err)
	}
	if reused != e1 && reused != e2 {
		t.Fatal("expected pooled encoder reuse")
	}
	if reused.(*fakeFrameEncoder).resetCalls != 1 {
		t.Fatalf("expected Reset() called on acquire, got %d", reused.(*fakeFrameEncoder).resetCalls)
	}

	// Failing Reset destroys the bad encoder and allocates a fresh one.
	// Drain any other idle encoder first so reused is guaranteed to be popped next.
	reused.(*fakeFrameEncoder).resetErr = errors.New("bad state")
	p.Release(0, reused)
	var popped []Encoder
	for {
		next, err := p.Acquire(0)
		if err != nil {
			t.Fatal(err)
		}
		popped = append(popped, next)
		if reused.(*fakeFrameEncoder).closeCalls == 1 {
			break
		}
		if len(popped) > 4 {
			t.Fatalf("expected encoder with failing Reset to be closed, got %d", reused.(*fakeFrameEncoder).closeCalls)
		}
	}
	for _, enc := range popped {
		p.Release(0, enc)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for i, c := range created {
		if c.closeCalls != 1 {
			t.Fatalf("expected created[%d] closed once on Close, got %d", i, c.closeCalls)
		}
	}
}

func TestPoolCapsDistinctBitrateBuckets(t *testing.T) {
	var created []*fakeFrameEncoder
	p := NewPool(func(bitrate int) (Encoder, error) {
		e := &fakeFrameEncoder{}
		created = append(created, e)
		return e, nil
	}, 2)

	totalRates := DefaultMaxPoolBuckets + 4
	encs := make([]Encoder, totalRates)
	for i := range totalRates {
		br := 16000 + i*1000
		enc, err := p.Acquire(br)
		if err != nil {
			t.Fatalf("Acquire(%d): %v", br, err)
		}
		encs[i] = enc
	}
	for i, enc := range encs {
		p.Release(16000+i*1000, enc)
	}

	p.mu.Lock()
	bucketCount := len(p.buckets)
	p.mu.Unlock()
	if bucketCount != DefaultMaxPoolBuckets {
		t.Fatalf("bucket count = %d, want %d", bucketCount, DefaultMaxPoolBuckets)
	}
	for i := range DefaultMaxPoolBuckets {
		if created[i].closeCalls != 0 {
			t.Fatalf("expected retained encoder[%d] open, got closeCalls=%d", i, created[i].closeCalls)
		}
	}
	for i := DefaultMaxPoolBuckets; i < totalRates; i++ {
		if created[i].closeCalls != 1 {
			t.Fatalf("expected overflow bitrate encoder[%d] closed immediately, got closeCalls=%d", i, created[i].closeCalls)
		}
	}

	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for i, c := range created {
		if c.closeCalls != 1 {
			t.Fatalf("expected created[%d] closed exactly once, got %d", i, c.closeCalls)
		}
	}
}

func TestPoolConcurrentAcquireReleaseCloseAcrossBitrates(t *testing.T) {
	var mu sync.Mutex
	var created []*fakeFrameEncoder
	p := NewPool(func(bitrate int) (Encoder, error) {
		e := &fakeFrameEncoder{}
		mu.Lock()
		created = append(created, e)
		mu.Unlock()
		return e, nil
	}, 2)

	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 24 {
				br := 16000 + ((id*7+i)%(DefaultMaxPoolBuckets+6))*1000
				enc, err := p.Acquire(br)
				if err != nil {
					t.Errorf("Acquire(%d): %v", br, err)
					return
				}
				p.Release(br, enc)
			}
		}(g)
	}
	wg.Wait()

	p.mu.Lock()
	buckets := len(p.buckets)
	p.mu.Unlock()
	if buckets > DefaultMaxPoolBuckets {
		t.Fatalf("bucket count = %d, exceeded cap %d", buckets, DefaultMaxPoolBuckets)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	for i, c := range created {
		if c.closeCalls != 1 {
			t.Fatalf("expected created[%d] closed once, got %d", i, c.closeCalls)
		}
	}
}
