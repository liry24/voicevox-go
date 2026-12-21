package opus

import (
	"encoding/binary"
	"errors"
	"fmt"
)

const (
	// SampleRate is the native VOICEVOX sampling rate (24 kHz) fed directly into libopus without resampling.
	SampleRate = 24000

	// Channels is mono (1 channel).
	Channels = 1

	// FrameSamples is 20 ms at 24 kHz (480 samples per Opus frame).
	FrameSamples = 480

	// FrameBytes is the byte length of one 20 ms 16-bit signed LE mono PCM frame (960 bytes).
	FrameBytes = FrameSamples * 2

	// DefaultBitrate is the default Opus target bitrate in bps (optimized for voice).
	DefaultBitrate = 32000

	// DefaultComplexity is the default libopus computational complexity (0..10).
	DefaultComplexity = 5

	// maxBatchFrames caps the number of 20 ms frames encoded per CGO call (2 seconds).
	maxBatchFrames = 100

	// MinBitrate is the minimum valid Opus bitrate in bps.
	MinBitrate = 6000

	// MaxBitrate is the maximum valid Opus bitrate in bps.
	MaxBitrate = 510000

	// MaxPacketBytes bounds a single Opus output frame buffer.
	MaxPacketBytes = 4000
)

var (
	// ErrUnsupportedPlatform is returned when libopus CGO bindings are unavailable.
	ErrUnsupportedPlatform = errors.New("libopus CGO encoder requires linux/cgo")
	// ErrInvalidBitrate indicates an out-of-range Opus bitrate.
	ErrInvalidBitrate = errors.New("opus bitrate must be between 6000 and 510000 bps")
	// ErrInvalidPCM indicates malformed 16-bit PCM input (e.g., odd byte count).
	ErrInvalidPCM = errors.New("PCM byte length must be even (16-bit signed little-endian)")
)

// Encoder encodes 24 kHz 16-bit LE mono PCM into length-prefixed Opus frames.
type Encoder interface {
	EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error)
	Close() error
}

// FrameEncoder is an optional Encoder extension supporting stateful frame-by-frame streaming
// and state reset for pooled reuse without reallocating C encoder state.
type FrameEncoder interface {
	Encoder
	EncodeFrameAppend(dst []byte, samples []int16) ([]byte, error)
	Reset() error
}

// BatchPCMFrameEncoder is an optional FrameEncoder extension that encodes one or more
// contiguous 20 ms 24 kHz 16-bit LE mono PCM frames in a single call (reducing CGO overhead).
type BatchPCMFrameEncoder interface {
	FrameEncoder
	EncodePCMFramesAppend(dst []byte, pcm []byte) ([]byte, error)
}

// StreamEncoder feeds arbitrary-sized 24 kHz 16-bit LE mono PCM chunks into a FrameEncoder,
// carrying over trailing sub-frame samples until Flush zero-pads the final 20 ms frame.
type StreamEncoder struct {
	enc      Encoder
	frameEnc FrameEncoder
	batchEnc BatchPCMFrameEncoder
	carry    [FrameBytes]byte
	carryLen int
	samples  [FrameSamples]int16
	fallback []byte
}

// NewStreamEncoder creates a StreamEncoder wrapping enc.
func NewStreamEncoder(enc Encoder) *StreamEncoder {
	se := &StreamEncoder{enc: enc}
	if fe, ok := enc.(FrameEncoder); ok {
		se.frameEnc = fe
	}
	if be, ok := enc.(BatchPCMFrameEncoder); ok {
		se.batchEnc = be
	}
	return se
}

// WritePCM encodes all complete 20 ms frames formed by any carried samples plus pcm,
// appending length-prefixed Opus packets to dst and retaining trailing sub-frame bytes.
func (se *StreamEncoder) WritePCM(pcm []byte, dst []byte) ([]byte, error) {
	if len(pcm)%2 != 0 {
		return dst, fmt.Errorf("%w: got %d bytes", ErrInvalidPCM, len(pcm))
	}
	if len(pcm) == 0 {
		return dst, nil
	}
	if se.frameEnc == nil {
		se.fallback = append(se.fallback, pcm...)
		return dst, nil
	}

	var err error
	if se.carryLen > 0 {
		need := FrameBytes - se.carryLen
		if len(pcm) < need {
			copy(se.carry[se.carryLen:], pcm)
			se.carryLen += len(pcm)
			return dst, nil
		}
		copy(se.carry[se.carryLen:], pcm[:need])
		se.carryLen = 0
		dst, err = se.encodeFrameBytes(dst, se.carry[:])
		if err != nil {
			return dst, err
		}
		pcm = pcm[need:]
	}

	if len(pcm) >= FrameBytes && se.batchEnc != nil {
		fullBytes := (len(pcm) / FrameBytes) * FrameBytes
		dst, err = se.batchEnc.EncodePCMFramesAppend(dst, pcm[:fullBytes])
		if err != nil {
			return dst, err
		}
		pcm = pcm[fullBytes:]
	} else {
		for len(pcm) >= FrameBytes {
			dst, err = se.encodeFrameBytes(dst, pcm[:FrameBytes])
			if err != nil {
				return dst, err
			}
			pcm = pcm[FrameBytes:]
		}
	}

	if len(pcm) > 0 {
		copy(se.carry[:], pcm)
		se.carryLen = len(pcm)
	}
	return dst, nil
}

// Flush zero-pads any remaining carried samples into a final 20 ms Opus frame and appends it to dst.
func (se *StreamEncoder) Flush(dst []byte) ([]byte, error) {
	if se.frameEnc == nil {
		if len(se.fallback) == 0 {
			return dst, nil
		}
		encoded, err := se.enc.EncodePCMToLengthPrefixed(se.fallback)
		se.fallback = nil
		if err != nil {
			return dst, err
		}
		return append(dst, encoded...), nil
	}
	if se.carryLen == 0 {
		return dst, nil
	}
	samplesInChunk := se.carryLen / 2
	for i := 0; i < samplesInChunk; i++ {
		se.samples[i] = int16(binary.LittleEndian.Uint16(se.carry[i*2 : i*2+2]))
	}
	clear(se.samples[samplesInChunk:])
	se.carryLen = 0
	return se.frameEnc.EncodeFrameAppend(dst, se.samples[:])
}

func (se *StreamEncoder) encodeFrameBytes(dst []byte, frame []byte) ([]byte, error) {
	for i := 0; i < FrameSamples; i++ {
		se.samples[i] = int16(binary.LittleEndian.Uint16(frame[i*2 : i*2+2]))
	}
	return se.frameEnc.EncodeFrameAppend(dst, se.samples[:])
}

// Factory constructs an Encoder for a given target bitrate.
type Factory func(bitrate int) (Encoder, error)

// ValidateBitrate returns DefaultBitrate when bitrate is 0, or checks [MinBitrate, MaxBitrate].
func ValidateBitrate(bitrate int) (int, error) {
	if bitrate == 0 {
		return DefaultBitrate, nil
	}
	if bitrate < MinBitrate || bitrate > MaxBitrate {
		return 0, fmt.Errorf("%w: got %d", ErrInvalidBitrate, bitrate)
	}
	return bitrate, nil
}

// EncodeLengthPrefixed splits 24 kHz 16-bit LE mono PCM into 480-sample (20 ms) frames,
// zero-pads the final partial frame if necessary, invokes encodeFrame on each frame,
// and emits `[4-byte LE uint32 packetLen][packetBytes]...`.
func EncodeLengthPrefixed(pcm []byte, encodeFrame func(samples []int16) ([]byte, error)) ([]byte, error) {
	if len(pcm)%2 != 0 {
		return nil, fmt.Errorf("%w: got %d bytes", ErrInvalidPCM, len(pcm))
	}
	if len(pcm) == 0 {
		return []byte{}, nil
	}

	numFrames := (len(pcm) + FrameBytes - 1) / FrameBytes
	// Pre-allocate roughly 1/8 of input size to avoid repeated reallocations.
	out := make([]byte, 0, len(pcm)/8+numFrames*4+64)

	var frameBuf [FrameSamples]int16
	var lenBuf [4]byte

	for offset := 0; offset < len(pcm); offset += FrameBytes {
		end := offset + FrameBytes
		if end > len(pcm) {
			end = len(pcm)
		}
		chunk := pcm[offset:end]
		samplesInChunk := len(chunk) / 2
		for i := 0; i < samplesInChunk; i++ {
			frameBuf[i] = int16(binary.LittleEndian.Uint16(chunk[i*2 : i*2+2]))
		}
		// Zero-pad the trailing frame to a full 480 samples (20 ms).
		if samplesInChunk < FrameSamples {
			clear(frameBuf[samplesInChunk:])
		}

		pkt, err := encodeFrame(frameBuf[:])
		if err != nil {
			return nil, err
		}
		binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(pkt)))
		out = append(out, lenBuf[:]...)
		out = append(out, pkt...)
	}

	return out, nil
}
