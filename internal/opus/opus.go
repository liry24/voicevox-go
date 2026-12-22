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
		decodePCMLE16Frame(&frameBuf, chunk)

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

func decodePCMLE16Frame(dst *[FrameSamples]int16, src []byte) {
	n := min(len(src)/2, FrameSamples)
	for i := range n {
		dst[i] = int16(binary.LittleEndian.Uint16(src[i*2 : i*2+2]))
	}
	if n < FrameSamples {
		clear(dst[n:])
	}
}
