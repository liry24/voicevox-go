//go:build linux && cgo

package opus

/*
#cgo pkg-config: opus
#include <opus/opus.h>
#include <stdlib.h>

static int vv_opus_set_bitrate(OpusEncoder *enc, opus_int32 bitrate) {
	return opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate));
}

static int vv_opus_reset_state(OpusEncoder *enc) {
	return opus_encoder_ctl(enc, OPUS_RESET_STATE);
}
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"sync"
	"unsafe"
)

type cgoEncoder struct {
	mu  sync.Mutex
	enc *C.OpusEncoder
}

var (
	_ Encoder      = (*cgoEncoder)(nil)
	_ FrameEncoder = (*cgoEncoder)(nil)
)

// NewEncoder creates a 24 kHz mono Super-Wideband Opus encoder with OPUS_APPLICATION_AUDIO.
func NewEncoder(bitrate int) (Encoder, error) {
	br, err := ValidateBitrate(bitrate)
	if err != nil {
		return nil, err
	}

	var errCode C.int
	enc := C.opus_encoder_create(
		C.opus_int32(SampleRate),
		C.int(Channels),
		C.OPUS_APPLICATION_AUDIO,
		&errCode,
	)
	if enc == nil || errCode != C.OPUS_OK {
		return nil, fmt.Errorf("opus_encoder_create: %s", C.GoString(C.opus_strerror(errCode)))
	}

	if rc := C.vv_opus_set_bitrate(enc, C.opus_int32(br)); rc != C.OPUS_OK {
		C.opus_encoder_destroy(enc)
		return nil, fmt.Errorf("opus OPUS_SET_BITRATE(%d): %s", br, C.GoString(C.opus_strerror(rc)))
	}

	return &cgoEncoder{enc: enc}, nil
}

func (e *cgoEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc == nil {
		return nil, fmt.Errorf("opus encoder is closed")
	}

	var packetBuf [MaxPacketBytes]byte
	return EncodeLengthPrefixed(pcm, func(samples []int16) ([]byte, error) {
		n := C.opus_encode(
			e.enc,
			(*C.opus_int16)(unsafe.Pointer(&samples[0])),
			C.int(FrameSamples),
			(*C.uchar)(unsafe.Pointer(&packetBuf[0])),
			C.opus_int32(MaxPacketBytes),
		)
		if n < 0 {
			return nil, fmt.Errorf("opus_encode: %s", C.GoString(C.opus_strerror(n)))
		}
		return packetBuf[:int(n)], nil
	})
}

func (e *cgoEncoder) EncodeFrameAppend(dst []byte, samples []int16) ([]byte, error) {
	if len(samples) != FrameSamples {
		return dst, fmt.Errorf("opus frame must contain %d samples, got %d", FrameSamples, len(samples))
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc == nil {
		return dst, fmt.Errorf("opus encoder is closed")
	}

	var packetBuf [MaxPacketBytes]byte
	n := C.opus_encode(
		e.enc,
		(*C.opus_int16)(unsafe.Pointer(&samples[0])),
		C.int(FrameSamples),
		(*C.uchar)(unsafe.Pointer(&packetBuf[0])),
		C.opus_int32(MaxPacketBytes),
	)
	if n < 0 {
		return dst, fmt.Errorf("opus_encode: %s", C.GoString(C.opus_strerror(n)))
	}

	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(n))
	dst = append(dst, lenBuf[:]...)
	return append(dst, packetBuf[:int(n)]...), nil
}

func (e *cgoEncoder) Reset() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc == nil {
		return fmt.Errorf("opus encoder is closed")
	}
	if rc := C.vv_opus_reset_state(e.enc); rc != C.OPUS_OK {
		return fmt.Errorf("opus OPUS_RESET_STATE: %s", C.GoString(C.opus_strerror(rc)))
	}
	return nil
}

func (e *cgoEncoder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc != nil {
		C.opus_encoder_destroy(e.enc)
		e.enc = nil
	}
	return nil
}
