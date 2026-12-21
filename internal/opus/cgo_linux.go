//go:build linux && cgo

package opus

/*
#cgo pkg-config: opus
#include <opus/opus.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int vv_opus_set_bitrate(OpusEncoder *enc, opus_int32 bitrate) {
	return opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate));
}

static int vv_opus_set_complexity(OpusEncoder *enc, opus_int32 complexity) {
	return opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(complexity));
}

static int vv_opus_set_signal_voice(OpusEncoder *enc) {
	return opus_encoder_ctl(enc, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));
}

static int vv_opus_get_complexity(OpusEncoder *enc, opus_int32 *out) {
	return opus_encoder_ctl(enc, OPUS_GET_COMPLEXITY(out));
}

static int vv_opus_get_signal(OpusEncoder *enc, opus_int32 *out) {
	return opus_encoder_ctl(enc, OPUS_GET_SIGNAL(out));
}

static int vv_opus_reset_state(OpusEncoder *enc) {
	return opus_encoder_ctl(enc, OPUS_RESET_STATE);
}

static inline void vv_opus_write_le32(unsigned char *dst, uint32_t v) {
	dst[0] = (unsigned char)(v & 0xffu);
	dst[1] = (unsigned char)((v >> 8) & 0xffu);
	dst[2] = (unsigned char)((v >> 16) & 0xffu);
	dst[3] = (unsigned char)((v >> 24) & 0xffu);
}

static int vv_opus_encode_pcm_batch(
	OpusEncoder *enc,
	const unsigned char *pcm,
	size_t pcm_bytes,
	int pad_final,
	size_t max_frames,
	unsigned char *out,
	size_t out_cap,
	size_t *out_written,
	size_t *out_frames
) {
	const size_t frame_samples = 480;
	const size_t frame_bytes = 960;
	const size_t max_pkt = 4000;
	opus_int16 frame[480];
	size_t offset = 0;
	size_t pos = 0;
	size_t frames = 0;

	while (frames < max_frames && offset < pcm_bytes) {
		if (pos + 4 + max_pkt > out_cap) {
			break;
		}
		size_t remain = pcm_bytes - offset;
		if (remain < frame_bytes && !pad_final) {
			break;
		}
		size_t copy_n = remain < frame_bytes ? remain / 2 : frame_samples;
		for (size_t i = 0; i < copy_n; i++) {
			size_t off = offset + i * 2;
			uint16_t u = (uint16_t)pcm[off] | ((uint16_t)pcm[off + 1] << 8);
			frame[i] = (opus_int16)u;
		}
		if (copy_n < frame_samples) {
			memset(frame + copy_n, 0, (frame_samples - copy_n) * sizeof(opus_int16));
		}

		opus_int32 n = opus_encode(enc, frame, (int)frame_samples, out + pos + 4, (opus_int32)max_pkt);
		if (n < 0) {
			*out_written = pos;
			*out_frames = frames;
			return (int)n;
		}
		vv_opus_write_le32(out + pos, (uint32_t)n);
		pos += 4 + (size_t)n;
		offset += frame_bytes;
		frames++;
	}

	*out_written = pos;
	*out_frames = frames;
	return OPUS_OK;
}
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

const opusSignalVoice = int(C.OPUS_SIGNAL_VOICE)

type cgoEncoder struct {
	mu  sync.Mutex
	enc *C.OpusEncoder
}

var (
	_ Encoder              = (*cgoEncoder)(nil)
	_ FrameEncoder         = (*cgoEncoder)(nil)
	_ BatchPCMFrameEncoder = (*cgoEncoder)(nil)
)

// NewEncoder creates a 24 kHz mono Super-Wideband Opus encoder tuned for voice synthesis.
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
	if rc := C.vv_opus_set_complexity(enc, C.opus_int32(DefaultComplexity)); rc != C.OPUS_OK {
		C.opus_encoder_destroy(enc)
		return nil, fmt.Errorf("opus OPUS_SET_COMPLEXITY(%d): %s", DefaultComplexity, C.GoString(C.opus_strerror(rc)))
	}
	if rc := C.vv_opus_set_signal_voice(enc); rc != C.OPUS_OK {
		C.opus_encoder_destroy(enc)
		return nil, fmt.Errorf("opus OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE): %s", C.GoString(C.opus_strerror(rc)))
	}

	return &cgoEncoder{enc: enc}, nil
}

func (e *cgoEncoder) encodeBatchLocked(dst []byte, pcm []byte, padFinal bool) ([]byte, error) {
	if len(pcm) == 0 {
		return dst, nil
	}
	const minFree = MaxPacketBytes + 4
	padFlag := C.int(0)
	if padFinal {
		padFlag = 1
	}

	numFrames := (len(pcm) + FrameBytes - 1) / FrameBytes
	if cap(dst)-len(dst) < minFree {
		grown := make([]byte, len(dst), len(dst)+max(len(pcm)/8+numFrames*4+minFree, minFree))
		copy(grown, dst)
		dst = grown
	}

	for offset := 0; offset < len(pcm); {
		if !padFinal && len(pcm)-offset < FrameBytes {
			break
		}
		if cap(dst)-len(dst) < minFree {
			remFrames := (len(pcm) - offset + FrameBytes - 1) / FrameBytes
			grown := make([]byte, len(dst), len(dst)+max(remFrames*160+minFree, minFree))
			copy(grown, dst)
			dst = grown
		}
		tail := dst[len(dst):cap(dst)]
		var written C.size_t
		var frames C.size_t
		rc := C.vv_opus_encode_pcm_batch(
			e.enc,
			(*C.uchar)(unsafe.Pointer(&pcm[offset])),
			C.size_t(len(pcm)-offset),
			padFlag,
			C.size_t(maxBatchFrames),
			(*C.uchar)(unsafe.Pointer(&tail[0])),
			C.size_t(len(tail)),
			&written,
			&frames,
		)
		runtime.KeepAlive(pcm)
		runtime.KeepAlive(dst)
		if rc != C.OPUS_OK {
			return dst, fmt.Errorf("opus_encode: %s", C.GoString(C.opus_strerror(rc)))
		}
		if frames == 0 {
			return dst, fmt.Errorf("opus_encode: batch produced zero frames")
		}
		dst = dst[:len(dst)+int(written)]
		offset += int(frames) * FrameBytes
	}
	return dst, nil
}

func (e *cgoEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	if len(pcm)%2 != 0 {
		return nil, fmt.Errorf("%w: got %d bytes", ErrInvalidPCM, len(pcm))
	}
	if len(pcm) == 0 {
		return []byte{}, nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc == nil {
		return nil, fmt.Errorf("opus encoder is closed")
	}

	numFrames := (len(pcm) + FrameBytes - 1) / FrameBytes
	out := make([]byte, 0, max(len(pcm)/8+numFrames*4+64, MaxPacketBytes+4))
	return e.encodeBatchLocked(out, pcm, true)
}

func (e *cgoEncoder) EncodePCMFramesAppend(dst []byte, pcm []byte) ([]byte, error) {
	if len(pcm)%2 != 0 {
		return dst, fmt.Errorf("%w: got %d bytes", ErrInvalidPCM, len(pcm))
	}
	if len(pcm)%FrameBytes != 0 {
		return dst, fmt.Errorf("opus batch PCM length %d must be a multiple of %d bytes", len(pcm), FrameBytes)
	}
	if len(pcm) == 0 {
		return dst, nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.enc == nil {
		return dst, fmt.Errorf("opus encoder is closed")
	}
	return e.encodeBatchLocked(dst, pcm, false)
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

func (e *cgoEncoder) complexity() (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.enc == nil {
		return 0, fmt.Errorf("opus encoder is closed")
	}
	var val C.opus_int32
	if rc := C.vv_opus_get_complexity(e.enc, &val); rc != C.OPUS_OK {
		return 0, fmt.Errorf("opus OPUS_GET_COMPLEXITY: %s", C.GoString(C.opus_strerror(rc)))
	}
	return int(val), nil
}

func (e *cgoEncoder) signal() (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.enc == nil {
		return 0, fmt.Errorf("opus encoder is closed")
	}
	var val C.opus_int32
	if rc := C.vv_opus_get_signal(e.enc, &val); rc != C.OPUS_OK {
		return 0, fmt.Errorf("opus OPUS_GET_SIGNAL: %s", C.GoString(C.opus_strerror(rc)))
	}
	return int(val), nil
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
