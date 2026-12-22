package opus

import "fmt"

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
	decodePCMLE16Frame(&se.samples, se.carry[:se.carryLen])
	se.carryLen = 0
	return se.frameEnc.EncodeFrameAppend(dst, se.samples[:])
}

func (se *StreamEncoder) encodeFrameBytes(dst []byte, frame []byte) ([]byte, error) {
	decodePCMLE16Frame(&se.samples, frame)
	return se.frameEnc.EncodeFrameAppend(dst, se.samples[:])
}
