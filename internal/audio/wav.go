package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
)

const (
	// WAVHeaderSize is the standard 44-byte RIFF/WAVE PCM header length.
	WAVHeaderSize = 44

	nativeSampleRate    uint32 = 24000
	nativeChannels      uint16 = 1
	nativeBitsPerSample uint16 = 16
	nativeBlockAlign    uint16 = nativeChannels * (nativeBitsPerSample / 8)
	nativeByteRate      uint32 = nativeSampleRate * uint32(nativeBlockAlign)
)

// ExtractPCMFromWAV parses a RIFF/WAVE payload, reads fmt and data chunks regardless of
// optional metadata chunks, and returns a zero-copy subslice referencing wav's PCM bytes.
// Callers must clone the returned slice if they need to retain it independently of wav.
func ExtractPCMFromWAV(wav []byte) (pcm []byte, sampleRate uint32, channels uint16, bitsPerSample uint16, err error) {
	if len(wav) < 12 || string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		return nil, 0, 0, 0, errors.New("invalid RIFF/WAVE header")
	}

	var gotFmt, gotData bool
	offset := 12

	for offset+8 <= len(wav) {
		chunkID := string(wav[offset : offset+4])
		chunkSize := int(binary.LittleEndian.Uint32(wav[offset+4 : offset+8]))
		dataStart := offset + 8
		dataEnd := dataStart + chunkSize
		if chunkSize < 0 || dataEnd > len(wav) {
			return nil, 0, 0, 0, fmt.Errorf("truncated WAV chunk %q", chunkID)
		}

		switch chunkID {
		case "fmt ":
			if chunkSize < 16 {
				return nil, 0, 0, 0, fmt.Errorf("fmt chunk too short: %d", chunkSize)
			}
			audioFormat := binary.LittleEndian.Uint16(wav[dataStart : dataStart+2])
			if audioFormat != 1 {
				return nil, 0, 0, 0, fmt.Errorf("unsupported WAV format %d (expected PCM=1)", audioFormat)
			}
			channels = binary.LittleEndian.Uint16(wav[dataStart+2 : dataStart+4])
			sampleRate = binary.LittleEndian.Uint32(wav[dataStart+4 : dataStart+8])
			bitsPerSample = binary.LittleEndian.Uint16(wav[dataStart+14 : dataStart+16])
			gotFmt = true
		case "data":
			pcm = wav[dataStart:dataEnd]
			gotData = true
		}

		if gotFmt && gotData {
			return pcm, sampleRate, channels, bitsPerSample, nil
		}

		// RIFF chunks are padded to even byte boundaries.
		offset = dataEnd + (chunkSize & 1)
	}

	if !gotFmt {
		return nil, 0, 0, 0, errors.New("WAV missing fmt chunk")
	}
	return nil, 0, 0, 0, errors.New("WAV missing data chunk")
}

// WriteWAV24kMonoHeader writes a 44-byte RIFF/WAVE header for 24 kHz 16-bit LE mono PCM into dst[:44].
func WriteWAV24kMonoHeader(dst []byte, dataLen uint32) {
	copy(dst[0:4], "RIFF")
	binary.LittleEndian.PutUint32(dst[4:8], 36+dataLen)
	copy(dst[8:12], "WAVE")

	copy(dst[12:16], "fmt ")
	binary.LittleEndian.PutUint32(dst[16:20], 16)
	binary.LittleEndian.PutUint16(dst[20:22], 1)
	binary.LittleEndian.PutUint16(dst[22:24], nativeChannels)
	binary.LittleEndian.PutUint32(dst[24:28], nativeSampleRate)
	binary.LittleEndian.PutUint32(dst[28:32], nativeByteRate)
	binary.LittleEndian.PutUint16(dst[32:34], nativeBlockAlign)
	binary.LittleEndian.PutUint16(dst[34:36], nativeBitsPerSample)

	copy(dst[36:40], "data")
	binary.LittleEndian.PutUint32(dst[40:44], dataLen)
}

// WAV24kMonoHeader returns a stack-allocated 44-byte RIFF/WAVE header for 24 kHz 16-bit LE mono PCM.
func WAV24kMonoHeader(dataLen uint32) [WAVHeaderSize]byte {
	var hdr [WAVHeaderSize]byte
	WriteWAV24kMonoHeader(hdr[:], dataLen)
	return hdr
}

// EncodeWAV24kMono wraps 24 kHz 16-bit signed LE mono PCM in a standard 44-byte RIFF/WAVE header.
func EncodeWAV24kMono(pcm []byte) []byte {
	out := make([]byte, WAVHeaderSize+len(pcm))
	WriteWAV24kMonoHeader(out[:WAVHeaderSize], uint32(len(pcm)))
	copy(out[WAVHeaderSize:], pcm)
	return out
}
