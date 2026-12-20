package server

import (
	"encoding/binary"
	"errors"
	"fmt"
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

// EncodeWAV24kMono wraps 24 kHz 16-bit signed LE mono PCM in a standard 44-byte RIFF/WAVE header.
func EncodeWAV24kMono(pcm []byte) []byte {
	const (
		sampleRate    uint32 = 24000
		channels      uint16 = 1
		bitsPerSample uint16 = 16
		blockAlign    uint16 = channels * (bitsPerSample / 8)
		byteRate      uint32 = sampleRate * uint32(blockAlign)
	)

	dataLen := uint32(len(pcm))
	out := make([]byte, 44+len(pcm))

	copy(out[0:4], "RIFF")
	binary.LittleEndian.PutUint32(out[4:8], 36+dataLen)
	copy(out[8:12], "WAVE")

	copy(out[12:16], "fmt ")
	binary.LittleEndian.PutUint32(out[16:20], 16) // PCM fmt chunk size
	binary.LittleEndian.PutUint16(out[20:22], 1)  // PCM format
	binary.LittleEndian.PutUint16(out[22:24], channels)
	binary.LittleEndian.PutUint32(out[24:28], sampleRate)
	binary.LittleEndian.PutUint32(out[28:32], byteRate)
	binary.LittleEndian.PutUint16(out[32:34], blockAlign)
	binary.LittleEndian.PutUint16(out[34:36], bitsPerSample)

	copy(out[36:40], "data")
	binary.LittleEndian.PutUint32(out[40:44], dataLen)
	copy(out[44:], pcm)
	return out
}
