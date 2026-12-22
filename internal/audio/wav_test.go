package audio

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func TestWAVRoundTripAndExtraChunk(t *testing.T) {
	pcm := []byte{1, 0, 2, 0, 0xFF, 0x7F, 0x00, 0x80}
	wav := EncodeWAV24kMono(pcm)

	gotPCM, sr, ch, bps, err := ExtractPCMFromWAV(wav)
	if err != nil {
		t.Fatalf("ExtractPCMFromWAV: %v", err)
	}
	if sr != 24000 || ch != 1 || bps != 16 {
		t.Fatalf("format = (%d, %d, %d), want (24000, 1, 16)", sr, ch, bps)
	}
	if !bytes.Equal(gotPCM, pcm) {
		t.Fatalf("pcm = %x, want %x", gotPCM, pcm)
	}
	// Verify zero-copy subslice aliasing the original WAV buffer.
	if &gotPCM[0] != &wav[WAVHeaderSize] {
		t.Fatal("expected ExtractPCMFromWAV to return zero-copy subslice referencing wav buffer")
	}

	// Build a WAV with an extra LIST chunk before data (odd length to test padding).
	var buf bytes.Buffer
	buf.Write(wav[:36])
	buf.WriteString("LIST")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	buf.Write([]byte("abc"))
	buf.WriteByte(0) // even pad
	buf.Write(wav[36:])
	withExtra := buf.Bytes()
	binary.LittleEndian.PutUint32(withExtra[4:8], uint32(len(withExtra)-8))

	gotPCM2, _, _, _, err := ExtractPCMFromWAV(withExtra)
	if err != nil {
		t.Fatalf("ExtractPCMFromWAV with LIST chunk: %v", err)
	}
	if !bytes.Equal(gotPCM2, pcm) {
		t.Fatalf("pcm after LIST = %x, want %x", gotPCM2, pcm)
	}
}

func TestExtractPCMFromWAVErrors(t *testing.T) {
	if _, _, _, _, err := ExtractPCMFromWAV([]byte("not-a-wav")); err == nil {
		t.Fatal("expected error for invalid header")
	}
	if _, _, _, _, err := ExtractPCMFromWAV([]byte("RIFF\x04\x00\x00\x00WAVE")); err == nil {
		t.Fatal("expected error for missing chunks")
	}
}

func TestWAV24kMonoHeaderMatchesEncode(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}
	hdr := WAV24kMonoHeader(uint32(len(pcm)))
	full := EncodeWAV24kMono(pcm)
	if !bytes.Equal(hdr[:], full[:WAVHeaderSize]) {
		t.Fatalf("header mismatch: %x != %x", hdr, full[:WAVHeaderSize])
	}
}
