package opus

import (
	"encoding/binary"
	"errors"
	"testing"
)

func TestValidateBitrate(t *testing.T) {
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
