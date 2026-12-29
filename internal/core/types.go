package core

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/liry24/voicevox-go/internal/version"
)

const (
	// NativeSamplingRate is the native synthesis sample rate of voicevox_core (24 kHz).
	NativeSamplingRate = 24000

	// NativeStereo is false because native synthesis outputs mono PCM.
	NativeStereo = false

	// DefaultOnnxRuntimePath is the default shared library path for voicevox_onnxruntime.
	DefaultOnnxRuntimePath = "/usr/local/lib/libvoicevox_onnxruntime.so." + version.OnnxRuntimeVersion

	// DefaultOpenJtalkDicDir is the default Open JTalk UTF-8 dictionary directory.
	DefaultOpenJtalkDicDir = "/usr/local/share/open_jtalk_dic_utf_8-" + version.OpenJtalkDicVersion

	// DefaultCPUNumThreads is the default CPU thread count for inference.
	DefaultCPUNumThreads = 2
)

// voicevox_core result codes referenced by Go error mapping.
const (
	resultStyleNotFound int32 = 6
	resultModelNotFound int32 = 7
)

var (
	// ErrUnsupportedPlatform is returned when CGO/Linux voicevox_core bindings are unavailable.
	ErrUnsupportedPlatform = errors.New("voicevox_core CGO runtime requires linux/cgo")
	// ErrClosed is returned when operations are attempted on a closed Synthesizer.
	ErrClosed = errors.New("synthesizer is closed")
	// ErrModelNotFound indicates the requested VVM model ID is not loaded.
	ErrModelNotFound = errors.New("voice model not found")
	// ErrStyleNotFound indicates the requested style ID is not found in loaded models.
	ErrStyleNotFound = errors.New("style not found")
)

// ModelID is the 16-byte UUID identifying a .vvm voice model file.
type ModelID [16]byte

// String formats the ModelID as a lowercase RFC 4122 UUID string.
func (id ModelID) String() string {
	var buf [36]byte
	hex.Encode(buf[0:8], id[0:4])
	buf[8] = '-'
	hex.Encode(buf[9:13], id[4:6])
	buf[13] = '-'
	hex.Encode(buf[14:18], id[6:8])
	buf[18] = '-'
	hex.Encode(buf[19:23], id[8:10])
	buf[23] = '-'
	hex.Encode(buf[24:36], id[10:16])
	return string(buf[:])
}

// ParseModelID parses a canonical UUID string into a ModelID.
func ParseModelID(s string) (ModelID, error) {
	var id ModelID
	compact := strings.ReplaceAll(strings.TrimSpace(s), "-", "")
	if len(compact) != 32 {
		return id, fmt.Errorf("invalid model UUID %q", s)
	}
	b, err := hex.DecodeString(compact)
	if err != nil {
		return id, fmt.Errorf("invalid model UUID %q: %w", s, err)
	}
	copy(id[:], b)
	return id, nil
}

// CoreError wraps an error code and message returned by voicevox_core C API.
type CoreError struct {
	Code    int32
	Message string
}

func (e *CoreError) Error() string {
	return fmt.Sprintf("voicevox_core error %d: %s", e.Code, e.Message)
}

// Unwrap maps known voicevox_core result codes to sentinel errors.
func (e *CoreError) Unwrap() error {
	switch e.Code {
	case resultModelNotFound:
		return ErrModelNotFound
	case resultStyleNotFound:
		return ErrStyleNotFound
	default:
		return nil
	}
}

// Config configures voicevox_core runtime initialization.
type Config struct {
	OnnxRuntimePath string
	OpenJtalkDicDir string
	CPUNumThreads   uint16
}

// AudioQueryOverrides specifies optional synthesis parameter overrides for AudioQuery JSON.
type AudioQueryOverrides struct {
	SpeedScale        *float64
	PitchScale        *float64
	IntonationScale   *float64
	VolumeScale       *float64
	PrePhonemeLength  *float64
	PostPhonemeLength *float64
}

// Engine abstracts the voicevox_core synthesizer operations for runtime and unit testing.
type Engine interface {
	Version() string
	LoadVoiceModel(path string) (ModelID, error)
	UnloadVoiceModel(id ModelID) error
	IsLoadedVoiceModel(id ModelID) bool
	CreateAudioQuery(text string, styleID uint32) ([]byte, error)
	Synthesis(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error)
	TTS(text string, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error)
	RenderPCM(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error)
	Close() error
}

// BorrowedEngine is an optional Engine extension that lends C-allocated output buffers
// directly to a callback without copying into a Go slice.
// Callers MUST NOT retain references to the slice passed to fn after fn returns.
type BorrowedEngine interface {
	SynthesisWith(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool, fn func(wav []byte) error) error
	RenderPCMWith(ctx context.Context, audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool, fn func(pcm []byte) error) error
}

// StreamingPCMEngine is an optional Engine extension that computes VoicevoxAudioFeature once
// and progressively renders [pos, end) frame slices into raw 24 kHz 16-bit LE mono PCM,
// lending each C-allocated output buffer directly to fn without copying.
// lastSlice is true on the final slice for the AudioQuery.
// Callers MUST NOT retain references to pcm after fn returns.
type StreamingPCMEngine interface {
	RenderPCMStreamWith(
		ctx context.Context,
		audioQueryJSON []byte,
		styleID uint32,
		enableInterrogativeUpspeak bool,
		firstChunkFrames int,
		nextChunkFrames int,
		fn func(pcm []byte, lastSlice bool) error,
	) error
}

// ScheduledStreamingPCMEngine extends StreamingPCMEngine with multi-stage adaptive slice schedules
// and tail absorption to avoid tiny trailing vocoder calls.
type ScheduledStreamingPCMEngine interface {
	RenderPCMStreamScheduledWith(
		ctx context.Context,
		audioQueryJSON []byte,
		styleID uint32,
		enableInterrogativeUpspeak bool,
		sliceSchedule []int,
		tailAbsorb int,
		fn func(pcm []byte, lastSlice bool) error,
	) error
}

// ApplyAudioQueryOverrides patches AudioQuery JSON with non-nil overrides and enforces native 24 kHz mono output.
func ApplyAudioQueryOverrides(queryJSON []byte, overrides AudioQueryOverrides) ([]byte, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(queryJSON, &fields); err != nil {
		return nil, fmt.Errorf("invalid audio_query JSON: %w", err)
	}
	if fields == nil {
		return nil, errors.New("audio_query JSON must be an object")
	}

	floatOverrides := []struct {
		key string
		val *float64
	}{
		{"speedScale", overrides.SpeedScale},
		{"pitchScale", overrides.PitchScale},
		{"intonationScale", overrides.IntonationScale},
		{"volumeScale", overrides.VolumeScale},
		{"prePhonemeLength", overrides.PrePhonemeLength},
		{"postPhonemeLength", overrides.PostPhonemeLength},
	}
	for _, fo := range floatOverrides {
		if fo.val == nil {
			continue
		}
		if math.IsNaN(*fo.val) || math.IsInf(*fo.val, 0) {
			return nil, fmt.Errorf("invalid %s: must be finite", fo.key)
		}
		fields[fo.key] = json.RawMessage(strconv.AppendFloat(make([]byte, 0, 24), *fo.val, 'g', -1, 64))
	}

	fields["outputSamplingRate"] = json.RawMessage(`24000`)
	fields["outputStereo"] = json.RawMessage(`false`)

	out, err := json.Marshal(fields)
	if err != nil {
		return nil, fmt.Errorf("marshal patched audio_query JSON: %w", err)
	}
	return out, nil
}

// NormalizeAudioQueryForNative24k forces outputSamplingRate=24000 and outputStereo=false
// to avoid voicevox_core's zero-order hold 48 kHz upsampling distortion.
func NormalizeAudioQueryForNative24k(queryJSON []byte) ([]byte, error) {
	return ApplyAudioQueryOverrides(queryJSON, AudioQueryOverrides{})
}
