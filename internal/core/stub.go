//go:build !linux || !cgo

package core

import (
	"context"

	"github.com/liry24/voicevox-go/internal/version"
)

// Synthesizer is a non-CGO stub implementation that satisfies Engine on non-Linux/non-CGO builds.
type Synthesizer struct{}

var (
	_ Engine                      = (*Synthesizer)(nil)
	_ BorrowedEngine              = (*Synthesizer)(nil)
	_ StreamingPCMEngine          = (*Synthesizer)(nil)
	_ ScheduledStreamingPCMEngine = (*Synthesizer)(nil)
)

// NewSynthesizer returns ErrUnsupportedPlatform on non-Linux or non-CGO builds.
func NewSynthesizer(Config) (*Synthesizer, error) {
	return nil, ErrUnsupportedPlatform
}

// InspectVoiceModelFile returns ErrUnsupportedPlatform on non-Linux or non-CGO builds.
func InspectVoiceModelFile(string) (ModelID, string, error) {
	return ModelID{}, "", ErrUnsupportedPlatform
}

func (*Synthesizer) Version() string                        { return version.CoreVersion + "-stub" }
func (*Synthesizer) LoadVoiceModel(string) (ModelID, error) { return ModelID{}, ErrUnsupportedPlatform }
func (*Synthesizer) UnloadVoiceModel(ModelID) error         { return ErrUnsupportedPlatform }
func (*Synthesizer) IsLoadedVoiceModel(ModelID) bool        { return false }
func (*Synthesizer) CreateAudioQuery(string, uint32) ([]byte, error) {
	return nil, ErrUnsupportedPlatform
}
func (*Synthesizer) Synthesis([]byte, uint32, bool) ([]byte, error) {
	return nil, ErrUnsupportedPlatform
}
func (*Synthesizer) TTS(string, uint32, bool) ([]byte, error) {
	return nil, ErrUnsupportedPlatform
}
func (*Synthesizer) RenderPCM([]byte, uint32, bool) ([]byte, error) {
	return nil, ErrUnsupportedPlatform
}
func (*Synthesizer) SynthesisWith([]byte, uint32, bool, func([]byte) error) error {
	return ErrUnsupportedPlatform
}
func (*Synthesizer) RenderPCMWith(context.Context, []byte, uint32, bool, func([]byte) error) error {
	return ErrUnsupportedPlatform
}
func (*Synthesizer) RenderPCMStreamWith(context.Context, []byte, uint32, bool, int, int, func([]byte, bool) error) error {
	return ErrUnsupportedPlatform
}
func (*Synthesizer) RenderPCMStreamScheduledWith(context.Context, []byte, uint32, bool, []int, int, func([]byte, bool) error) error {
	return ErrUnsupportedPlatform
}
func (*Synthesizer) Close() error { return nil }
