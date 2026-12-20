package core

import (
	"encoding/json"
	"errors"
	"math"
	"testing"
)

func TestModelIDRoundTrip(t *testing.T) {
	const want = "7ffcb7ce-00ec-4bdc-82cd-45a8889e43ff"
	id, err := ParseModelID(want)
	if err != nil {
		t.Fatalf("ParseModelID: %v", err)
	}
	if got := id.String(); got != want {
		t.Fatalf("String() = %q, want %q", got, want)
	}

	if _, err := ParseModelID("not-a-uuid"); err == nil {
		t.Fatal("expected error for invalid UUID")
	}
}

func TestCoreErrorUnwrap(t *testing.T) {
	if err := (&CoreError{Code: resultModelNotFound, Message: "missing"}); !errors.Is(err, ErrModelNotFound) {
		t.Fatalf("expected ErrModelNotFound, got %v", err)
	}
	if err := (&CoreError{Code: resultStyleNotFound, Message: "missing"}); !errors.Is(err, ErrStyleNotFound) {
		t.Fatalf("expected ErrStyleNotFound, got %v", err)
	}
}

func TestApplyAudioQueryOverrides(t *testing.T) {
	input := []byte(`{
		"accent_phrases": [{"moras": [], "accent": 1, "pause_mora": null, "is_interrogative": false}],
		"speedScale": 1.0,
		"pitchScale": 0.0,
		"intonationScale": 1.0,
		"volumeScale": 1.0,
		"prePhonemeLength": 0.1,
		"postPhonemeLength": 0.1,
		"outputSamplingRate": 48000,
		"outputStereo": true,
		"kana": "テスト"
	}`)

	speed := 1.25
	pre := 0.0
	post := 0.05
	out, err := ApplyAudioQueryOverrides(input, AudioQueryOverrides{
		SpeedScale:        &speed,
		PrePhonemeLength:  &pre,
		PostPhonemeLength: &post,
	})
	if err != nil {
		t.Fatalf("ApplyAudioQueryOverrides: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal output: %v", err)
	}

	if got := parsed["speedScale"]; got != 1.25 {
		t.Fatalf("speedScale = %v, want 1.25", got)
	}
	if got := parsed["prePhonemeLength"]; got != 0.0 {
		t.Fatalf("prePhonemeLength = %v, want 0.0", got)
	}
	if got := parsed["postPhonemeLength"]; got != 0.05 {
		t.Fatalf("postPhonemeLength = %v, want 0.05", got)
	}
	// Existing unset override stays unchanged.
	if got := parsed["volumeScale"]; got != 1.0 {
		t.Fatalf("volumeScale = %v, want 1.0", got)
	}
	// Native 24 kHz mono is always enforced.
	if got := parsed["outputSamplingRate"]; got != float64(24000) {
		t.Fatalf("outputSamplingRate = %v, want 24000", got)
	}
	if got := parsed["outputStereo"]; got != false {
		t.Fatalf("outputStereo = %v, want false", got)
	}
}

func TestNormalizeAudioQueryForNative24k(t *testing.T) {
	input := []byte(`{"accent_phrases":[],"speedScale":1.0,"outputSamplingRate":48000,"outputStereo":true}`)
	out, err := NormalizeAudioQueryForNative24k(input)
	if err != nil {
		t.Fatalf("NormalizeAudioQueryForNative24k: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if parsed["outputSamplingRate"] != float64(24000) || parsed["outputStereo"] != false {
		t.Fatalf("unexpected sampling params: %v", parsed)
	}
}

func TestApplyAudioQueryOverridesRejectsNonFinite(t *testing.T) {
	input := []byte(`{"accent_phrases":[],"speedScale":1.0}`)
	for _, val := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		v := val
		if _, err := ApplyAudioQueryOverrides(input, AudioQueryOverrides{SpeedScale: &v}); err == nil {
			t.Fatalf("expected error for non-finite float %v", v)
		}
	}
}

func BenchmarkApplyAudioQueryOverrides(b *testing.B) {
	input := []byte(`{"accent_phrases":[],"speedScale":1.0,"pitchScale":0.0,"intonationScale":1.0,"volumeScale":1.0,"prePhonemeLength":0.1,"postPhonemeLength":0.1}`)
	speed := 1.25
	pitch := 0.05
	inton := 1.1
	vol := 0.8
	pre := 0.0
	post := 0.05
	ov := AudioQueryOverrides{
		SpeedScale:        &speed,
		PitchScale:        &pitch,
		IntonationScale:   &inton,
		VolumeScale:       &vol,
		PrePhonemeLength:  &pre,
		PostPhonemeLength: &post,
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ApplyAudioQueryOverrides(input, ov); err != nil {
			b.Fatal(err)
		}
	}
}
