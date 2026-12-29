//go:build linux && cgo

package core

/*
#cgo CFLAGS: -DVOICEVOX_LOAD_ONNXRUNTIME -I/usr/local/include
#cgo LDFLAGS: -L/usr/local/lib -lvoicevox_core -Wl,-rpath,/usr/local/lib
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <voicevox_core.h>

// GCC 14 strict pointer-type adapters for VoicevoxVoiceModelId (const uint8_t (*)[16]).
static void vv_model_file_id(const struct VoicevoxVoiceModelFile *model, uint8_t *out16) {
	uint8_t id[16];
	voicevox_voice_model_file_id(model, &id);
	for (int i = 0; i < 16; i++) {
		out16[i] = id[i];
	}
}

static VoicevoxResultCode vv_unload_voice_model(const struct VoicevoxSynthesizer *synth, const uint8_t *in16) {
	uint8_t id[16];
	for (int i = 0; i < 16; i++) {
		id[i] = in16[i];
	}
	return voicevox_synthesizer_unload_voice_model(synth, (VoicevoxVoiceModelId)&id);
}

static bool vv_is_loaded_voice_model(const struct VoicevoxSynthesizer *synth, const uint8_t *in16) {
	uint8_t id[16];
	for (int i = 0; i < 16; i++) {
		id[i] = in16[i];
	}
	return voicevox_synthesizer_is_loaded_voice_model(synth, (VoicevoxVoiceModelId)&id);
}

static bool vv_is_empty_bytes(const uint8_t *ptr) {
	return ptr == NULL || ptr == voicevox_empty_bytes;
}
*/
import "C"

import (
	"bytes"
	"context"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// Synthesizer wraps voicevox_core's VoicevoxSynthesizer with an RWMutex guarding
// active C calls against concurrent Close(). In voicevox_core >= 0.17, LoadVoiceModel,
// UnloadVoiceModel, and inference synchronize internally via Arc<Session> and internal locks,
// so they share RLock while Close() acquires the exclusive Lock.
type Synthesizer struct {
	synthMu sync.RWMutex
	synth   *C.struct_VoicevoxSynthesizer
	ojt     *C.struct_OpenJtalkRc
	closed  bool
}

var (
	_ Engine                      = (*Synthesizer)(nil)
	_ BorrowedEngine              = (*Synthesizer)(nil)
	_ StreamingPCMEngine          = (*Synthesizer)(nil)
	_ ScheduledStreamingPCMEngine = (*Synthesizer)(nil)
)

// NewSynthesizer loads ONNX Runtime (process singleton), opens the Open JTalk dictionary,
// and initializes a CPU-mode VoicevoxSynthesizer with an explicit thread count.
func NewSynthesizer(cfg Config) (*Synthesizer, error) {
	ortPath := cfg.OnnxRuntimePath
	if ortPath == "" {
		ortPath = DefaultOnnxRuntimePath
	}
	dicDir := cfg.OpenJtalkDicDir
	if dicDir == "" {
		dicDir = DefaultOpenJtalkDicDir
	}
	threads := cfg.CPUNumThreads
	if threads == 0 {
		threads = DefaultCPUNumThreads
	}

	cOrtPath := C.CString(ortPath)
	defer C.free(unsafe.Pointer(cOrtPath))

	ortOpts := C.voicevox_make_default_load_onnxruntime_options()
	ortOpts.filename = cOrtPath

	var ort *C.struct_VoicevoxOnnxruntime
	if rc := C.voicevox_onnxruntime_load_once(ortOpts, &ort); rc != C.VOICEVOX_RESULT_OK {
		return nil, fmt.Errorf("load onnxruntime (%s): %w", ortPath, resultError(rc))
	}

	cDicDir := C.CString(dicDir)
	defer C.free(unsafe.Pointer(cDicDir))

	var ojt *C.struct_OpenJtalkRc
	if rc := C.voicevox_open_jtalk_rc_new(cDicDir, &ojt); rc != C.VOICEVOX_RESULT_OK {
		return nil, fmt.Errorf("load open_jtalk dict (%s): %w", dicDir, resultError(rc))
	}

	initOpts := C.voicevox_make_default_initialize_options()
	initOpts.acceleration_mode = C.VOICEVOX_ACCELERATION_MODE_CPU
	initOpts.cpu_num_threads = C.uint16_t(threads)

	var synth *C.struct_VoicevoxSynthesizer
	if rc := C.voicevox_synthesizer_new(ort, ojt, initOpts, &synth); rc != C.VOICEVOX_RESULT_OK {
		C.voicevox_open_jtalk_rc_delete(ojt)
		return nil, fmt.Errorf("create synthesizer: %w", resultError(rc))
	}

	return &Synthesizer{
		synth: synth,
		ojt:   ojt,
	}, nil
}

// InspectVoiceModelFile opens a .vvm ZIP header, reads its 16-byte UUID and metas JSON,
// and immediately closes the file handle without loading weights into ONNX memory.
func InspectVoiceModelFile(path string) (ModelID, string, error) {
	var id ModelID
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var model *C.struct_VoicevoxVoiceModelFile
	if rc := C.voicevox_voice_model_file_open(cPath, &model); rc != C.VOICEVOX_RESULT_OK {
		return id, "", fmt.Errorf("open vvm %s: %w", path, resultError(rc))
	}
	defer C.voicevox_voice_model_file_delete(model)

	C.vv_model_file_id(model, (*C.uint8_t)(unsafe.Pointer(&id[0])))

	metasPtr := C.voicevox_voice_model_file_create_metas_json(model)
	if metasPtr == nil {
		return id, "", fmt.Errorf("read metas json from %s: returned NULL", path)
	}
	defer C.voicevox_string_free(metasPtr)

	return id, C.GoString(metasPtr), nil
}

// Version returns the static voicevox_core version string (never freed).
func (s *Synthesizer) Version() string {
	return C.GoString(C.voicevox_get_version())
}

// LoadVoiceModel loads a .vvm file into the synthesizer under a shared read lock
// (voicevox_core builds ONNX sessions outside its internal mutex and synchronizes map insertion)
// and immediately closes its file handle.
func (s *Synthesizer) LoadVoiceModel(path string) (ModelID, error) {
	var id ModelID
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var model *C.struct_VoicevoxVoiceModelFile
	if rc := C.voicevox_voice_model_file_open(cPath, &model); rc != C.VOICEVOX_RESULT_OK {
		return id, fmt.Errorf("open vvm %s: %w", path, resultError(rc))
	}
	// Guarantee the .vvm file handle is closed promptly even on panic or error.
	defer func() {
		if model != nil {
			C.voicevox_voice_model_file_delete(model)
		}
	}()

	C.vv_model_file_id(model, (*C.uint8_t)(unsafe.Pointer(&id[0])))

	s.synthMu.RLock()
	if s.closed {
		s.synthMu.RUnlock()
		return id, ErrClosed
	}
	opts := C.voicevox_make_default_load_voice_model_options()
	opts.on_existing = C.VOICEVOX_ON_EXISTING_VOICE_MODEL_ID_SKIP
	rc := C.voicevox_synthesizer_load_voice_model(s.synth, model, opts)
	s.synthMu.RUnlock()

	// Close the .vvm FD immediately after loading weights.
	C.voicevox_voice_model_file_delete(model)
	model = nil

	if rc != C.VOICEVOX_RESULT_OK {
		return id, fmt.Errorf("load vvm %s: %w", path, resultError(rc))
	}
	return id, nil
}

// UnloadVoiceModel unloads a voice model from the synthesizer under a shared read lock.
// voicevox_core removes the model under its internal mutex and drops Arc<Session> outside it,
// allowing concurrent inference on other loaded models without stalling.
func (s *Synthesizer) UnloadVoiceModel(id ModelID) error {
	s.synthMu.RLock()
	defer s.synthMu.RUnlock()

	if s.closed {
		return ErrClosed
	}
	if rc := C.vv_unload_voice_model(s.synth, (*C.uint8_t)(unsafe.Pointer(&id[0]))); rc != C.VOICEVOX_RESULT_OK {
		return fmt.Errorf("unload model %s: %w", id.String(), resultError(rc))
	}
	return nil
}

// IsLoadedVoiceModel reports whether the given model ID is currently loaded.
func (s *Synthesizer) IsLoadedVoiceModel(id ModelID) bool {
	s.synthMu.RLock()
	defer s.synthMu.RUnlock()

	if s.closed {
		return false
	}
	return bool(C.vv_is_loaded_voice_model(s.synth, (*C.uint8_t)(unsafe.Pointer(&id[0]))))
}

// CreateAudioQuery creates an AudioQuery JSON payload for text and styleID.
func (s *Synthesizer) CreateAudioQuery(text string, styleID uint32) ([]byte, error) {
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	s.synthMu.RLock()
	defer s.synthMu.RUnlock()

	if s.closed {
		return nil, ErrClosed
	}

	var outJSON *C.char
	if rc := C.voicevox_synthesizer_create_audio_query(s.synth, cText, C.VoicevoxStyleId(styleID), &outJSON); rc != C.VOICEVOX_RESULT_OK {
		return nil, resultError(rc)
	}
	if outJSON == nil {
		return nil, fmt.Errorf("create_audio_query returned NULL")
	}
	defer C.voicevox_string_free(outJSON)

	n := C.strlen(outJSON)
	if n == 0 {
		return []byte{}, nil
	}
	return C.GoBytes(unsafe.Pointer(outJSON), C.int(n)), nil
}

// Synthesis synthesizes WAV bytes from an AudioQuery JSON payload.
func (s *Synthesizer) Synthesis(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error) {
	return cloneFromWith(func(fn func([]byte) error) error {
		return s.SynthesisWith(audioQueryJSON, styleID, enableInterrogativeUpspeak, fn)
	})
}

// SynthesisWith synthesizes WAV bytes from an AudioQuery JSON payload and lends the native buffer
// directly to fn without copying. Callers MUST NOT retain references to wav after fn returns.
func (s *Synthesizer) SynthesisWith(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool, fn func(wav []byte) error) error {
	qBuf := nulTerminatedBytes(audioQueryJSON)
	cQuery := (*C.char)(unsafe.Pointer(&qBuf[0]))

	s.synthMu.RLock()
	if s.closed {
		s.synthMu.RUnlock()
		return ErrClosed
	}

	opts := C.voicevox_make_default_synthesis_options()
	opts.enable_interrogative_upspeak = C.bool(enableInterrogativeUpspeak)

	var outLen C.uintptr_t
	var outWav *C.uint8_t
	rc := C.voicevox_synthesizer_synthesis(s.synth, cQuery, C.VoicevoxStyleId(styleID), opts, &outLen, &outWav)
	runtime.KeepAlive(qBuf)
	s.synthMu.RUnlock()

	if rc != C.VOICEVOX_RESULT_OK {
		return resultError(rc)
	}
	return borrowAndFreeVoicevoxBytes(outWav, outLen, fn)
}

// TTS synthesizes WAV bytes directly from text and styleID.
func (s *Synthesizer) TTS(text string, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error) {
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	s.synthMu.RLock()
	if s.closed {
		s.synthMu.RUnlock()
		return nil, ErrClosed
	}

	opts := C.voicevox_make_default_tts_options()
	opts.enable_interrogative_upspeak = C.bool(enableInterrogativeUpspeak)

	var outLen C.uintptr_t
	var outWav *C.uint8_t
	rc := C.voicevox_synthesizer_tts(s.synth, cText, C.VoicevoxStyleId(styleID), opts, &outLen, &outWav)
	s.synthMu.RUnlock()

	if rc != C.VOICEVOX_RESULT_OK {
		return nil, resultError(rc)
	}
	return cloneFromWith(func(fn func([]byte) error) error {
		return borrowAndFreeVoicevoxBytes(outWav, outLen, fn)
	})
}

// RenderPCM computes intermediate audio features and renders raw 24 kHz 16-bit LE mono PCM.
func (s *Synthesizer) RenderPCM(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error) {
	return cloneFromWith(func(fn func([]byte) error) error {
		return s.RenderPCMWith(context.Background(), audioQueryJSON, styleID, enableInterrogativeUpspeak, fn)
	})
}

// RenderPCMWith computes intermediate audio features and lends raw 24 kHz 16-bit LE mono PCM
// directly to fn without copying. Callers MUST NOT retain references to pcm after fn returns.
func (s *Synthesizer) RenderPCMWith(ctx context.Context, audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool, fn func(pcm []byte) error) error {
	return s.RenderPCMStreamWith(ctx, audioQueryJSON, styleID, enableInterrogativeUpspeak, 0, 0, func(pcm []byte, _ bool) error {
		return fn(pcm)
	})
}

// RenderPCMStreamWith computes VoicevoxAudioFeature once and progressively renders
// [pos, end) frame slices (using firstChunkFrames on the first slice if > 0, and
// nextChunkFrames on subsequent slices) into raw 24 kHz 16-bit LE mono PCM,
// lending each C-allocated output buffer directly to fn without copying.
// lastSlice is true on the final slice for the AudioQuery.
// Callers MUST NOT retain references to pcm after fn returns.
func (s *Synthesizer) RenderPCMStreamWith(
	ctx context.Context,
	audioQueryJSON []byte,
	styleID uint32,
	enableInterrogativeUpspeak bool,
	firstChunkFrames int,
	nextChunkFrames int,
	fn func(pcm []byte, lastSlice bool) error,
) error {
	var schedule []int
	if firstChunkFrames > 0 || nextChunkFrames > 0 {
		schedule = []int{firstChunkFrames, nextChunkFrames}
	}
	return s.RenderPCMStreamScheduledWith(ctx, audioQueryJSON, styleID, enableInterrogativeUpspeak, schedule, 0, fn)
}

// RenderPCMStreamScheduledWith computes VoicevoxAudioFeature once and progressively renders
// frame slices according to sliceSchedule (e.g. [45, 78, 150, 195]) with optional tailAbsorb
// (capped at 16 frames on slice 0 so TTFB remains sharp).
func (s *Synthesizer) RenderPCMStreamScheduledWith(
	ctx context.Context,
	audioQueryJSON []byte,
	styleID uint32,
	enableInterrogativeUpspeak bool,
	sliceSchedule []int,
	tailAbsorb int,
	fn func(pcm []byte, lastSlice bool) error,
) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	qBuf := nulTerminatedBytes(audioQueryJSON)
	cQuery := (*C.char)(unsafe.Pointer(&qBuf[0]))

	s.synthMu.RLock()
	if s.closed {
		s.synthMu.RUnlock()
		return ErrClosed
	}

	opts := C.voicevox_make_default_synthesis_options()
	opts.enable_interrogative_upspeak = C.bool(enableInterrogativeUpspeak)

	var feat *C.struct_VoicevoxAudioFeature
	rc := C.voicevox_synthesizer_create_audio_feature(s.synth, cQuery, C.VoicevoxStyleId(styleID), opts, &feat)
	runtime.KeepAlive(qBuf)
	s.synthMu.RUnlock()

	if rc != C.VOICEVOX_RESULT_OK {
		return resultError(rc)
	}
	if feat == nil {
		return fmt.Errorf("create_audio_feature returned NULL")
	}
	defer C.voicevox_audio_feature_delete(feat)

	totalFrames := int(C.voicevox_audio_feature_len(feat))
	if totalFrames == 0 {
		return fn(nil, true)
	}

	sliceIdx := 0
	for pos := 0; pos < totalFrames; {
		if err := ctx.Err(); err != nil {
			return err
		}

		step := 0
		if len(sliceSchedule) > 0 {
			idx := sliceIdx
			if idx >= len(sliceSchedule) {
				idx = len(sliceSchedule) - 1
			}
			step = sliceSchedule[idx]
		}
		if step <= 0 {
			step = totalFrames - pos
		}
		remaining := totalFrames - pos
		absorb := tailAbsorb
		if sliceIdx == 0 && absorb > 16 {
			absorb = 16
		}
		end := pos + step
		if end >= totalFrames || (absorb > 0 && remaining <= step+absorb) {
			end = totalFrames
		}
		lastSlice := end >= totalFrames

		var slice C.struct_VoicevoxAudioFeatureSlice
		if rc := C.voicevox_audio_feature_slice(
			feat,
			C.uintptr_t(pos),
			C.uintptr_t(end),
			C.bool(false),
			C.bool(true),
			C.bool(false),
			&slice,
		); rc != C.VOICEVOX_RESULT_OK {
			return resultError(rc)
		}

		s.synthMu.RLock()
		if s.closed {
			s.synthMu.RUnlock()
			return ErrClosed
		}
		var outLen C.uintptr_t
		var outPCM *C.uint8_t
		rc = C.voicevox_synthesizer_render(s.synth, slice, &outLen, &outPCM)
		s.synthMu.RUnlock()

		if rc != C.VOICEVOX_RESULT_OK {
			return resultError(rc)
		}
		if err := borrowAndFreeVoicevoxBytes(outPCM, outLen, func(pcm []byte) error {
			return fn(pcm, lastSlice)
		}); err != nil {
			return err
		}
		pos = end
		sliceIdx++
	}

	return nil
}

// Close releases the synthesizer and OpenJtalkRc resources. The ONNX Runtime singleton is never freed.
func (s *Synthesizer) Close() error {
	s.synthMu.Lock()
	defer s.synthMu.Unlock()

	if s.closed {
		return nil
	}
	s.closed = true

	if s.synth != nil {
		C.voicevox_synthesizer_delete(s.synth)
		s.synth = nil
	}
	if s.ojt != nil {
		C.voicevox_open_jtalk_rc_delete(s.ojt)
		s.ojt = nil
	}
	return nil
}

func nulTerminatedBytes(b []byte) []byte {
	buf := make([]byte, len(b)+1)
	copy(buf, b)
	buf[len(b)] = 0
	return buf
}

func cloneFromWith(borrow func(func([]byte) error) error) ([]byte, error) {
	var out []byte
	err := borrow(func(b []byte) error {
		if len(b) == 0 {
			out = []byte{}
			return nil
		}
		out = bytes.Clone(b)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func borrowAndFreeVoicevoxBytes(ptr *C.uint8_t, length C.uintptr_t, fn func([]byte) error) error {
	if C.vv_is_empty_bytes(ptr) {
		return fn(nil)
	}
	defer C.voicevox_bytes_free(ptr)
	if length == 0 {
		return fn(nil)
	}
	return fn(unsafe.Slice((*byte)(unsafe.Pointer(ptr)), int(length)))
}

// resultError translates a VoicevoxResultCode using voicevox_error_result_to_message,
// which returns a static Rust CStr that MUST NOT be passed to voicevox_string_free.
func resultError(rc C.VoicevoxResultCode) error {
	msg := C.GoString(C.voicevox_error_result_to_message(rc))
	return &CoreError{
		Code:    int32(rc),
		Message: msg,
	}
}
