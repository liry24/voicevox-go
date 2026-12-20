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
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/liry24/voicevox-go/internal/mem"
)

const (
	defaultOnnxRuntimePath = "/usr/local/lib/libvoicevox_onnxruntime.so.1.23.2"
	defaultCPUNumThreads   = 2
)

// Synthesizer wraps voicevox_core's VoicevoxSynthesizer with an RWMutex guarding
// against the Rust TOCTOU race between ids_for and run_session during model unload.
type Synthesizer struct {
	synthMu sync.RWMutex
	synth   *C.struct_VoicevoxSynthesizer
	ojt     *C.struct_OpenJtalkRc
	closed  bool
}

var (
	_ Engine         = (*Synthesizer)(nil)
	_ BorrowedEngine = (*Synthesizer)(nil)
)

// NewSynthesizer loads ONNX Runtime (process singleton), opens the Open JTalk dictionary,
// and initializes a CPU-mode VoicevoxSynthesizer with an explicit thread count.
func NewSynthesizer(cfg Config) (*Synthesizer, error) {
	ortPath := cfg.OnnxRuntimePath
	if ortPath == "" {
		ortPath = defaultOnnxRuntimePath
	}
	threads := cfg.CPUNumThreads
	if threads == 0 {
		threads = defaultCPUNumThreads
	}

	cOrtPath := C.CString(ortPath)
	defer C.free(unsafe.Pointer(cOrtPath))

	ortOpts := C.voicevox_make_default_load_onnxruntime_options()
	ortOpts.filename = cOrtPath

	var ort *C.struct_VoicevoxOnnxruntime
	if rc := C.voicevox_onnxruntime_load_once(ortOpts, &ort); rc != C.VOICEVOX_RESULT_OK {
		return nil, fmt.Errorf("load onnxruntime (%s): %w", ortPath, resultError(rc))
	}

	cDicDir := C.CString(cfg.OpenJtalkDicDir)
	defer C.free(unsafe.Pointer(cDicDir))

	var ojt *C.struct_OpenJtalkRc
	if rc := C.voicevox_open_jtalk_rc_new(cDicDir, &ojt); rc != C.VOICEVOX_RESULT_OK {
		return nil, fmt.Errorf("load open_jtalk dict (%s): %w", cfg.OpenJtalkDicDir, resultError(rc))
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
// (voicevox_core builds ONNX sessions outside its internal mutex and synchronizes map insertion),
// immediately closes its file handle, and drops its OS page cache.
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

	// Close the .vvm FD immediately after loading weights, then drop page cache.
	C.voicevox_voice_model_file_delete(model)
	model = nil
	_ = mem.DropPageCache(path)

	if rc != C.VOICEVOX_RESULT_OK {
		return id, fmt.Errorf("load vvm %s: %w", path, resultError(rc))
	}
	return id, nil
}

// UnloadVoiceModel unloads a voice model from the synthesizer under an exclusive write lock.
func (s *Synthesizer) UnloadVoiceModel(id ModelID) error {
	s.synthMu.Lock()
	defer s.synthMu.Unlock()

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
	var out []byte
	err := s.SynthesisWith(audioQueryJSON, styleID, enableInterrogativeUpspeak, func(wav []byte) error {
		if len(wav) == 0 {
			out = []byte{}
			return nil
		}
		out = bytes.Clone(wav)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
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
	defer s.synthMu.RUnlock()

	if s.closed {
		return nil, ErrClosed
	}

	opts := C.voicevox_make_default_tts_options()
	opts.enable_interrogative_upspeak = C.bool(enableInterrogativeUpspeak)

	var outLen C.uintptr_t
	var outWav *C.uint8_t
	if rc := C.voicevox_synthesizer_tts(s.synth, cText, C.VoicevoxStyleId(styleID), opts, &outLen, &outWav); rc != C.VOICEVOX_RESULT_OK {
		return nil, resultError(rc)
	}
	return copyAndFreeVoicevoxBytes(outWav, outLen), nil
}

// RenderPCM computes intermediate audio features and renders raw 24 kHz 16-bit LE mono PCM.
func (s *Synthesizer) RenderPCM(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool) ([]byte, error) {
	var out []byte
	err := s.RenderPCMWith(audioQueryJSON, styleID, enableInterrogativeUpspeak, func(pcm []byte) error {
		if len(pcm) == 0 {
			out = []byte{}
			return nil
		}
		out = bytes.Clone(pcm)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// RenderPCMWith computes intermediate audio features and lends raw 24 kHz 16-bit LE mono PCM
// directly to fn without copying. Callers MUST NOT retain references to pcm after fn returns.
func (s *Synthesizer) RenderPCMWith(audioQueryJSON []byte, styleID uint32, enableInterrogativeUpspeak bool, fn func(pcm []byte) error) error {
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
	if rc != C.VOICEVOX_RESULT_OK {
		s.synthMu.RUnlock()
		return resultError(rc)
	}

	slice := C.voicevox_audio_feature_slice_new(feat, C.bool(true), C.bool(false))
	var outLen C.uintptr_t
	var outPCM *C.uint8_t
	rc = C.voicevox_synthesizer_render(s.synth, slice, &outLen, &outPCM)
	C.voicevox_audio_feature_delete(feat)
	s.synthMu.RUnlock()

	if rc != C.VOICEVOX_RESULT_OK {
		return resultError(rc)
	}
	return borrowAndFreeVoicevoxBytes(outPCM, outLen, fn)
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

func copyAndFreeVoicevoxBytes(ptr *C.uint8_t, length C.uintptr_t) []byte {
	if C.vv_is_empty_bytes(ptr) {
		return []byte{}
	}
	defer C.voicevox_bytes_free(ptr)
	if length == 0 {
		return []byte{}
	}
	return C.GoBytes(unsafe.Pointer(ptr), C.int(length))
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
