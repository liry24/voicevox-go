package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/version"
)

type stubEngine struct {
	mu              sync.Mutex
	idByPath        map[string]core.ModelID
	loaded          map[core.ModelID]bool
	seenQueries     []string
	seenSyntheses   []string
	synthesisChunks int
}

func (e *stubEngine) Version() string { return "0.17.1" }

func (e *stubEngine) LoadVoiceModel(path string) (core.ModelID, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	id, ok := e.idByPath[path]
	if !ok {
		return core.ModelID{}, fmt.Errorf("missing vvm %s", path)
	}
	e.loaded[id] = true
	return id, nil
}

func (e *stubEngine) UnloadVoiceModel(id core.ModelID) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	delete(e.loaded, id)
	return nil
}

func (e *stubEngine) IsLoadedVoiceModel(id core.ModelID) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.loaded[id]
}

func (e *stubEngine) CreateAudioQuery(text string, _ uint32) ([]byte, error) {
	e.mu.Lock()
	e.seenQueries = append(e.seenQueries, text)
	e.mu.Unlock()
	return json.Marshal(map[string]any{
		"accent_phrases":     []any{},
		"speedScale":         1.0,
		"pitchScale":         0.0,
		"intonationScale":    1.0,
		"volumeScale":        1.0,
		"prePhonemeLength":   0.1,
		"postPhonemeLength":  0.1,
		"outputSamplingRate": 24000,
		"outputStereo":       false,
	})
}

func (e *stubEngine) Synthesis(audioQueryJSON []byte, _ uint32, _ bool) ([]byte, error) {
	e.mu.Lock()
	e.seenSyntheses = append(e.seenSyntheses, string(audioQueryJSON))
	e.synthesisChunks++
	e.mu.Unlock()
	// Emit 500 samples (1000 bytes) of 24kHz mono PCM so Opus encoder tests multi-frame + padding.
	pcm := make([]byte, 1000)
	for i := 0; i < 500; i++ {
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(i))
	}
	return EncodeWAV24kMono(pcm), nil
}

func (e *stubEngine) TTS(text string, styleID uint32, upspeak bool) ([]byte, error) {
	q, _ := e.CreateAudioQuery(text, styleID)
	return e.Synthesis(q, styleID, upspeak)
}

func (e *stubEngine) RenderPCM(query []byte, styleID uint32, upspeak bool) ([]byte, error) {
	wav, err := e.Synthesis(query, styleID, upspeak)
	if err != nil {
		return nil, err
	}
	pcm, _, _, _, err := ExtractPCMFromWAV(wav)
	return pcm, err
}

func (e *stubEngine) Close() error { return nil }

type stubReclaimer struct {
	purgeCount int
}

func (r *stubReclaimer) Purge() error                   { r.purgeCount++; return nil }
func (r *stubReclaimer) DropPageCache(string) error     { return nil }
func (r *stubReclaimer) CurrentRSSMB() (float64, error) { return 42.5, nil }

type stubOpusEncoder struct {
	bitrate int
}

func (e *stubOpusEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	return opus.EncodeLengthPrefixed(pcm, func(samples []int16) ([]byte, error) {
		return []byte{0x01, 0x02, byte(e.bitrate / 1000)}, nil
	})
}

func (e *stubOpusEncoder) Close() error { return nil }

func setupTestServer(t *testing.T, apiKey string) (*httptest.Server, *stubEngine, *pool.Pool) {
	t.Helper()
	dir := t.TempDir()
	p0 := filepath.Join(dir, "0.vvm")
	if err := os.WriteFile(p0, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	id0, _ := core.ParseModelID("11111111-1111-1111-1111-111111111111")

	cat, err := catalog.ScanDir(dir, catalog.InspectorFunc(func(string) (core.ModelID, string, error) {
		return id0, `[{
			"name": "ずんだもん",
			"order": 1,
			"speaker_uuid": "388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
			"version": "0.17.0",
			"styles": [
				{"name": "ノーマル", "id": 3, "order": 0, "type": "streaming_talk"}
			]
		}]`, nil
	}))
	if err != nil {
		t.Fatal(err)
	}

	eng := &stubEngine{
		idByPath: map[string]core.ModelID{p0: id0},
		loaded:   make(map[core.ModelID]bool),
	}
	rec := &stubReclaimer{}
	p := pool.New(cat, eng, rec, pool.DefaultConfig())
	t.Cleanup(func() { _ = p.Close() })

	h := NewHandler(Deps{
		Catalog:       cat,
		Pool:          p,
		Engine:        eng,
		Reclaimer:     rec,
		APIKey:        apiKey,
		MaxChunkRunes: 20,
		OpusFactory: func(bitrate int) (opus.Encoder, error) {
			return &stubOpusEncoder{bitrate: bitrate}, nil
		},
	})
	ts := httptest.NewServer(h)
	t.Cleanup(ts.Close)
	return ts, eng, p
}

func TestSurfaceAAndSurfaceB(t *testing.T) {
	ts, eng, _ := setupTestServer(t, "")

	// 1. /speakers works with 0 VVMs loaded in RAM.
	resp, err := http.Get(ts.URL + "/speakers")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /speakers status = %d", resp.StatusCode)
	}
	var speakers []catalog.Speaker
	if err := json.NewDecoder(resp.Body).Decode(&speakers); err != nil {
		t.Fatal(err)
	}
	if len(speakers) != 1 || speakers[0].Styles[0].ID != 3 {
		t.Fatalf("unexpected speakers: %+v", speakers)
	}

	// 2. /v1/status starts at 0 loaded slots.
	stResp, err := http.Get(ts.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	defer stResp.Body.Close()
	var st statusResponse
	if err := json.NewDecoder(stResp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	if st.LoadedSlots != 0 || st.CatalogVVMs != 1 {
		t.Fatalf("unexpected initial status: %+v", st)
	}

	// 3. /speaker_info + /engine_manifest + /core_versions.
	for _, path := range []string{
		"/core_versions",
		"/engine_manifest",
		"/speaker_info?speaker_uuid=388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
	} {
		r, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		r.Body.Close()
		if r.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status = %d", path, r.StatusCode)
		}
	}

	// 4. /is_initialized_speaker false -> /initialize_speaker -> true.
	isInitResp, _ := http.Get(ts.URL + "/is_initialized_speaker?speaker=3")
	var initialized bool
	_ = json.NewDecoder(isInitResp.Body).Decode(&initialized)
	isInitResp.Body.Close()
	if initialized {
		t.Fatal("expected speaker 3 uninitialized initially")
	}

	initResp, _ := http.Post(ts.URL+"/initialize_speaker?speaker=3", "", nil)
	initResp.Body.Close()
	if initResp.StatusCode != http.StatusNoContent {
		t.Fatalf("POST /initialize_speaker status = %d, want 204", initResp.StatusCode)
	}

	isInitResp2, _ := http.Get(ts.URL + "/is_initialized_speaker?speaker=3")
	_ = json.NewDecoder(isInitResp2.Body).Decode(&initialized)
	isInitResp2.Body.Close()
	if !initialized {
		t.Fatal("expected speaker 3 initialized after /initialize_speaker")
	}

	// 5. Surface A /audio_query + /synthesis (enforces 24000 Hz mono even if client passes 48000 stereo).
	aqResp, err := http.Post(ts.URL+"/audio_query?text=こんにちは&speaker=3", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	aqBytes, _ := io.ReadAll(aqResp.Body)
	aqResp.Body.Close()
	if aqResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /audio_query status = %d", aqResp.StatusCode)
	}

	var aqMap map[string]any
	_ = json.Unmarshal(aqBytes, &aqMap)
	aqMap["outputSamplingRate"] = 48000
	aqMap["outputStereo"] = true
	modifiedAQ, _ := json.Marshal(aqMap)

	synResp, err := http.Post(ts.URL+"/synthesis?speaker=3", "application/json", bytes.NewReader(modifiedAQ))
	if err != nil {
		t.Fatal(err)
	}
	synWAV, _ := io.ReadAll(synResp.Body)
	synResp.Body.Close()
	if synResp.StatusCode != http.StatusOK || synResp.Header.Get("Content-Type") != "audio/wav" {
		t.Fatalf("POST /synthesis failed: status=%d ct=%s", synResp.StatusCode, synResp.Header.Get("Content-Type"))
	}
	if _, sr, ch, _, err := ExtractPCMFromWAV(synWAV); err != nil || sr != 24000 || ch != 1 {
		t.Fatalf("unexpected /synthesis wav metadata: sr=%d ch=%d err=%v", sr, ch, err)
	}
	if !strings.Contains(eng.seenSyntheses[0], `"outputSamplingRate":24000`) || !strings.Contains(eng.seenSyntheses[0], `"outputStereo":false`) {
		t.Fatalf("expected 24kHz mono override in /synthesis, got %s", eng.seenSyntheses[0])
	}

	// 6. Surface B /v1/tts with length_prefixed_opus & chunking (MaxChunkRunes=20).
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.seenSyntheses = nil
	eng.synthesisChunks = 0
	eng.mu.Unlock()

	ttsPayload := `{"text":"これはテスト文です。二番目の文も続けます。","style_id":3,"pre_phoneme_length":0.25,"post_phoneme_length":0.35,"opus_bitrate":48000}`
	ttsResp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(ttsPayload))
	if err != nil {
		t.Fatal(err)
	}
	opusBody, _ := io.ReadAll(ttsResp.Body)
	ttsResp.Body.Close()
	if ttsResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/tts status = %d, body = %s", ttsResp.StatusCode, string(opusBody))
	}
	if ct := ttsResp.Header.Get("Content-Type"); ct != "application/x-length-prefixed-opus" {
		t.Fatalf("unexpected Content-Type: %q", ct)
	}
	if eng.synthesisChunks != 2 {
		t.Fatalf("expected 2 synthesized chunks, got %d", eng.synthesisChunks)
	}
	// First chunk gets pre=0.25, post=0; second chunk gets pre=0, post=0.35.
	if !strings.Contains(eng.seenSyntheses[0], `"prePhonemeLength":0.25`) || !strings.Contains(eng.seenSyntheses[0], `"postPhonemeLength":0`) {
		t.Fatalf("chunk 0 phoneme lengths wrong: %s", eng.seenSyntheses[0])
	}
	if !strings.Contains(eng.seenSyntheses[1], `"prePhonemeLength":0`) || !strings.Contains(eng.seenSyntheses[1], `"postPhonemeLength":0.35`) {
		t.Fatalf("chunk 1 phoneme lengths wrong: %s", eng.seenSyntheses[1])
	}
	// 2 chunks * 1000 bytes = 2000 bytes = 2 full + 1 padded frames? Wait: 2000/960 = 2.08 -> 3 Opus frames * (4 + 3) = 21 bytes.
	if len(opusBody) != 21 {
		t.Fatalf("expected 21-byte length-prefixed opus stream, got %d", len(opusBody))
	}

	// 7. Surface B /v1/tts with output_format=wav.
	wavPayload := `{"text":"こんにちは","style_id":3,"output_format":"wav"}`
	wavResp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(wavPayload))
	if err != nil {
		t.Fatal(err)
	}
	wavBody, _ := io.ReadAll(wavResp.Body)
	wavResp.Body.Close()
	if wavResp.StatusCode != http.StatusOK || wavResp.Header.Get("Content-Type") != "audio/wav" {
		t.Fatalf("POST /v1/tts wav failed: status=%d ct=%s", wavResp.StatusCode, wavResp.Header.Get("Content-Type"))
	}
	if _, sr, ch, bps, err := ExtractPCMFromWAV(wavBody); err != nil || sr != 24000 || ch != 1 || bps != 16 {
		t.Fatalf("unexpected wav output: sr=%d ch=%d bps=%d err=%v", sr, ch, bps, err)
	}

	// 8. Surface B /v1/unload + /v1/prewarm.
	unloadResp, err := http.Post(ts.URL+"/v1/unload", "application/json", strings.NewReader(`{"all":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var unloadRes pool.UnloadResult
	_ = json.NewDecoder(unloadResp.Body).Decode(&unloadRes)
	unloadResp.Body.Close()
	if unloadResp.StatusCode != http.StatusOK || len(unloadRes.Unloaded) != 1 {
		t.Fatalf("POST /v1/unload unexpected: status=%d res=%+v", unloadResp.StatusCode, unloadRes)
	}

	preResp, err := http.Post(ts.URL+"/v1/prewarm", "application/json", strings.NewReader(`{"style_ids":[3],"unclaimed":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var preRes prewarmResponse
	_ = json.NewDecoder(preResp.Body).Decode(&preRes)
	preResp.Body.Close()
	if preResp.StatusCode != http.StatusOK || len(preRes.Results) != 1 || preRes.Results[0].Status != "loaded" || !preRes.Results[0].Unclaimed {
		t.Fatalf("POST /v1/prewarm unexpected: status=%d res=%+v", preResp.StatusCode, preRes)
	}
}

func TestBearerAuthentication(t *testing.T) {
	ts, _, _ := setupTestServer(t, "secret-token")

	// /version must be accessible without Authorization header.
	vResp, err := http.Get(ts.URL + "/version")
	if err != nil {
		t.Fatal(err)
	}
	var ver string
	_ = json.NewDecoder(vResp.Body).Decode(&ver)
	vResp.Body.Close()
	if vResp.StatusCode != http.StatusOK || ver != version.Version {
		t.Fatalf("GET /version = (%d, %q), want (200, %q)", vResp.StatusCode, ver, version.Version)
	}

	// Unauthenticated /speakers -> 401.
	unauthResp, _ := http.Get(ts.URL + "/speakers")
	unauthResp.Body.Close()
	if unauthResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without bearer token, got %d", unauthResp.StatusCode)
	}

	// Wrong bearer token -> 401.
	reqWrong, _ := http.NewRequest(http.MethodGet, ts.URL+"/v1/status", nil)
	reqWrong.Header.Set("Authorization", "Bearer wrong")
	wrongResp, _ := http.DefaultClient.Do(reqWrong)
	wrongResp.Body.Close()
	if wrongResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for wrong token, got %d", wrongResp.StatusCode)
	}

	// Correct bearer token -> 200.
	reqOK, _ := http.NewRequest(http.MethodGet, ts.URL+"/v1/status", nil)
	reqOK.Header.Set("Authorization", "Bearer secret-token")
	okResp, _ := http.DefaultClient.Do(reqOK)
	okResp.Body.Close()
	if okResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid bearer token, got %d", okResp.StatusCode)
	}
}
