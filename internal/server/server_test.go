package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/audio"
	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/version"
)

type stubEngine struct {
	mu                 sync.Mutex
	idByPath           map[string]core.ModelID
	loaded             map[core.ModelID]bool
	seenQueries        []string
	seenSyntheses      []string
	renderPCMCalls     int
	synthesisCalls     int
	renderPCMErr       error
	onCreateAudioQuery func(callIndex int)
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
	idx := len(e.seenQueries)
	e.seenQueries = append(e.seenQueries, text)
	cb := e.onCreateAudioQuery
	e.mu.Unlock()
	if cb != nil {
		cb(idx)
	}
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

func emitStubPCM() []byte {
	// Emit 500 samples (1000 bytes) of 24kHz mono PCM so Opus encoder tests multi-frame + padding.
	pcm := make([]byte, 1000)
	for i := 0; i < 500; i++ {
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(i))
	}
	return pcm
}

func (e *stubEngine) Synthesis(audioQueryJSON []byte, _ uint32, _ bool) ([]byte, error) {
	e.mu.Lock()
	e.seenSyntheses = append(e.seenSyntheses, string(audioQueryJSON))
	e.synthesisCalls++
	e.mu.Unlock()
	return audio.EncodeWAV24kMono(emitStubPCM()), nil
}

func (e *stubEngine) TTS(text string, styleID uint32, upspeak bool) ([]byte, error) {
	q, _ := e.CreateAudioQuery(text, styleID)
	return e.Synthesis(q, styleID, upspeak)
}

func (e *stubEngine) RenderPCM(query []byte, _ uint32, _ bool) ([]byte, error) {
	e.mu.Lock()
	if e.renderPCMErr != nil {
		err := e.renderPCMErr
		e.mu.Unlock()
		return nil, err
	}
	e.seenSyntheses = append(e.seenSyntheses, string(query))
	e.renderPCMCalls++
	e.mu.Unlock()
	return emitStubPCM(), nil
}

func (e *stubEngine) Close() error { return nil }

type stubReclaimer struct {
	purgeCount          int
	purgeAllocatorCount int
}

func (r *stubReclaimer) Purge() error                   { r.purgeCount++; return nil }
func (r *stubReclaimer) PurgeAllocator() error          { r.purgeAllocatorCount++; return nil }
func (r *stubReclaimer) DropPageCache(string) error     { return nil }
func (r *stubReclaimer) CurrentRSSMB() (float64, error) { return 42.5, nil }
func (r *stubReclaimer) Allocator() string              { return "jemalloc" }

type stubOpusEncoder struct {
	bitrate    int
	resetCalls atomic.Int32
	closeCalls atomic.Int32
}

func (e *stubOpusEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	return opus.EncodeLengthPrefixed(pcm, func(samples []int16) ([]byte, error) {
		return []byte{0x01, 0x02, byte(e.bitrate / 1000)}, nil
	})
}

func (e *stubOpusEncoder) EncodeFrameAppend(dst []byte, samples []int16) ([]byte, error) {
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], 3)
	dst = append(dst, lenBuf[:]...)
	return append(dst, 0x01, 0x02, byte(e.bitrate/1000)), nil
}

func (e *stubOpusEncoder) Reset() error {
	e.resetCalls.Add(1)
	return nil
}

func (e *stubOpusEncoder) Close() error {
	e.closeCalls.Add(1)
	return nil
}

type testServerCfg struct {
	apiKey            string
	maxChunkRunes     int
	vvmCount          int
	metasForIndex     func(idx int) string
	poolConfig        func(*pool.Config)
	engineWrap        func(*stubEngine) core.Engine
	opusFactory       opus.Factory
	allowExitOnUnload bool
	onShutdown        func()
	clock             func() time.Time
}

type testServerOpt func(*testServerCfg)

func withAPIKey(k string) testServerOpt     { return func(c *testServerCfg) { c.apiKey = k } }
func withMaxChunkRunes(n int) testServerOpt { return func(c *testServerCfg) { c.maxChunkRunes = n } }
func withVVMCount(n int) testServerOpt      { return func(c *testServerCfg) { c.vvmCount = n } }
func withMetas(fn func(int) string) testServerOpt {
	return func(c *testServerCfg) { c.metasForIndex = fn }
}
func withPoolConfig(fn func(*pool.Config)) testServerOpt {
	return func(c *testServerCfg) { c.poolConfig = fn }
}
func withEngineWrap(fn func(*stubEngine) core.Engine) testServerOpt {
	return func(c *testServerCfg) { c.engineWrap = fn }
}
func withOpusFactory(f opus.Factory) testServerOpt {
	return func(c *testServerCfg) { c.opusFactory = f }
}

type testServerEnv struct {
	srv   *Server
	ts    *httptest.Server
	cat   *catalog.Catalog
	eng   *stubEngine
	pool  *pool.Pool
	idByP map[string]core.ModelID
}

func newTestServer(tb testing.TB, opts ...testServerOpt) *testServerEnv {
	tb.Helper()
	cfg := testServerCfg{
		maxChunkRunes: 20,
		vvmCount:      1,
		metasForIndex: func(idx int) string {
			return `[{
				"name": "ずんだもん",
				"order": 1,
				"speaker_uuid": "388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
				"version": "0.17.1",
				"styles": [
					{"name": "ノーマル", "id": 3, "order": 0, "type": "streaming_talk"}
				]
			}]`
		},
		opusFactory: func(bitrate int) (opus.Encoder, error) {
			return &stubOpusEncoder{bitrate: bitrate}, nil
		},
	}
	for _, opt := range opts {
		opt(&cfg)
	}

	dir := tb.TempDir()
	idByPath := make(map[string]core.ModelID, cfg.vvmCount)
	for i := range cfg.vvmCount {
		p := filepath.Join(dir, fmt.Sprintf("%d.vvm", i))
		if err := os.WriteFile(p, []byte("stub"), 0o644); err != nil {
			tb.Fatal(err)
		}
		id, _ := core.ParseModelID(fmt.Sprintf("11111111-1111-1111-1111-1111111111%02x", i+1))
		idByPath[p] = id
	}
	cat, err := catalog.ScanDir(dir, catalog.InspectorFunc(func(path string) (core.ModelID, string, error) {
		var idx int
		fmt.Sscanf(filepath.Base(path), "%d.vvm", &idx)
		return idByPath[path], cfg.metasForIndex(idx), nil
	}))
	if err != nil {
		tb.Fatal(err)
	}

	baseEng := &stubEngine{
		idByPath: idByPath,
		loaded:   make(map[core.ModelID]bool),
	}
	var eng core.Engine = baseEng
	if cfg.engineWrap != nil {
		eng = cfg.engineWrap(baseEng)
	}
	rec := &stubReclaimer{}
	pCfg := pool.DefaultConfig()
	if cfg.poolConfig != nil {
		cfg.poolConfig(&pCfg)
	}
	p := pool.New(cat, eng, rec, pCfg)
	tb.Cleanup(func() { _ = p.Close() })

	srv := New(Deps{
		Catalog:           cat,
		Pool:              p,
		Engine:            eng,
		Reclaimer:         rec,
		APIKey:            cfg.apiKey,
		MaxChunkRunes:     cfg.maxChunkRunes,
		OpusFactory:       cfg.opusFactory,
		AllowExitOnUnload: cfg.allowExitOnUnload,
		OnShutdown:        cfg.onShutdown,
		Clock:             cfg.clock,
	})
	tb.Cleanup(func() { _ = srv.Close() })
	ts := httptest.NewServer(srv)
	tb.Cleanup(ts.Close)

	return &testServerEnv{srv: srv, ts: ts, cat: cat, eng: baseEng, pool: p, idByP: idByPath}
}

func setupTestServer(t *testing.T, apiKey string) (*httptest.Server, *stubEngine, *pool.Pool) {
	t.Helper()
	env := newTestServer(t, withAPIKey(apiKey))
	return env.ts, env.eng, env.pool
}

func TestSurfaceAAndSurfaceB(t *testing.T) {
	ts, eng, _ := setupTestServer(t, "")

	// 1. /speakers and /v1/speakers work with 0 VVMs loaded in RAM.
	for _, ep := range []string{"/speakers", "/v1/speakers"} {
		resp, err := http.Get(ts.URL + ep)
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != http.StatusOK {
			resp.Body.Close()
			t.Fatalf("GET %s status = %d", ep, resp.StatusCode)
		}
		var speakers []catalog.Speaker
		if err := json.NewDecoder(resp.Body).Decode(&speakers); err != nil {
			resp.Body.Close()
			t.Fatal(err)
		}
		resp.Body.Close()
		if len(speakers) != 1 || speakers[0].Styles[0].ID != 3 {
			t.Fatalf("unexpected %s: %+v", ep, speakers)
		}
	}

	// 1b. /health returns ok status and version.
	hResp, err := http.Get(ts.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	var health healthResponse
	if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
		hResp.Body.Close()
		t.Fatal(err)
	}
	hResp.Body.Close()
	if hResp.StatusCode != http.StatusOK || health.Status != "ok" || health.Version != version.Version {
		t.Fatalf("GET /health = (%d, %+v), want (200, ok/%s)", hResp.StatusCode, health, version.Version)
	}

	// 2. /v1/status starts at 0 loaded slots and exposes allocator.
	stResp, err := http.Get(ts.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	defer stResp.Body.Close()
	var st statusResponse
	if err := json.NewDecoder(stResp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	if st.LoadedSlots != 0 || st.CatalogVVMs != 1 || st.Allocator != "jemalloc" {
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
	if _, sr, ch, _, err := audio.ExtractPCMFromWAV(synWAV); err != nil || sr != 24000 || ch != 1 {
		t.Fatalf("unexpected /synthesis wav metadata: sr=%d ch=%d err=%v", sr, ch, err)
	}
	if !strings.Contains(eng.seenSyntheses[0], `"outputSamplingRate":24000`) || !strings.Contains(eng.seenSyntheses[0], `"outputStereo":false`) {
		t.Fatalf("expected 24kHz mono override in /synthesis, got %s", eng.seenSyntheses[0])
	}

	// 6. Surface B /v1/tts with length_prefixed_opus & chunking (MaxChunkRunes=20).
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.seenSyntheses = nil
	eng.renderPCMCalls = 0
	eng.synthesisCalls = 0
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
	if eng.renderPCMCalls != 2 || eng.synthesisCalls != 0 {
		t.Fatalf("expected renderPCMCalls=2 synthesisCalls=0, got render=%d syn=%d", eng.renderPCMCalls, eng.synthesisCalls)
	}
	// First chunk ends at a sentence boundary (pre=0.25, post=0.28 inter-sentence pause);
	// second chunk gets pre=0, post=0.35.
	var q0, q1 struct {
		Pre  float64 `json:"prePhonemeLength"`
		Post float64 `json:"postPhonemeLength"`
	}
	if err := json.Unmarshal([]byte(eng.seenSyntheses[0]), &q0); err != nil {
		t.Fatalf("unmarshal chunk 0: %v", err)
	}
	if err := json.Unmarshal([]byte(eng.seenSyntheses[1]), &q1); err != nil {
		t.Fatalf("unmarshal chunk 1: %v", err)
	}
	if q0.Pre != 0.25 || q0.Post != 0.28 {
		t.Fatalf("chunk 0 phoneme lengths wrong: pre=%v post=%v (raw=%s)", q0.Pre, q0.Post, eng.seenSyntheses[0])
	}
	if q1.Pre != 0 || q1.Post != 0.35 {
		t.Fatalf("chunk 1 phoneme lengths wrong: pre=%v post=%v (raw=%s)", q1.Pre, q1.Post, eng.seenSyntheses[1])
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
	if _, sr, ch, bps, err := audio.ExtractPCMFromWAV(wavBody); err != nil || sr != 24000 || ch != 1 || bps != 16 {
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

	// /health (GET and HEAD) must be accessible without Authorization header.
	hResp, err := http.Get(ts.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	hResp.Body.Close()
	if hResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health = %d, want 200", hResp.StatusCode)
	}
	headReq, _ := http.NewRequest(http.MethodHead, ts.URL+"/health", nil)
	headResp, err := http.DefaultClient.Do(headReq)
	if err != nil {
		t.Fatal(err)
	}
	headResp.Body.Close()
	if headResp.StatusCode != http.StatusOK {
		t.Fatalf("HEAD /health = %d, want 200", headResp.StatusCode)
	}

	// Unauthenticated /speakers and /v1/speakers -> 401.
	for _, ep := range []string{"/speakers", "/v1/speakers"} {
		unauthResp, _ := http.Get(ts.URL + ep)
		unauthResp.Body.Close()
		if unauthResp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401 without bearer token for %s, got %d", ep, unauthResp.StatusCode)
		}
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

func TestV1TTSRenderPCMFallbackToSynthesis(t *testing.T) {
	ts, eng, _ := setupTestServer(t, "")
	eng.renderPCMErr = core.ErrStyleNotFound

	resp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テスト","style_id":3,"output_format":"length_prefixed_opus"}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/tts fallback status = %d body = %s", resp.StatusCode, string(body))
	}
	if eng.synthesisCalls != 1 {
		t.Fatalf("expected 1 Synthesis fallback call, got %d", eng.synthesisCalls)
	}
	if len(body) == 0 {
		t.Fatal("expected non-empty length_prefixed_opus fallback output")
	}

	// WAV output also falls back to Synthesis when RenderPCM returns ErrStyleNotFound.
	wavResp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テスト","style_id":3,"output_format":"wav"}`))
	if err != nil {
		t.Fatal(err)
	}
	wavBody, _ := io.ReadAll(wavResp.Body)
	wavResp.Body.Close()
	if wavResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/tts wav fallback status = %d body = %s", wavResp.StatusCode, string(wavBody))
	}
	if eng.synthesisCalls != 2 {
		t.Fatalf("expected 2 Synthesis fallback calls after wav, got %d", eng.synthesisCalls)
	}
	if pcm, sr, ch, bps, err := audio.ExtractPCMFromWAV(wavBody); err != nil || sr != 24000 || ch != 1 || bps != 16 || len(pcm) != 1000 {
		t.Fatalf("unexpected wav fallback output: sr=%d ch=%d bps=%d len=%d err=%v", sr, ch, bps, len(pcm), err)
	}
}

func TestV1TTSDomainBranching(t *testing.T) {
	env := newTestServer(t, withMetas(func(int) string {
		return `[{
			"name": "Mixed",
			"speaker_uuid": "u-mixed",
			"version": "0.17.1",
			"styles": [
				{"name": "Stream", "id": 3, "type": "streaming_talk"},
				{"name": "Legacy", "id": 4, "type": "talk"}
			]
		}]`
	}))
	ts, eng := env.ts, env.eng

	// 1. streaming_talk + length_prefixed_opus -> RenderPCM
	resp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"あ","style_id":3,"output_format":"length_prefixed_opus"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || eng.renderPCMCalls != 1 || eng.synthesisCalls != 0 {
		t.Fatalf("streaming_talk+opus: status=%d render=%d syn=%d", resp.StatusCode, eng.renderPCMCalls, eng.synthesisCalls)
	}

	// 2. talk + length_prefixed_opus -> Synthesis (no RenderPCM attempt)
	resp, err = http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"あ","style_id":4,"output_format":"length_prefixed_opus"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || eng.renderPCMCalls != 1 || eng.synthesisCalls != 1 {
		t.Fatalf("talk+opus: status=%d render=%d syn=%d", resp.StatusCode, eng.renderPCMCalls, eng.synthesisCalls)
	}

	// 3. streaming_talk + wav -> RenderPCM directly (no WAV unwrap/rewrap)
	resp, err = http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"あ","style_id":3,"output_format":"wav"}`))
	if err != nil {
		t.Fatal(err)
	}
	wavStreamTalk, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || eng.renderPCMCalls != 2 || eng.synthesisCalls != 1 {
		t.Fatalf("streaming_talk+wav: status=%d render=%d syn=%d", resp.StatusCode, eng.renderPCMCalls, eng.synthesisCalls)
	}

	// 4. talk + wav -> Synthesis
	resp, err = http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"あ","style_id":4,"output_format":"wav"}`))
	if err != nil {
		t.Fatal(err)
	}
	wavTalk, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || eng.renderPCMCalls != 2 || eng.synthesisCalls != 2 {
		t.Fatalf("talk+wav: status=%d render=%d syn=%d", resp.StatusCode, eng.renderPCMCalls, eng.synthesisCalls)
	}
	if !bytes.Equal(wavStreamTalk, wavTalk) {
		t.Fatalf("WAV output mismatch between RenderPCM (%d bytes) and Synthesis (%d bytes)", len(wavStreamTalk), len(wavTalk))
	}
	if pcm, sr, ch, bps, err := audio.ExtractPCMFromWAV(wavStreamTalk); err != nil || sr != 24000 || ch != 1 || bps != 16 || len(pcm) != 1000 {
		t.Fatalf("unexpected wav output metadata: sr=%d ch=%d bps=%d len=%d err=%v", sr, ch, bps, len(pcm), err)
	}
}

func TestPoolExhausted429AndClientCancel(t *testing.T) {
	env := newTestServer(t,
		withVVMCount(2),
		withMetas(func(idx int) string {
			return fmt.Sprintf(`[{"name":"S%d","speaker_uuid":"u%d","version":"0.17.1","styles":[{"name":"N","id":%d,"type":"streaming_talk"}]}]`, idx, idx, idx)
		}),
		withPoolConfig(func(c *pool.Config) {
			c.BaseSlots = 1
			c.MaxSlots = 1
			c.AcquireWaitTimeout = -1
		}),
	)
	cat, p, h := env.cat, env.pool, env.srv

	// Hold style 0 busy so style 1 saturates the pool.
	lease, err := p.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer lease.Release()

	req := httptest.NewRequest(http.MethodPost, "/audio_query?text=hi&speaker=1", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429", rec.Code)
	}
	if rec.Header().Get("Retry-After") != "1" {
		t.Fatalf("Retry-After = %q, want 1", rec.Header().Get("Retry-After"))
	}
	var errBody map[string]string
	_ = json.Unmarshal(rec.Body.Bytes(), &errBody)
	if errBody["error"] != "pool_exhausted" {
		t.Fatalf("error = %q, want pool_exhausted", errBody["error"])
	}

	// Canceled client request writes no error body.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	w := httptest.NewRecorder()
	writePoolOrEngineError(w, ctx, pool.ErrPoolExhausted)
	if w.Body.Len() != 0 {
		t.Fatalf("expected empty body on canceled context, got %q", w.Body.String())
	}

	// Backend context.Canceled while client context is still active returns 503 worker_draining (never silent 200 OK).
	wDrain := httptest.NewRecorder()
	writePoolOrEngineError(wDrain, context.Background(), fmt.Errorf("download 1.vvm: %w", context.Canceled))
	if wDrain.Code != http.StatusServiceUnavailable {
		t.Fatalf("backend cancel status = %d, want 503", wDrain.Code)
	}
	if wDrain.Header().Get("Connection") != "close" {
		t.Fatalf("backend cancel Connection = %q, want close", wDrain.Header().Get("Connection"))
	}
	var drainBody map[string]string
	if err := json.Unmarshal(wDrain.Body.Bytes(), &drainBody); err != nil {
		t.Fatalf("decode backend cancel body: %v raw=%q", err, wDrain.Body.String())
	}
	if drainBody["error"] != "worker_draining" {
		t.Fatalf("backend cancel error = %q, want worker_draining", drainBody["error"])
	}

	// Also verify through an actual HTTP handler path (engine returns wrapped context.Canceled while client stays connected).
	cancelEng := &stubEngine{
		idByPath:     env.idByP,
		loaded:       make(map[core.ModelID]bool),
		renderPCMErr: fmt.Errorf("resolve model: %w", context.Canceled),
	}
	cancelPool := pool.New(cat, cancelEng, &stubReclaimer{}, pool.DefaultConfig())
	defer cancelPool.Close()
	cancelTS := httptest.NewServer(New(Deps{Catalog: cat, Pool: cancelPool, Engine: cancelEng}))
	defer cancelTS.Close()

	cResp, err := http.Post(cancelTS.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テスト","style_id":0,"output_format":"length_prefixed_opus"}`))
	if err != nil {
		t.Fatal(err)
	}
	cBody, _ := io.ReadAll(cResp.Body)
	cResp.Body.Close()
	if cResp.StatusCode != http.StatusServiceUnavailable || !cResp.Close || !strings.Contains(string(cBody), `"worker_draining"`) {
		t.Fatalf("HTTP backend cancel: status=%d close=%v body=%s", cResp.StatusCode, cResp.Close, string(cBody))
	}
}

func TestDrainingAndExitWhenIdle(t *testing.T) {
	env := newTestServer(t)
	cat, eng, p := env.cat, env.eng, env.pool

	// 1. Disallowed exit_when_idle returns exiting=false and keeps serving.
	var shutdownCalls atomic.Int32
	sDisallowed := New(Deps{
		Catalog:           cat,
		Pool:              p,
		Engine:            eng,
		AllowExitOnUnload: false,
		OnShutdown:        func() { shutdownCalls.Add(1) },
	})
	rec := httptest.NewRecorder()
	sDisallowed.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/unload", strings.NewReader(`{"all":true,"exit_when_idle":true}`)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"exiting":false`) || shutdownCalls.Load() != 0 {
		t.Fatalf("disallowed exit_when_idle: code=%d body=%s shutdown=%d", rec.Code, rec.Body.String(), shutdownCalls.Load())
	}

	// 2. Allowed exit_when_idle drains, returns Connection: close + exiting=true, and rejects subsequent /health with 503.
	sAllowed := New(Deps{
		Catalog:           cat,
		Pool:              p,
		Engine:            eng,
		AllowExitOnUnload: true,
		OnShutdown:        func() { shutdownCalls.Add(1) },
	})
	ts := httptest.NewServer(sAllowed)
	defer ts.Close()

	client := ts.Client()
	r1, err := client.Post(ts.URL+"/v1/unload", "application/json", strings.NewReader(`{"all":true,"exit_when_idle":true}`))
	if err != nil {
		t.Fatal(err)
	}
	b1, _ := io.ReadAll(r1.Body)
	r1.Body.Close()
	if r1.StatusCode != http.StatusOK || !r1.Close || !strings.Contains(string(b1), `"exiting":true`) || shutdownCalls.Load() != 1 {
		t.Fatalf("allowed exit_when_idle: status=%d close=%v body=%s shutdown=%d", r1.StatusCode, r1.Close, string(b1), shutdownCalls.Load())
	}

	rHealth, err := client.Get(ts.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	bHealth, _ := io.ReadAll(rHealth.Body)
	rHealth.Body.Close()
	if rHealth.StatusCode != http.StatusServiceUnavailable || !rHealth.Close || !strings.Contains(string(bHealth), `"worker_draining"`) {
		t.Fatalf("draining /health: status=%d close=%v body=%s", rHealth.StatusCode, rHealth.Close, string(bHealth))
	}

	// 3. TryDrainIfIdle transitions atomically only after TTL elapses while idle.
	var mu sync.Mutex
	now := p.LastIdleAt()
	var idleShutdown atomic.Int32
	sIdle := New(Deps{
		Catalog:    cat,
		Pool:       p,
		Engine:     eng,
		Clock:      func() time.Time { mu.Lock(); defer mu.Unlock(); return now },
		OnShutdown: func() { idleShutdown.Add(1) },
	})
	if sIdle.TryDrainIfIdle(time.Second) {
		t.Fatal("should not drain before TTL")
	}
	mu.Lock()
	now = now.Add(2 * time.Second)
	mu.Unlock()
	if !sIdle.TryDrainIfIdle(time.Second) || !sIdle.IsDraining() || idleShutdown.Load() != 1 {
		t.Fatal("expected atomic transition to draining after TTL")
	}
}

func TestTextLengthLimits(t *testing.T) {
	ts, _, _ := setupTestServer(t, "")

	// setupTestServer sets MaxChunkRunes=20 (so MaxAudioQueryRunes defaults to 20) and MaxTextRunes defaults to 1000.
	exactAQ := strings.Repeat("あ", 20)
	respOK, err := http.Post(ts.URL+"/audio_query?text="+exactAQ+"&speaker=3", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	respOK.Body.Close()
	if respOK.StatusCode != http.StatusOK {
		t.Fatalf("POST /audio_query with exact max runes status = %d, want 200", respOK.StatusCode)
	}

	tooLongAQ := strings.Repeat("あ", 21)
	respBad, err := http.Post(ts.URL+"/audio_query?text="+tooLongAQ+"&speaker=3", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	respBad.Body.Close()
	if respBad.StatusCode != http.StatusBadRequest {
		t.Fatalf("POST /audio_query over max runes status = %d, want 400", respBad.StatusCode)
	}

	exactTTS := fmt.Sprintf(`{"text":%q,"style_id":3,"output_format":"wav"}`, strings.Repeat("あ", DefaultMaxTextRunes))
	ttsOK, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(exactTTS))
	if err != nil {
		t.Fatal(err)
	}
	ttsOK.Body.Close()
	if ttsOK.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/tts with exact max runes status = %d, want 200", ttsOK.StatusCode)
	}

	tooLongTTS := fmt.Sprintf(`{"text":%q,"style_id":3,"output_format":"wav"}`, strings.Repeat("あ", DefaultMaxTextRunes+1))
	ttsBad, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(tooLongTTS))
	if err != nil {
		t.Fatal(err)
	}
	ttsBad.Body.Close()
	if ttsBad.StatusCode != http.StatusBadRequest {
		t.Fatalf("POST /v1/tts over max runes status = %d, want 400", ttsBad.StatusCode)
	}
}

func TestV1TTSCancelsBetweenChunks(t *testing.T) {
	env := newTestServer(t, withMaxChunkRunes(10))
	eng, p, h := env.eng, env.pool, env.srv

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	eng.onCreateAudioQuery = func(idx int) {
		if idx == 0 {
			cancel()
		}
	}

	body := `{"text":"これはテスト文です。二番目の文も続けます。三番目の文です。","style_id":3,"output_format":"length_prefixed_opus"}`
	req := httptest.NewRequest(http.MethodPost, "/v1/tts", strings.NewReader(body)).WithContext(ctx)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if eng.renderPCMCalls != 0 {
		t.Fatalf("expected 0 RenderPCM calls after cancel during chunk 0 query, got %d", eng.renderPCMCalls)
	}
	for _, s := range p.Status().Slots {
		if s.InFlight != 0 {
			t.Fatalf("expected slot lease released after cancel, got in_flight=%d", s.InFlight)
		}
	}

	// Also verify cancel between chunk 0 render and chunk 1 start stops after 1 chunk.
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.seenSyntheses = nil
	eng.renderPCMCalls = 0
	eng.mu.Unlock()

	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	eng.onCreateAudioQuery = nil
	eng.renderPCMErr = nil

	// Cancel when chunk 1 query starts so only chunk 0 completes RenderPCM.
	eng.onCreateAudioQuery = func(idx int) {
		if idx == 1 {
			cancel2()
		}
	}
	req2 := httptest.NewRequest(http.MethodPost, "/v1/tts", strings.NewReader(body)).WithContext(ctx2)
	req2.Header.Set("Content-Type", "application/json")
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)

	if eng.renderPCMCalls != 1 {
		t.Fatalf("expected exactly 1 RenderPCM call before cancel on chunk 1, got %d", eng.renderPCMCalls)
	}
	for _, s := range p.Status().Slots {
		if s.InFlight != 0 {
			t.Fatalf("expected slot lease released after cancel on chunk 1, got in_flight=%d", s.InFlight)
		}
	}
}

type borrowedStubEngine struct {
	*stubEngine
	synthWithCalls  int
	renderWithCalls int
}

func (e *borrowedStubEngine) SynthesisWith(q []byte, styleID uint32, upspeak bool, fn func(wav []byte) error) error {
	e.mu.Lock()
	e.synthWithCalls++
	e.mu.Unlock()
	wav, err := e.Synthesis(q, styleID, upspeak)
	if err != nil {
		return err
	}
	return fn(wav)
}

func (e *borrowedStubEngine) RenderPCMWith(ctx context.Context, q []byte, styleID uint32, upspeak bool, fn func(pcm []byte) error) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	e.mu.Lock()
	e.renderWithCalls++
	e.mu.Unlock()
	pcm, err := e.RenderPCM(q, styleID, upspeak)
	if err != nil {
		return err
	}
	return fn(pcm)
}

func TestServerBorrowedEngineAndPreSerializedSpeakers(t *testing.T) {
	var eng *borrowedStubEngine
	env := newTestServer(t, withEngineWrap(func(base *stubEngine) core.Engine {
		eng = &borrowedStubEngine{stubEngine: base}
		return eng
	}))
	srv := env.srv

	// 1. /speakers returns pre-serialized JSON with Content-Length.
	spReq := httptest.NewRequest(http.MethodGet, "/speakers", nil)
	spRec := httptest.NewRecorder()
	srv.ServeHTTP(spRec, spReq)
	if spRec.Code != http.StatusOK {
		t.Fatalf("GET /speakers = %d", spRec.Code)
	}
	if cl := spRec.Header().Get("Content-Length"); cl == "" || cl == "0" {
		t.Fatalf("expected non-empty Content-Length, got %q", cl)
	}
	if !strings.Contains(spRec.Body.String(), "ずんだもん") {
		t.Fatalf("unexpected speakers body: %s", spRec.Body.String())
	}

	// 2. /synthesis uses BorrowedEngine.SynthesisWith.
	synReq := httptest.NewRequest(http.MethodPost, "/synthesis?speaker=3", strings.NewReader(`{"accent_phrases":[]}`))
	synRec := httptest.NewRecorder()
	srv.ServeHTTP(synRec, synReq)
	if synRec.Code != http.StatusOK || eng.synthWithCalls != 1 {
		t.Fatalf("POST /synthesis = %d, synthWithCalls=%d", synRec.Code, eng.synthWithCalls)
	}

	// 3. /v1/tts (length_prefixed_opus) uses BorrowedEngine.RenderPCMWith.
	ttsReq := httptest.NewRequest(http.MethodPost, "/v1/tts", strings.NewReader(`{"text":"テストです。","style_id":3,"output_format":"length_prefixed_opus"}`))
	ttsRec := httptest.NewRecorder()
	srv.ServeHTTP(ttsRec, ttsReq)
	if ttsRec.Code != http.StatusOK || eng.renderWithCalls != 1 {
		t.Fatalf("POST /v1/tts = %d, renderWithCalls=%d, body=%s", ttsRec.Code, eng.renderWithCalls, ttsRec.Body.String())
	}

	// 4. /v1/tts (wav) also uses BorrowedEngine.RenderPCMWith directly instead of SynthesisWith.
	wavReq := httptest.NewRequest(http.MethodPost, "/v1/tts", strings.NewReader(`{"text":"テストです。","style_id":3,"output_format":"wav"}`))
	wavRec := httptest.NewRecorder()
	srv.ServeHTTP(wavRec, wavReq)
	if wavRec.Code != http.StatusOK || eng.renderWithCalls != 2 || eng.synthWithCalls != 1 {
		t.Fatalf("POST /v1/tts wav = %d, renderWithCalls=%d synthWithCalls=%d", wavRec.Code, eng.renderWithCalls, eng.synthWithCalls)
	}
	if pcm, sr, ch, bps, err := audio.ExtractPCMFromWAV(wavRec.Body.Bytes()); err != nil || sr != 24000 || ch != 1 || bps != 16 || len(pcm) != 1000 {
		t.Fatalf("unexpected wav output: sr=%d ch=%d bps=%d len=%d err=%v", sr, ch, bps, len(pcm), err)
	}
}

func BenchmarkHandleSpeakers(b *testing.B) {
	env := newTestServer(b)
	srv := env.srv
	req := httptest.NewRequest(http.MethodGet, "/speakers", nil)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			b.Fatalf("status %d", rec.Code)
		}
	}
}

func TestV1TTSStreamingParityEarlyFlushAndPrefetch(t *testing.T) {
	var createdEncoders atomic.Int32
	env := newTestServer(t,
		withMaxChunkRunes(10),
		withOpusFactory(func(bitrate int) (opus.Encoder, error) {
			createdEncoders.Add(1)
			return &stubOpusEncoder{bitrate: bitrate}, nil
		}),
	)
	eng, ts := env.eng, env.ts

	// 1. Streamed and non-streamed multi-chunk output must be byte-identical, and pool reuses encoder.
	nonStreamBody := `{"text":"これはテスト文です。二番目の文です。三番目の文です。","style_id":3,"output_format":"length_prefixed_opus","stream":false}`
	resp1, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(nonStreamBody))
	if err != nil {
		t.Fatal(err)
	}
	wantBytes, _ := io.ReadAll(resp1.Body)
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK || resp1.Header.Get("Content-Type") != "application/x-length-prefixed-opus" {
		t.Fatalf("non-stream status=%d ct=%q", resp1.StatusCode, resp1.Header.Get("Content-Type"))
	}

	streamBody := `{"text":"これはテスト文です。二番目の文です。三番目の文です。","style_id":3,"output_format":"length_prefixed_opus","stream":true}`
	resp2, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(streamBody))
	if err != nil {
		t.Fatal(err)
	}
	gotBytes, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK || resp2.Header.Get("Content-Type") != "application/x-opus-le32" {
		t.Fatalf("stream status=%d ct=%q", resp2.StatusCode, resp2.Header.Get("Content-Type"))
	}
	if !bytes.Equal(gotBytes, wantBytes) {
		t.Fatalf("stream vs non-stream byte mismatch: got=%d bytes, want=%d bytes", len(gotBytes), len(wantBytes))
	}
	if createdEncoders.Load() != 1 {
		t.Fatalf("expected OpusEncoder pool reuse (created=1), got %d", createdEncoders.Load())
	}

	// 2. Early flush & depth-1 prefetch: block chunk 1 until client receives chunk 0 bytes.
	chunk1Started := make(chan struct{})
	var chunk1Once sync.Once
	releaseChunk1 := make(chan struct{})
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.onCreateAudioQuery = func(idx int) {
		if idx == 1 {
			chunk1Once.Do(func() { close(chunk1Started) })
			<-releaseChunk1
		}
	}
	eng.mu.Unlock()

	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/tts", strings.NewReader(streamBody))
	req.Header.Set("Content-Type", "application/json")
	respEarly, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer respEarly.Body.Close()
	if respEarly.StatusCode != http.StatusOK {
		t.Fatalf("early stream status = %d", respEarly.StatusCode)
	}
	// Verify chunk 1 prefetch started AND chunk 0 frames arrived before chunk 1 was released!
	select {
	case <-chunk1Started:
	case <-time.After(2 * time.Second):
		t.Fatal("expected chunk 1 prefetch to start while chunk 0 is served")
	}
	var firstFrameHdr [4]byte
	if _, err := io.ReadFull(respEarly.Body, firstFrameHdr[:]); err != nil {
		t.Fatalf("expected chunk 0 frame flushed before chunk 1 completed: %v", err)
	}
	close(releaseChunk1)
	if _, err := io.ReadAll(respEarly.Body); err != nil {
		t.Fatalf("reading remainder of early stream: %v", err)
	}
}

func TestV1TTSStreamingErrorsAndCancel(t *testing.T) {
	env := newTestServer(t, withMaxChunkRunes(10))
	eng, p, ts := env.eng, env.pool, env.ts

	body := `{"text":"これはテスト文です。二番目の文です。","style_id":3,"output_format":"length_prefixed_opus","stream":true}`

	// 1. Chunk 0 error returns normal HTTP 500 JSON before headers are committed.
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.renderPCMErr = errors.New("boom chunk 0")
	eng.mu.Unlock()
	resp0, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp0.Body.Close()
	if resp0.StatusCode != http.StatusInternalServerError {
		t.Fatalf("expected HTTP 500 on chunk 0 error, got %d", resp0.StatusCode)
	}

	// 2. Chunk 1 error aborts chunked transfer cleanly so client observes read error.
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.renderPCMErr = nil
	eng.onCreateAudioQuery = func(idx int) {
		if idx == 1 {
			eng.mu.Lock()
			eng.renderPCMErr = errors.New("boom chunk 1")
			eng.mu.Unlock()
		}
	}
	eng.mu.Unlock()

	resp1, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	_, readErr := io.ReadAll(resp1.Body)
	resp1.Body.Close()
	if readErr == nil {
		t.Fatal("expected stream read error when chunk 1 fails mid-stream")
	}
	waitSlotsIdle := time.Now().Add(2 * time.Second)
	for time.Now().Before(waitSlotsIdle) {
		busy := false
		for _, s := range p.Status().Slots {
			if s.InFlight != 0 {
				busy = true
			}
		}
		if !busy {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, s := range p.Status().Slots {
		if s.InFlight != 0 {
			t.Fatalf("expected slot lease released after mid-stream error, got in_flight=%d", s.InFlight)
		}
	}

	// 3. Mid-stream client cancel stops cleanly and releases slot lease.
	chunk1Blocked := make(chan struct{})
	var blockOnce sync.Once
	eng.mu.Lock()
	eng.seenQueries = nil
	eng.renderPCMErr = nil
	eng.onCreateAudioQuery = func(idx int) {
		if idx == 1 {
			blockOnce.Do(func() { close(chunk1Blocked) })
		}
	}
	eng.mu.Unlock()

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/tts", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	<-chunk1Blocked
	cancel()
	_, _ = io.ReadAll(resp2.Body)
	resp2.Body.Close()

	time.Sleep(50 * time.Millisecond)
	for _, s := range p.Status().Slots {
		if s.InFlight != 0 {
			t.Fatalf("expected slot lease released after client cancel, got in_flight=%d", s.InFlight)
		}
	}
}

func TestV1TTSDefaultBitrateIs32kbps(t *testing.T) {
	var seenBitrate atomic.Int64
	env := newTestServer(t, withOpusFactory(func(bitrate int) (opus.Encoder, error) {
		seenBitrate.Store(int64(bitrate))
		return &stubOpusEncoder{bitrate: bitrate}, nil
	}))
	ts := env.ts

	resp, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テストです。","style_id":3}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := seenBitrate.Load(); got != 32000 {
		t.Fatalf("default opus bitrate = %d, want 32000", got)
	}
}

func TestV1PoolPolicyEndpoint(t *testing.T) {
	tsAuth, _, _ := setupTestServer(t, "secret-token")
	reqUnauth, _ := http.NewRequest(http.MethodPut, tsAuth.URL+"/v1/pool/policy", strings.NewReader(`{"base_slots":2,"max_slots":4}`))
	reqUnauth.Header.Set("Content-Type", "application/json")
	respUnauth, err := http.DefaultClient.Do(reqUnauth)
	if err != nil {
		t.Fatal(err)
	}
	respUnauth.Body.Close()
	if respUnauth.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without bearer token, got %d", respUnauth.StatusCode)
	}

	ts, _, _ := setupTestServer(t, "")
	putPolicy := func(body string) *http.Response {
		req, _ := http.NewRequest(http.MethodPut, ts.URL+"/v1/pool/policy", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// Valid full update.
	resp := putPolicy(`{"base_slots":3,"max_slots":10,"base_idle_ttl_seconds":180,"burst_idle_ttl_seconds":90,"max_rss_mb":950,"purge_on_evict":false,"free_os_mem_on_idle":false}`)
	var snap pool.PolicySnapshot
	if err := json.NewDecoder(resp.Body).Decode(&snap); err != nil {
		resp.Body.Close()
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || snap.BaseSlots != 3 || snap.MaxSlots != 10 || snap.BaseIdleTTLSeconds != 180 || snap.MaxRSSMB != 950 || snap.PurgeOnEvict || snap.FreeOSMemOnIdle {
		t.Fatalf("unexpected policy response: status=%d snap=%+v", resp.StatusCode, snap)
	}

	// Partial update preserves unspecified fields.
	resp2 := putPolicy(`{"max_slots":12}`)
	var snap2 pool.PolicySnapshot
	_ = json.NewDecoder(resp2.Body).Decode(&snap2)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK || snap2.BaseSlots != 3 || snap2.MaxSlots != 12 || snap2.PurgeOnEvict {
		t.Fatalf("partial update did not preserve fields: status=%d snap=%+v", resp2.StatusCode, snap2)
	}

	// Reflected in /v1/status.
	stResp, err := http.Get(ts.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	var st statusResponse
	_ = json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.BaseSlots != 3 || st.MaxSlots != 12 || st.BaseIdleTTLSeconds != 180 || st.BurstIdleTTLSeconds != 90 || st.PurgeOnEvict || st.FreeOSMemOnIdle {
		t.Fatalf("status did not reflect updated policy: %+v", st)
	}

	// Invalid requests return 400.
	for _, bad := range []string{
		`{"base_slots":5,"max_slots":2}`,
		`{"base_idle_ttl_seconds":0}`,
		`{"burst_idle_ttl_seconds":-1}`,
		`{"min_dwell_ttl_seconds":-1}`,
		`not-json`,
	} {
		r := putPolicy(bad)
		r.Body.Close()
		if r.StatusCode != http.StatusBadRequest {
			t.Fatalf("expected 400 for body %q, got %d", bad, r.StatusCode)
		}
	}
}

func TestV1TTSMetricsHeadersAndTrailers(t *testing.T) {
	ts, _, _ := setupTestServer(t, "")

	assertBaseAndTimingHeaders := func(t *testing.T, label string, h http.Header, wantHit string) {
		t.Helper()
		for _, k := range []string{"X-VV-Load-Ms", "X-VV-Query-Ms", "X-VV-Synth-Ms", "X-VV-Opus-Ms", "X-VV-Audio-Ms", "X-VV-Slot-Hit", "X-VV-Model-Id"} {
			if h.Get(k) == "" {
				t.Fatalf("%s: missing header %s (all=%v)", label, k, h)
			}
		}
		if got := h.Get("X-VV-Slot-Hit"); got != wantHit {
			t.Fatalf("%s: X-VV-Slot-Hit = %q, want %q", label, got, wantHit)
		}
	}

	// 1. Cold miss non-streaming Opus.
	resp1, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テストです。","style_id":3}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp1.Body)
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("cold opus status = %d", resp1.StatusCode)
	}
	assertBaseAndTimingHeaders(t, "cold-opus", resp1.Header, "0")
	// emitStubPCM() produces 1000 bytes at 24kHz mono 16-bit (48000 B/s) -> 20 ms.
	if got := resp1.Header.Get("X-VV-Audio-Ms"); got != "20" {
		t.Fatalf("cold-opus X-VV-Audio-Ms = %q, want 20", got)
	}

	// 2. Warm hit non-streaming WAV.
	resp2, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"テストです。","style_id":3,"output_format":"wav"}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("warm wav status = %d", resp2.StatusCode)
	}
	assertBaseAndTimingHeaders(t, "warm-wav", resp2.Header, "1")

	// 3. Single-chunk streaming sets all headers upfront.
	resp3, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"短い文。","style_id":3,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp3.Body)
	resp3.Body.Close()
	if resp3.StatusCode != http.StatusOK {
		t.Fatalf("single-chunk stream status = %d", resp3.StatusCode)
	}
	assertBaseAndTimingHeaders(t, "stream-single", resp3.Header, "1")

	// 4. Multi-chunk streaming (MaxChunkRunes=20) sets base headers upfront and timing values in HTTP trailers.
	resp4, err := http.Post(ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"これはテスト文です。二番目の文も続けます。","style_id":3,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp4.Body)
	resp4.Body.Close()
	if resp4.StatusCode != http.StatusOK {
		t.Fatalf("multi-chunk stream status = %d", resp4.StatusCode)
	}
	for _, k := range []string{"X-VV-Load-Ms", "X-VV-Slot-Hit", "X-VV-Model-Id"} {
		if resp4.Header.Get(k) == "" {
			t.Fatalf("stream-multi: missing response header %s", k)
		}
	}
	for _, k := range []string{"X-VV-Query-Ms", "X-VV-Synth-Ms", "X-VV-Opus-Ms", "X-VV-Audio-Ms"} {
		if resp4.Trailer.Get(k) == "" {
			t.Fatalf("stream-multi: missing trailer %s (trailers=%v)", k, resp4.Trailer)
		}
	}
	if got := resp4.Trailer.Get("X-VV-Audio-Ms"); got != "41" {
		t.Fatalf("stream-multi X-VV-Audio-Ms trailer = %q, want 41", got)
	}
}

type fakeServerClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeServerClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeServerClock) AfterFunc(d time.Duration, f func()) pool.Timer {
	return time.AfterFunc(d, f)
}

func (c *fakeServerClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

func TestIdleActivityExemptsProbesAndUnauthorized(t *testing.T) {
	clk := &fakeServerClock{now: time.Unix(1750000000, 0).UTC()}

	var shutdownCalls atomic.Int32
	env := newTestServer(t,
		withAPIKey("secret-token"),
		withPoolConfig(func(pc *pool.Config) {
			pc.Clock = clk
		}),
		func(c *testServerCfg) {
			c.clock = clk.Now
			c.onShutdown = func() { shutdownCalls.Add(1) }
		},
	)

	// Advance past idle TTL while hitting read-only probes and rejected unauthorized requests.
	clk.Advance(25 * time.Second)

	for _, path := range []string{"/health", "/version"} {
		resp, err := http.Get(env.ts.URL + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200", path, resp.StatusCode)
		}
	}

	reqStatus, _ := http.NewRequest(http.MethodGet, env.ts.URL+"/v1/status", nil)
	reqStatus.Header.Set("Authorization", "Bearer secret-token")
	respStatus, err := http.DefaultClient.Do(reqStatus)
	if err != nil {
		t.Fatalf("GET /v1/status: %v", err)
	}
	respStatus.Body.Close()
	if respStatus.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/status status = %d, want 200", respStatus.StatusCode)
	}

	// Unauthorized request must NOT extend idle lifetime.
	resp401, err := http.Post(env.ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"x","style_id":3}`))
	if err != nil {
		t.Fatalf("unauthorized POST /v1/tts: %v", err)
	}
	resp401.Body.Close()
	if resp401.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthorized POST /v1/tts status = %d, want 401", resp401.StatusCode)
	}

	// None of the above should have refreshed lastActive -> TryDrainIfIdle(20s) must succeed.
	if !env.srv.TryDrainIfIdle(20 * time.Second) {
		t.Fatal("expected TryDrainIfIdle to succeed after probes and 401 responses")
	}
	if shutdownCalls.Load() != 1 {
		t.Fatalf("expected OnShutdown called once, got %d", shutdownCalls.Load())
	}
}

func TestV1TTSStreamingSplitsMultiSentenceEarlyUnderDefaultMaxChunkRunes(t *testing.T) {
	env := newTestServer(t, withMaxChunkRunes(95))
	text := "本日は晴天なり。音声合成のメモリ使用量と推論品質を確認するために、少し長めの日本語テキストを読み上げて、オンデマンド環境での応答速度を詳しく計測しています。"

	// Buffered request keeps <95-rune text in a single query.
	respBuf, err := http.Post(env.ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"`+text+`","style_id":3,"stream":false}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(respBuf.Body)
	respBuf.Body.Close()
	if respBuf.StatusCode != http.StatusOK {
		t.Fatalf("buffered status = %d, want 200", respBuf.StatusCode)
	}
	env.eng.mu.Lock()
	bufQueries := append([]string(nil), env.eng.seenQueries...)
	env.eng.seenQueries = nil
	env.eng.mu.Unlock()
	if len(bufQueries) != 1 {
		t.Fatalf("buffered queries = %d (%q), want 1", len(bufQueries), bufQueries)
	}

	// Streaming request splits on sentence boundary under 95 runes to cut TTFB,
	// and preserves natural inter-sentence pause on chunk 0 while keeping chunk 1 pre=0.
	env.eng.mu.Lock()
	env.eng.seenSyntheses = nil
	env.eng.mu.Unlock()
	respStream, err := http.Post(env.ts.URL+"/v1/tts", "application/json", strings.NewReader(`{"text":"`+text+`","style_id":3,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(respStream.Body)
	respStream.Body.Close()
	if respStream.StatusCode != http.StatusOK {
		t.Fatalf("stream status = %d, want 200", respStream.StatusCode)
	}
	if firstSliceMs := respStream.Header.Get("X-VV-First-Slice-Synth-Ms"); firstSliceMs == "" {
		t.Fatal("expected X-VV-First-Slice-Synth-Ms header on streaming /v1/tts response")
	} else if ms, err := strconv.ParseInt(firstSliceMs, 10, 64); err != nil || ms < 0 {
		t.Fatalf("invalid X-VV-First-Slice-Synth-Ms header %q: err=%v", firstSliceMs, err)
	}
	env.eng.mu.Lock()
	streamQueries := append([]string(nil), env.eng.seenQueries...)
	streamSyntheses := append([]string(nil), env.eng.seenSyntheses...)
	env.eng.mu.Unlock()
	if len(streamQueries) != 2 || streamQueries[0] != "本日は晴天なり。" {
		t.Fatalf("stream queries = %q, want 2 chunks starting with first sentence", streamQueries)
	}
	if len(streamSyntheses) != 2 {
		t.Fatalf("expected 2 stream syntheses, got %q", streamSyntheses)
	}
	var sq0, sq1 struct {
		Pre  float64 `json:"prePhonemeLength"`
		Post float64 `json:"postPhonemeLength"`
	}
	if err := json.Unmarshal([]byte(streamSyntheses[0]), &sq0); err != nil {
		t.Fatalf("unmarshal stream chunk 0: %v", err)
	}
	if err := json.Unmarshal([]byte(streamSyntheses[1]), &sq1); err != nil {
		t.Fatalf("unmarshal stream chunk 1: %v", err)
	}
	if sq0.Post != 0.28 || sq1.Pre != 0 {
		t.Fatalf("expected inter-sentence pause (0.28) on chunk 0 and pre=0 on chunk 1, got chunk0=%+v chunk1=%+v", sq0, sq1)
	}
}

type blockingSynthesisEngine struct {
	*stubEngine
	onSynthesis func()
}

func (e *blockingSynthesisEngine) Synthesis(audioQueryJSON []byte, styleID uint32, upspeak bool) ([]byte, error) {
	if e.onSynthesis != nil {
		e.onSynthesis()
	}
	return e.stubEngine.Synthesis(audioQueryJSON, styleID, upspeak)
}

func TestV1StatusConcurrencyFieldsAndSurfaceAGlobalCap(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})
	var enteredOnce sync.Once

	env := newTestServer(t,
		withPoolConfig(func(cfg *pool.Config) {
			cfg.ConcurrentSessions = true
			cfg.MaxConcurrentSynth = 1
			cfg.SynthConcurrencyPerVVM = 1
		}),
		withEngineWrap(func(base *stubEngine) core.Engine {
			return &blockingSynthesisEngine{
				stubEngine: base,
				onSynthesis: func() {
					enteredOnce.Do(func() { close(entered) })
					<-release
				},
			}
		}),
	)

	// 1. Verify /v1/status exposes concurrency metadata.
	resp, err := http.Get(env.ts.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	var st struct {
		ConcurrentSessions     bool `json:"concurrent_sessions"`
		MaxConcurrentSynth     int  `json:"max_concurrent_synth"`
		SynthConcurrencyPerVVM int  `json:"synth_concurrency_per_vvm"`
		InFlight               int  `json:"in_flight"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if !st.ConcurrentSessions || st.MaxConcurrentSynth != 1 || st.SynthConcurrencyPerVVM != 1 || st.InFlight != 0 {
		t.Fatalf("unexpected /v1/status concurrency fields: %+v", st)
	}

	// 2. Start one Surface A /synthesis call holding the sole global synthesis permit.
	doneFirst := make(chan int, 1)
	go func() {
		r, rErr := http.Post(env.ts.URL+"/synthesis?speaker=3", "application/json", strings.NewReader(`{"accent_phrases":[]}`))
		if rErr != nil {
			doneFirst <- 0
			return
		}
		_, _ = io.ReadAll(r.Body)
		r.Body.Close()
		doneFirst <- r.StatusCode
	}()
	<-entered

	// /v1/status must report in_flight == 1 while synthesis holds the global permit.
	respBusy, err := http.Get(env.ts.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.NewDecoder(respBusy.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	respBusy.Body.Close()
	if st.InFlight != 1 {
		t.Fatalf("in_flight while Surface A synthesis active = %d, want 1", st.InFlight)
	}

	// Second Surface A /synthesis call blocks on global semaphore and honors client cancel.
	cancelCtx, cancel := context.WithTimeout(context.Background(), 35*time.Millisecond)
	defer cancel()
	req2, _ := http.NewRequestWithContext(cancelCtx, http.MethodPost, env.ts.URL+"/synthesis?speaker=3", strings.NewReader(`{"accent_phrases":[]}`))
	req2.Header.Set("Content-Type", "application/json")
	if resp2, err2 := http.DefaultClient.Do(req2); err2 == nil {
		resp2.Body.Close()
		t.Fatalf("expected 2nd /synthesis to time out waiting on global cap, got status %d", resp2.StatusCode)
	}

	// Release first request and verify in_flight returns to 0.
	close(release)
	if code := <-doneFirst; code != http.StatusOK {
		t.Fatalf("first /synthesis status = %d, want 200", code)
	}
	if snap := env.pool.Status(); snap.InFlight != 0 {
		t.Fatalf("in_flight after /synthesis release = %d, want 0", snap.InFlight)
	}
}
