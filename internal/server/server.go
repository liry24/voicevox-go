package server

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/chunker"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/mem"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/version"
)

const (
	// DefaultMaxTextRunes caps total input text runes accepted by POST /v1/tts.
	DefaultMaxTextRunes = 1000

	maxAudioQueryBodyBytes = 10 << 20 // 10 MiB
	maxControlBodyBytes    = 1 << 20  // 1 MiB
	engineManifestUUID     = "6f61f12d-52d7-4f88-a76c-4eb11a4f7841"
	// 1x1 transparent PNG encoded in base64 for EngineManifest.icon compatibility.
	transparentPNGIconB64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

// Deps groups all dependencies needed to construct the Dual-Surface HTTP handler.
type Deps struct {
	Catalog            *catalog.Catalog
	Pool               *pool.Pool
	Engine             core.Engine
	OpusFactory        opus.Factory
	Reclaimer          mem.Reclaimer
	APIKey             string
	MaxChunkRunes      int
	MaxTextRunes       int
	MaxAudioQueryRunes int
	AllowExitOnUnload  bool
	OnShutdown         func()
	Clock              func() time.Time
	Logger             *slog.Logger
}

// Server serves Surface A (VOICEVOX Engine compatible) and Surface B (/v1/*) endpoints
// with atomic draining state management for on-demand worker shutdown.
type Server struct {
	catalog            *catalog.Catalog
	pool               *pool.Pool
	engine             core.Engine
	opusPool           *opus.Pool
	reclaimer          mem.Reclaimer
	apiKey             string
	maxChunkRunes      int
	maxTextRunes       int
	maxAudioQueryRunes int
	allowExitOnUnload  bool
	onShutdown         func()
	now                func() time.Time
	logger             *slog.Logger
	handler            http.Handler
	speakersJSON       []byte

	stateMu      sync.Mutex
	draining     bool
	inFlight     int64
	lastActive   time.Time
	shutdownOnce sync.Once
}

// New constructs a Server implementing http.Handler and lifecycle draining methods.
func New(deps Deps) *Server {
	logger := deps.Logger
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	opusFactory := deps.OpusFactory
	if opusFactory == nil {
		opusFactory = opus.NewEncoder
	}
	reclaimer := deps.Reclaimer
	if reclaimer == nil {
		reclaimer = mem.DefaultReclaimer{}
	}
	maxChunkRunes := deps.MaxChunkRunes
	if maxChunkRunes <= 0 {
		maxChunkRunes = chunker.DefaultMaxRunes
	}
	maxTextRunes := deps.MaxTextRunes
	if maxTextRunes <= 0 {
		maxTextRunes = DefaultMaxTextRunes
	}
	maxAudioQueryRunes := deps.MaxAudioQueryRunes
	if maxAudioQueryRunes <= 0 {
		maxAudioQueryRunes = maxChunkRunes
	}
	clock := deps.Clock
	if clock == nil {
		clock = time.Now
	}

	speakersJSON := []byte("[]")
	if deps.Catalog != nil {
		if encoded, err := json.Marshal(deps.Catalog.Speakers()); err == nil {
			speakersJSON = encoded
		} else {
			logger.Warn("failed to pre-serialize speakers JSON", "error", err)
		}
	}

	s := &Server{
		catalog:            deps.Catalog,
		pool:               deps.Pool,
		engine:             deps.Engine,
		opusPool:           opus.NewPool(opusFactory, opus.DefaultPoolPerBitrate),
		reclaimer:          reclaimer,
		apiKey:             deps.APIKey,
		maxChunkRunes:      maxChunkRunes,
		maxTextRunes:       maxTextRunes,
		maxAudioQueryRunes: maxAudioQueryRunes,
		allowExitOnUnload:  deps.AllowExitOnUnload,
		onShutdown:         deps.OnShutdown,
		now:                clock,
		logger:             logger,
		speakersJSON:       speakersJSON,
		lastActive:         clock(),
	}

	mux := http.NewServeMux()

	// Surface A: Official VOICEVOX Engine compatible endpoints.
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /version", s.handleVersion)
	mux.HandleFunc("GET /core_versions", s.handleCoreVersions)
	mux.HandleFunc("GET /engine_manifest", s.handleEngineManifest)
	mux.HandleFunc("GET /speakers", s.handleSpeakers)
	mux.HandleFunc("GET /speaker_info", s.handleSpeakerInfo)
	mux.HandleFunc("POST /audio_query", s.handleAudioQuery)
	mux.HandleFunc("POST /synthesis", s.handleSynthesis)
	mux.HandleFunc("POST /initialize_speaker", s.handleInitializeSpeaker)
	mux.HandleFunc("GET /is_initialized_speaker", s.handleIsInitializedSpeaker)

	// Surface B: Low-latency & memory control endpoints (/v1/*).
	mux.HandleFunc("GET /v1/speakers", s.handleSpeakers)
	mux.HandleFunc("POST /v1/tts", s.handleV1TTS)
	mux.HandleFunc("POST /v1/prewarm", s.handleV1Prewarm)
	mux.HandleFunc("POST /v1/unload", s.handleV1Unload)
	mux.HandleFunc("GET /v1/status", s.handleV1Status)
	mux.HandleFunc("PUT /v1/pool/policy", s.handleV1PoolPolicy)

	s.handler = s.withMiddleware(mux)
	return s
}

// NewHandler creates the HTTP handler serving Surface A (VOICEVOX Engine compatible)
// and Surface B (/v1/* low-latency & memory management endpoints).
func NewHandler(deps Deps) http.Handler {
	return New(deps)
}

// ServeHTTP dispatches incoming HTTP requests through draining and auth middleware.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.handler.ServeHTTP(w, r)
}

// Close releases pooled Opus encoders held by the server.
func (s *Server) Close() error {
	if s.opusPool != nil {
		return s.opusPool.Close()
	}
	return nil
}

// BeginDrain atomically transitions the server to Draining mode so new requests
// immediately receive 503 worker_draining with Connection: close.
// Returns true if this call performed the Serving -> Draining transition.
func (s *Server) BeginDrain() bool {
	s.stateMu.Lock()
	if s.draining {
		s.stateMu.Unlock()
		return false
	}
	s.draining = true
	s.stateMu.Unlock()
	return true
}

// IsDraining reports whether the server has entered Draining mode.
func (s *Server) IsDraining() bool {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.draining
}

// TryDrainIfIdle atomically verifies that no HTTP requests are in flight, the pool is idle,
// and continuous idleness has lasted at least ttl, transitioning to Draining under stateMu.
func (s *Server) TryDrainIfIdle(ttl time.Duration) bool {
	if ttl <= 0 {
		return false
	}
	s.stateMu.Lock()
	if s.draining || s.inFlight != 0 {
		s.stateMu.Unlock()
		return false
	}
	idle, poolLastIdle := s.pool.IdleState()
	if !idle {
		s.stateMu.Unlock()
		return false
	}
	last := s.lastActive
	if poolLastIdle.After(last) {
		last = poolLastIdle
	}
	if s.now().Sub(last) < ttl {
		s.stateMu.Unlock()
		return false
	}
	s.draining = true
	s.stateMu.Unlock()
	s.triggerShutdown()
	return true
}

func (s *Server) triggerShutdown() {
	if s.onShutdown == nil {
		return
	}
	s.shutdownOnce.Do(s.onShutdown)
}

func (s *Server) withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rw := &statusResponseWriter{ResponseWriter: w, status: http.StatusOK}

		defer func() {
			if rec := recover(); rec != nil {
				if rec == http.ErrAbortHandler {
					panic(rec)
				}
				s.logger.Error("http handler panic recovered", "panic", rec, "method", r.Method, "path", r.URL.Path)
				if !rw.wroteHeader {
					writeJSONError(rw, http.StatusInternalServerError, "internal server error")
				}
			}
			s.logger.Info("http request",
				"method", r.Method,
				"path", r.URL.Path,
				"status", rw.status,
				"duration_ms", time.Since(start).Milliseconds(),
			)
		}()

		s.stateMu.Lock()
		if s.draining {
			s.stateMu.Unlock()
			rw.Header().Set("Connection", "close")
			writeJSONCodeError(rw, http.StatusServiceUnavailable, "worker_draining", "server is shutting down")
			return
		}
		s.inFlight++
		s.stateMu.Unlock()

		defer func() {
			s.stateMu.Lock()
			s.inFlight--
			s.lastActive = s.now()
			s.stateMu.Unlock()
		}()

		isPublicProbe := (r.Method == http.MethodGet || r.Method == http.MethodHead) &&
			(r.URL.Path == "/version" || r.URL.Path == "/health")
		if s.apiKey != "" && !isPublicProbe {
			if !s.authorize(r.Header.Get("Authorization")) {
				writeJSONError(rw, http.StatusUnauthorized, "unauthorized")
				return
			}
		}

		next.ServeHTTP(rw, r)
	})
}

func (s *Server) authorize(header string) bool {
	const prefix = "Bearer "
	if len(header) <= len(prefix) || !strings.EqualFold(header[:len(prefix)], prefix) {
		return false
	}
	token := header[len(prefix):]
	return subtle.ConstantTimeCompare([]byte(token), []byte(s.apiKey)) == 1
}

type statusResponseWriter struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
}

func (w *statusResponseWriter) WriteHeader(code int) {
	if !w.wroteHeader {
		w.status = code
		w.wroteHeader = true
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusResponseWriter) Write(p []byte) (int, error) {
	if !w.wroteHeader {
		w.wroteHeader = true
	}
	return w.ResponseWriter.Write(p)
}

func (w *statusResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *statusResponseWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

type healthResponse struct {
	Status  string `json:"status"`
	Version string `json:"version"`
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, healthResponse{
		Status:  "ok",
		Version: version.Version,
	})
}

func (s *Server) handleVersion(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, version.Version)
}

func (s *Server) handleCoreVersions(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, []string{s.engine.Version()})
}

type engineManifestResponse struct {
	ManifestVersion           string          `json:"manifest_version"`
	Name                      string          `json:"name"`
	BrandName                 string          `json:"brand_name"`
	UUID                      string          `json:"uuid"`
	URL                       string          `json:"url"`
	Icon                      string          `json:"icon"`
	DefaultSamplingRate       int             `json:"default_sampling_rate"`
	FrameRate                 float64         `json:"frame_rate"`
	TermsOfService            string          `json:"terms_of_service"`
	UpdateInfos               []any           `json:"update_infos"`
	DependencyLicenses        []any           `json:"dependency_licenses"`
	SupportedVVLibManifestVer *string         `json:"supported_vvlib_manifest_version"`
	SupportedFeatures         map[string]bool `json:"supported_features"`
}

func (s *Server) handleEngineManifest(w http.ResponseWriter, _ *http.Request) {
	resp := engineManifestResponse{
		ManifestVersion:           "0.13.1",
		Name:                      "voicevox-go",
		BrandName:                 "VOICEVOX",
		UUID:                      engineManifestUUID,
		URL:                       "https://github.com/liry24/voicevox-go",
		Icon:                      transparentPNGIconB64,
		DefaultSamplingRate:       core.NativeSamplingRate,
		FrameRate:                 93.75,
		TermsOfService:            "See /usr/share/licenses/voicevox-go/TERMS.txt and THIRD_PARTY_NOTICES.md",
		UpdateInfos:               []any{},
		DependencyLicenses:        []any{},
		SupportedVVLibManifestVer: nil,
		SupportedFeatures: map[string]bool{
			"adjust_mora_pitch":       true,
			"adjust_phoneme_length":   true,
			"adjust_speed_scale":      true,
			"adjust_pitch_scale":      true,
			"adjust_intonation_scale": true,
			"adjust_volume_scale":     true,
			"adjust_pause_length":     false,
			"interrogative_upspeak":   true,
			"synthesis_morphing":      false,
			"sing":                    false,
			"manage_library":          false,
			"return_resource_url":     false,
			"apply_katakana_english":  false,
			"streaming_synthesis":     false,
		},
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleSpeakers(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Content-Length", strconv.Itoa(len(s.speakersJSON)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(s.speakersJSON)
}

type styleInfoResponse struct {
	ID           uint32   `json:"id"`
	Icon         string   `json:"icon"`
	Portrait     *string  `json:"portrait"`
	VoiceSamples []string `json:"voice_samples"`
}

type speakerInfoResponse struct {
	Policy     string              `json:"policy"`
	Portrait   string              `json:"portrait"`
	StyleInfos []styleInfoResponse `json:"style_infos"`
}

func (s *Server) handleSpeakerInfo(w http.ResponseWriter, r *http.Request) {
	uuid := strings.TrimSpace(r.URL.Query().Get("speaker_uuid"))
	if uuid == "" {
		writeJSONError(w, http.StatusBadRequest, "missing required query parameter: speaker_uuid")
		return
	}
	sp, ok := s.catalog.SpeakerByUUID(uuid)
	if !ok {
		writeJSONError(w, http.StatusNotFound, fmt.Sprintf("speaker %q not found", uuid))
		return
	}
	styleInfos := make([]styleInfoResponse, 0, len(sp.Styles))
	for _, st := range sp.Styles {
		styleInfos = append(styleInfos, styleInfoResponse{
			ID:           st.ID,
			Icon:         "",
			Portrait:     nil,
			VoiceSamples: []string{},
		})
	}
	writeJSON(w, http.StatusOK, speakerInfoResponse{
		Policy:     "See /usr/share/licenses/voicevox-go/TERMS.txt and THIRD_PARTY_NOTICES.md",
		Portrait:   "",
		StyleInfos: styleInfos,
	})
}

func (s *Server) handleAudioQuery(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	if !q.Has("text") {
		writeJSONError(w, http.StatusBadRequest, "missing required query parameter: text")
		return
	}
	text := q.Get("text")
	if utf8.RuneCountInString(text) > s.maxAudioQueryRunes {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("text exceeds maximum length of %d runes", s.maxAudioQueryRunes))
		return
	}

	styleID, err := parseRequiredStyleID(r, "speaker")
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	lease, err := s.pool.Acquire(r.Context(), styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	defer lease.Release()

	queryJSON, err := s.engine.CreateAudioQuery(text, styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}

	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(queryJSON)
}

func (s *Server) handleSynthesis(w http.ResponseWriter, r *http.Request) {
	styleID, err := parseRequiredStyleID(r, "speaker")
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	upspeak, err := parseOptionalBool(r, "enable_interrogative_upspeak", true)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	body, err := readBodyLimited(w, r, maxAudioQueryBodyBytes)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	normalized, err := core.NormalizeAudioQueryForNative24k(body)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	lease, err := s.pool.Acquire(r.Context(), styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	defer lease.Release()

	if be, ok := s.engine.(core.BorrowedEngine); ok {
		err := be.SynthesisWith(normalized, styleID, upspeak, func(wav []byte) error {
			w.Header().Set("Content-Type", "audio/wav")
			w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(wav)
			return nil
		})
		if err != nil {
			writePoolOrEngineError(w, r.Context(), err)
		}
		return
	}

	wav, err := s.engine.Synthesis(normalized, styleID, upspeak)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}

	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(wav)
}

func (s *Server) handleInitializeSpeaker(w http.ResponseWriter, r *http.Request) {
	styleID, err := parseRequiredStyleID(r, "speaker")
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	skipReinit, err := parseOptionalBool(r, "skip_reinit", false)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	loaded, err := s.pool.IsLoadedStyle(styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	if skipReinit && loaded {
		w.WriteHeader(http.StatusNoContent)
		return
	}

	lease, err := s.pool.Acquire(r.Context(), styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	lease.Release()
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleIsInitializedSpeaker(w http.ResponseWriter, r *http.Request) {
	styleID, err := parseRequiredStyleID(r, "speaker")
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	loaded, err := s.pool.IsLoadedStyle(styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	writeJSON(w, http.StatusOK, loaded)
}

type ttsRequest struct {
	Text              string   `json:"text"`
	StyleID           *uint32  `json:"style_id"`
	SpeedScale        *float64 `json:"speed_scale"`
	PitchScale        *float64 `json:"pitch_scale"`
	IntonationScale   *float64 `json:"intonation_scale"`
	VolumeScale       *float64 `json:"volume_scale"`
	PrePhonemeLength  *float64 `json:"pre_phoneme_length"`
	PostPhonemeLength *float64 `json:"post_phoneme_length"`
	OutputFormat      string   `json:"output_format"`
	OpusBitrate       int      `json:"opus_bitrate"`
	Stream            bool     `json:"stream"`
}

func (s *Server) handleV1TTS(w http.ResponseWriter, r *http.Request) {
	var req ttsRequest
	if err := decodeJSONBody(w, r, maxControlBodyBytes, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if req.StyleID == nil {
		writeJSONError(w, http.StatusBadRequest, "style_id is required")
		return
	}
	if utf8.RuneCountInString(req.Text) > s.maxTextRunes {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("text exceeds maximum length of %d runes", s.maxTextRunes))
		return
	}
	chunks := chunker.Split(req.Text, s.maxChunkRunes)
	if len(chunks) == 0 {
		writeJSONError(w, http.StatusBadRequest, "text must not be empty")
		return
	}

	format := req.OutputFormat
	if format == "" {
		format = "length_prefixed_opus"
	}
	if format != "length_prefixed_opus" && format != "wav" {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("unsupported output_format %q (expected length_prefixed_opus or wav)", format))
		return
	}

	bitrate, err := opus.ValidateBitrate(req.OpusBitrate)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	speed := defaultFloat(req.SpeedScale, 1.0)
	pitch := defaultFloat(req.PitchScale, 0.0)
	intonation := defaultFloat(req.IntonationScale, 1.0)
	volume := defaultFloat(req.VolumeScale, 1.0)
	prePhoneme := defaultFloat(req.PrePhonemeLength, 0.0)
	postPhoneme := defaultFloat(req.PostPhonemeLength, 0.0)

	if err := validateScales(speed, pitch, intonation, volume, prePhoneme, postPhoneme); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	styleID := *req.StyleID
	loadStart := time.Now()
	lease, err := s.pool.Acquire(r.Context(), styleID)
	loadMs := time.Since(loadStart).Milliseconds()
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	metrics := &ttsMetrics{
		loadMs:  loadMs,
		slotHit: lease.Hit,
		modelID: lease.ModelID.String(),
	}

	useRenderPCM := format == "length_prefixed_opus" && s.catalog.StyleType(styleID) == "streaming_talk"
	zero := 0.0

	synthChunkWith := func(ctx context.Context, i int, chunk string, fn func(pcm []byte) error) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		qStart := time.Now()
		queryJSON, err := s.engine.CreateAudioQuery(chunk, styleID)
		if err != nil {
			metrics.queryNs.Add(time.Since(qStart).Nanoseconds())
			return err
		}

		chunkPre := &zero
		if i == 0 {
			chunkPre = &prePhoneme
		}
		chunkPost := &zero
		if i == len(chunks)-1 {
			chunkPost = &postPhoneme
		}

		patched, err := core.ApplyAudioQueryOverrides(queryJSON, core.AudioQueryOverrides{
			SpeedScale:        &speed,
			PitchScale:        &pitch,
			IntonationScale:   &intonation,
			VolumeScale:       &volume,
			PrePhonemeLength:  chunkPre,
			PostPhonemeLength: chunkPost,
		})
		metrics.queryNs.Add(time.Since(qStart).Nanoseconds())
		if err != nil {
			return fmt.Errorf("patch audio_query: %w", err)
		}

		if err := ctx.Err(); err != nil {
			return err
		}

		validateAndCall := func(pcm []byte) error {
			if len(pcm)%2 != 0 {
				return wavDecodeError{msg: fmt.Sprintf("unexpected odd PCM byte length: %d", len(pcm))}
			}
			metrics.pcmBytes.Add(int64(len(pcm)))
			return fn(pcm)
		}
		sStart := time.Now()
		if useRenderPCM {
			err = s.renderPCMWith(patched, styleID, validateAndCall)
			if errors.Is(err, core.ErrStyleNotFound) {
				// Defensive fallback to Synthesis if a model lacks StreamingTalkDomain at runtime.
				err = s.synthesizePCMWith(patched, styleID, validateAndCall)
			}
			metrics.synthNs.Add(time.Since(sStart).Nanoseconds())
			return err
		}
		err = s.synthesizePCMWith(patched, styleID, validateAndCall)
		metrics.synthNs.Add(time.Since(sStart).Nanoseconds())
		return err
	}

	if req.Stream && format == "length_prefixed_opus" {
		s.handleV1TTSStream(w, r, lease, chunks, bitrate, metrics, synthChunkWith)
		return
	}

	defer lease.Release()

	if format == "wav" {
		var combinedPCM []byte
		for i, chunk := range chunks {
			errPCM := synthChunkWith(r.Context(), i, chunk, func(pcm []byte) error {
				combinedPCM = append(combinedPCM, pcm...)
				return nil
			})
			if errPCM != nil {
				writeSynthesisError(w, r.Context(), errPCM)
				return
			}
		}
		lease.Release()
		if err := r.Context().Err(); err != nil {
			return
		}
		wavOut := EncodeWAV24kMono(combinedPCM)
		metrics.writeHeaders(w.Header())
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("Content-Length", strconv.Itoa(len(wavOut)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(wavOut)
		return
	}

	var (
		enc        opus.Encoder
		se         *opus.StreamEncoder
		opusStream []byte
	)
	defer func() {
		if enc != nil {
			s.opusPool.Release(bitrate, enc)
		}
	}()

	for i, chunk := range chunks {
		errPCM := synthChunkWith(r.Context(), i, chunk, func(pcm []byte) error {
			if err := r.Context().Err(); err != nil {
				return err
			}
			if enc == nil {
				var acqErr error
				enc, acqErr = s.opusPool.Acquire(bitrate)
				if acqErr != nil {
					return fmt.Errorf("create opus encoder: %w", acqErr)
				}
				se = opus.NewStreamEncoder(enc)
			}
			var encErr error
			oStart := time.Now()
			opusStream, encErr = se.WritePCM(pcm, opusStream)
			metrics.opusNs.Add(time.Since(oStart).Nanoseconds())
			return encErr
		})
		if errPCM != nil {
			writeSynthesisError(w, r.Context(), errPCM)
			return
		}
	}

	// Release the VVM slot lease before flushing the final Opus frame and writing the response.
	lease.Release()
	if err := r.Context().Err(); err != nil {
		return
	}

	if se != nil {
		oStart := time.Now()
		opusStream, err = se.Flush(opusStream)
		metrics.opusNs.Add(time.Since(oStart).Nanoseconds())
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("encode opus stream: %v", err))
			return
		}
	}

	metrics.writeHeaders(w.Header())
	w.Header().Set("Content-Type", "application/x-length-prefixed-opus")
	w.Header().Set("Content-Length", strconv.Itoa(len(opusStream)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(opusStream)
}

type ttsMetrics struct {
	loadMs   int64
	slotHit  bool
	modelID  string
	queryNs  atomic.Int64
	synthNs  atomic.Int64
	opusNs   atomic.Int64
	pcmBytes atomic.Int64
}

func (m *ttsMetrics) audioMs() int64 {
	return (m.pcmBytes.Load() * 1000) / int64(core.NativeSamplingRate*2)
}

func (m *ttsMetrics) writeBaseHeaders(h http.Header) {
	h.Set("X-VV-Load-Ms", strconv.FormatInt(m.loadMs, 10))
	if m.slotHit {
		h.Set("X-VV-Slot-Hit", "1")
	} else {
		h.Set("X-VV-Slot-Hit", "0")
	}
	if m.modelID != "" {
		h.Set("X-VV-Model-Id", m.modelID)
	}
}

func (m *ttsMetrics) writeTimingHeaders(h http.Header) {
	h.Set("X-VV-Query-Ms", strconv.FormatInt(m.queryNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Synth-Ms", strconv.FormatInt(m.synthNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Opus-Ms", strconv.FormatInt(m.opusNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Audio-Ms", strconv.FormatInt(m.audioMs(), 10))
}

func (m *ttsMetrics) writeHeaders(h http.Header) {
	m.writeBaseHeaders(h)
	m.writeTimingHeaders(h)
}

const (
	streamPCMBufInitialCap = 64 * 1024
	streamPCMBufMaxCap     = 512 * 1024
)

var streamPCMBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 0, streamPCMBufInitialCap)
		return &b
	},
}

func getStreamPCMBuf(n int) *[]byte {
	if n <= 0 {
		return nil
	}
	if n > streamPCMBufMaxCap {
		b := make([]byte, n)
		return &b
	}
	bp := streamPCMBufPool.Get().(*[]byte)
	b := *bp
	if cap(b) < n {
		b = make([]byte, n)
	} else {
		b = b[:n]
	}
	*bp = b
	return bp
}

func putStreamPCMBuf(bp *[]byte) {
	if bp == nil || cap(*bp) > streamPCMBufMaxCap {
		return
	}
	*bp = (*bp)[:0]
	streamPCMBufPool.Put(bp)
}

type ttsChunkResult struct {
	buf *[]byte
	err error
}

func (r ttsChunkResult) pcmBytes() []byte {
	if r.buf == nil {
		return nil
	}
	return *r.buf
}

func (s *Server) handleV1TTSStream(
	w http.ResponseWriter,
	r *http.Request,
	lease *pool.Lease,
	chunks []string,
	bitrate int,
	metrics *ttsMetrics,
	synthChunkWith func(ctx context.Context, i int, chunk string, fn func(pcm []byte) error) error,
) {
	singleChunk := len(chunks) == 1
	pipeCtx, pipeCancel := context.WithCancel(r.Context())
	ch := make(chan ttsChunkResult, 1)
	done := make(chan struct{})

	// Depth-1 prefetch producer overlaps synthesis of chunk i+1 with Opus encode/write of chunk i.
	go func() {
		defer close(done)
		defer close(ch)
		defer lease.Release()
		for i, chunk := range chunks {
			var owned *[]byte
			err := synthChunkWith(pipeCtx, i, chunk, func(pcm []byte) error {
				if len(pcm) > 0 {
					owned = getStreamPCMBuf(len(pcm))
					copy(*owned, pcm)
				}
				return nil
			})
			select {
			case ch <- ttsChunkResult{buf: owned, err: err}:
			case <-pipeCtx.Done():
				putStreamPCMBuf(owned)
				return
			}
			if err != nil {
				return
			}
		}
	}()
	defer func() {
		pipeCancel()
		<-done
		for rem := range ch {
			putStreamPCMBuf(rem.buf)
		}
	}()

	first, ok := <-ch
	if !ok {
		return
	}
	if first.err != nil {
		putStreamPCMBuf(first.buf)
		writeSynthesisError(w, r.Context(), first.err)
		return
	}

	enc, err := s.opusPool.Acquire(bitrate)
	if err != nil {
		putStreamPCMBuf(first.buf)
		writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("create opus encoder: %v", err))
		return
	}
	defer s.opusPool.Release(bitrate, enc)

	se := opus.NewStreamEncoder(enc)
	firstPCM := first.pcmBytes()
	oStart := time.Now()
	outBuf, err := se.WritePCM(firstPCM, make([]byte, 0, max(256, len(firstPCM)/8)))
	if err == nil && singleChunk {
		outBuf, err = se.Flush(outBuf)
	}
	metrics.opusNs.Add(time.Since(oStart).Nanoseconds())
	putStreamPCMBuf(first.buf)
	first.buf = nil
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("encode opus stream: %v", err))
		return
	}

	flusher, _ := w.(http.Flusher)
	metrics.writeBaseHeaders(w.Header())
	if singleChunk {
		metrics.writeTimingHeaders(w.Header())
	} else {
		w.Header().Add("Trailer", "X-VV-Query-Ms, X-VV-Synth-Ms, X-VV-Opus-Ms, X-VV-Audio-Ms")
	}
	w.Header().Set("Content-Type", "application/x-opus-le32")
	w.WriteHeader(http.StatusOK)
	if len(outBuf) > 0 {
		if _, err := w.Write(outBuf); err != nil {
			return
		}
	}
	if flusher != nil {
		flusher.Flush()
	}

	for res := range ch {
		if res.err != nil {
			putStreamPCMBuf(res.buf)
			if r.Context().Err() != nil {
				return
			}
			s.logger.Warn("streaming /v1/tts aborted after chunk error", "error", res.err)
			pipeCancel()
			<-done
			for rem := range ch {
				putStreamPCMBuf(rem.buf)
			}
			panic(http.ErrAbortHandler)
		}
		oStart = time.Now()
		outBuf, err = se.WritePCM(res.pcmBytes(), outBuf[:0])
		metrics.opusNs.Add(time.Since(oStart).Nanoseconds())
		putStreamPCMBuf(res.buf)
		if err != nil {
			s.logger.Warn("streaming /v1/tts aborted after opus encode error", "error", err)
			pipeCancel()
			<-done
			for rem := range ch {
				putStreamPCMBuf(rem.buf)
			}
			panic(http.ErrAbortHandler)
		}
		if len(outBuf) > 0 {
			if _, err := w.Write(outBuf); err != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	if err := r.Context().Err(); err != nil {
		return
	}
	if !singleChunk {
		oStart = time.Now()
		outBuf, err = se.Flush(outBuf[:0])
		metrics.opusNs.Add(time.Since(oStart).Nanoseconds())
		if err != nil {
			s.logger.Warn("streaming /v1/tts aborted after opus flush error", "error", err)
			pipeCancel()
			<-done
			for rem := range ch {
				putStreamPCMBuf(rem.buf)
			}
			panic(http.ErrAbortHandler)
		}
		if len(outBuf) > 0 {
			if _, err := w.Write(outBuf); err != nil {
				return
			}
		}
		metrics.writeTimingHeaders(w.Header())
	}
	if flusher != nil {
		flusher.Flush()
	}
}

type prewarmRequest struct {
	StyleIDs  []uint32 `json:"style_ids"`
	Unclaimed bool     `json:"unclaimed"`
}

type prewarmResponse struct {
	Results []pool.PrewarmResult `json:"results"`
	RSSMB   float64              `json:"rss_mb"`
}

type wavDecodeError struct {
	msg string
}

func (e wavDecodeError) Error() string { return e.msg }

func (s *Server) renderPCMWith(patched []byte, styleID uint32, fn func(pcm []byte) error) error {
	if be, ok := s.engine.(core.BorrowedEngine); ok {
		return be.RenderPCMWith(patched, styleID, true, fn)
	}
	pcm, err := s.engine.RenderPCM(patched, styleID, true)
	if err != nil {
		return err
	}
	return fn(pcm)
}

func (s *Server) synthesizePCMWith(patched []byte, styleID uint32, fn func(pcm []byte) error) error {
	decodeAndCall := func(wavBytes []byte) error {
		pcm, sr, ch, bps, err := ExtractPCMFromWAV(wavBytes)
		if err != nil {
			return wavDecodeError{msg: fmt.Sprintf("decode synthesized wav: %v", err)}
		}
		if sr != core.NativeSamplingRate || ch != 1 || bps != 16 {
			return wavDecodeError{msg: fmt.Sprintf("unexpected native synthesis format: %dHz %dch %dbit", sr, ch, bps)}
		}
		return fn(pcm)
	}
	if be, ok := s.engine.(core.BorrowedEngine); ok {
		return be.SynthesisWith(patched, styleID, true, decodeAndCall)
	}
	wavBytes, err := s.engine.Synthesis(patched, styleID, true)
	if err != nil {
		return err
	}
	return decodeAndCall(wavBytes)
}

func writeSynthesisError(w http.ResponseWriter, ctx context.Context, err error) {
	var decErr wavDecodeError
	if errors.As(err, &decErr) {
		writeJSONError(w, http.StatusInternalServerError, decErr.Error())
		return
	}
	writePoolOrEngineError(w, ctx, err)
}

func (s *Server) handleV1Prewarm(w http.ResponseWriter, r *http.Request) {
	var req prewarmRequest
	if err := decodeJSONBody(w, r, maxControlBodyBytes, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if len(req.StyleIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "style_ids must contain at least one ID")
		return
	}

	results, rssMB, err := s.pool.Prewarm(r.Context(), req.StyleIDs, req.Unclaimed)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	writeJSON(w, http.StatusOK, prewarmResponse{
		Results: results,
		RSSMB:   rssMB,
	})
}

type unloadRequest struct {
	All          bool     `json:"all"`
	StyleIDs     []uint32 `json:"style_ids"`
	ExitWhenIdle bool     `json:"exit_when_idle"`
}

type unloadResponse struct {
	pool.UnloadResult
	Exiting bool `json:"exiting"`
}

func (s *Server) handleV1Unload(w http.ResponseWriter, r *http.Request) {
	var req unloadRequest
	if err := decodeJSONBody(w, r, maxControlBodyBytes, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if !req.All && len(req.StyleIDs) == 0 {
		writeJSONError(w, http.StatusBadRequest, "either all=true or non-empty style_ids is required")
		return
	}

	if req.All && req.ExitWhenIdle && s.allowExitOnUnload {
		s.BeginDrain()
		res, err := s.pool.UnloadAll()
		w.Header().Set("Connection", "close")
		if err != nil {
			writePoolOrEngineError(w, r.Context(), err)
			s.triggerShutdown()
			return
		}
		writeJSON(w, http.StatusOK, unloadResponse{
			UnloadResult: res,
			Exiting:      true,
		})
		s.triggerShutdown()
		return
	}

	res, err := s.pool.Unload(req.All, req.StyleIDs)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	writeJSON(w, http.StatusOK, unloadResponse{
		UnloadResult: res,
		Exiting:      false,
	})
}

type statusResponse struct {
	Version         string `json:"version"`
	CoreVersion     string `json:"core_version"`
	Allocator       string `json:"allocator"`
	CatalogVVMs     int    `json:"catalog_vvms"`
	CatalogSpeakers int    `json:"catalog_speakers"`
	pool.StatusSnapshot
}

func (s *Server) handleV1Status(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, statusResponse{
		Version:         version.Version,
		CoreVersion:     s.engine.Version(),
		Allocator:       s.reclaimer.Allocator(),
		CatalogVVMs:     s.catalog.VVMCount(),
		CatalogSpeakers: s.catalog.SpeakerCount(),
		StatusSnapshot:  s.pool.Status(),
	})
}

type poolPolicyRequest struct {
	BaseSlots                  *int     `json:"base_slots"`
	MaxSlots                   *int     `json:"max_slots"`
	BaseIdleTTLSeconds         *float64 `json:"base_idle_ttl_seconds"`
	BurstIdleTTLSeconds        *float64 `json:"burst_idle_ttl_seconds"`
	MinDwellTTLSeconds         *float64 `json:"min_dwell_ttl_seconds"`
	UnclaimedPrewarmTTLSeconds *float64 `json:"unclaimed_prewarm_ttl_seconds"`
	MaxRSSMB                   *int     `json:"max_rss_mb"`
	PurgeOnEvict               *bool    `json:"purge_on_evict"`
	FreeOSMemOnIdle            *bool    `json:"free_os_mem_on_idle"`
}

func parseOptionalSeconds(name string, ptr *float64, allowZero bool) (*time.Duration, error) {
	if ptr == nil {
		return nil, nil
	}
	v := *ptr
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil, fmt.Errorf("%s must be finite", name)
	}
	if v < 0 || (!allowZero && v == 0) {
		if allowZero {
			return nil, fmt.Errorf("%s must be >= 0", name)
		}
		return nil, fmt.Errorf("%s must be > 0", name)
	}
	// Guard against int64 time.Duration overflow (~290 years).
	if v > 365*24*3600 {
		return nil, fmt.Errorf("%s exceeds maximum allowed duration", name)
	}
	d := time.Duration(v * float64(time.Second))
	return &d, nil
}

func (s *Server) handleV1PoolPolicy(w http.ResponseWriter, r *http.Request) {
	var req poolPolicyRequest
	if err := decodeJSONBody(w, r, maxControlBodyBytes, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	baseTTL, err := parseOptionalSeconds("base_idle_ttl_seconds", req.BaseIdleTTLSeconds, false)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	burstTTL, err := parseOptionalSeconds("burst_idle_ttl_seconds", req.BurstIdleTTLSeconds, false)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	minDwellTTL, err := parseOptionalSeconds("min_dwell_ttl_seconds", req.MinDwellTTLSeconds, true)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	unclaimedTTL, err := parseOptionalSeconds("unclaimed_prewarm_ttl_seconds", req.UnclaimedPrewarmTTLSeconds, false)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	snap, err := s.pool.UpdatePolicy(pool.PolicyUpdate{
		BaseSlots:           req.BaseSlots,
		MaxSlots:            req.MaxSlots,
		BaseIdleTTL:         baseTTL,
		BurstIdleTTL:        burstTTL,
		MinDwellTTL:         minDwellTTL,
		UnclaimedPrewarmTTL: unclaimedTTL,
		MaxRSSMB:            req.MaxRSSMB,
		PurgeOnEvict:        req.PurgeOnEvict,
		FreeOSMemOnIdle:     req.FreeOSMemOnIdle,
	})
	if err != nil {
		if errors.Is(err, pool.ErrInvalidPolicy) {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func parseRequiredStyleID(r *http.Request, name string) (uint32, error) {
	raw := strings.TrimSpace(r.URL.Query().Get(name))
	if raw == "" {
		return 0, fmt.Errorf("missing required query parameter: %s", name)
	}
	v, err := strconv.ParseUint(raw, 10, 32)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: must be an unsigned 32-bit integer", name, raw)
	}
	return uint32(v), nil
}

func parseOptionalBool(r *http.Request, name string, def bool) (bool, error) {
	q := r.URL.Query()
	if !q.Has(name) {
		return def, nil
	}
	v, err := strconv.ParseBool(strings.TrimSpace(q.Get(name)))
	if err != nil {
		return false, fmt.Errorf("invalid boolean parameter %s=%q", name, q.Get(name))
	}
	return v, nil
}

func readBodyLimited(w http.ResponseWriter, r *http.Request, limit int64) ([]byte, error) {
	r.Body = http.MaxBytesReader(w, r.Body, limit)
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, fmt.Errorf("read request body: %w", err)
	}
	return body, nil
}

func decodeJSONBody(w http.ResponseWriter, r *http.Request, limit int64, dst any) error {
	body, err := readBodyLimited(w, r, limit)
	if err != nil {
		return err
	}
	if len(strings.TrimSpace(string(body))) == 0 {
		return errors.New("request body must not be empty")
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	return nil
}

func defaultFloat(ptr *float64, fallback float64) float64 {
	if ptr == nil {
		return fallback
	}
	return *ptr
}

func validateScales(speed, pitch, intonation, volume, pre, post float64) error {
	for _, val := range []float64{speed, pitch, intonation, volume, pre, post} {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return errors.New("numeric synthesis parameters must be finite")
		}
	}
	if speed <= 0 {
		return errors.New("speed_scale must be > 0")
	}
	if volume < 0 {
		return errors.New("volume_scale must be >= 0")
	}
	if pre < 0 {
		return errors.New("pre_phoneme_length must be >= 0")
	}
	if post < 0 {
		return errors.New("post_phoneme_length must be >= 0")
	}
	return nil
}

func writePoolOrEngineError(w http.ResponseWriter, ctx context.Context, err error) {
	switch {
	case ctx.Err() != nil:
		return
	case errors.Is(err, context.Canceled), errors.Is(err, pool.ErrClosed), errors.Is(err, core.ErrClosed):
		w.Header().Set("Connection", "close")
		writeJSONCodeError(w, http.StatusServiceUnavailable, "worker_draining", "server is shutting down")
	case errors.Is(err, context.DeadlineExceeded):
		writeJSONError(w, http.StatusGatewayTimeout, err.Error())
	case errors.Is(err, pool.ErrStyleNotFound), errors.Is(err, core.ErrStyleNotFound), errors.Is(err, core.ErrModelNotFound):
		writeJSONError(w, http.StatusNotFound, err.Error())
	case errors.Is(err, pool.ErrPoolExhausted):
		w.Header().Set("Retry-After", "1")
		writeJSONCodeError(w, http.StatusTooManyRequests, "pool_exhausted", "all VVM slots are busy")
	default:
		writeJSONError(w, http.StatusInternalServerError, err.Error())
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	data, err := json.Marshal(payload)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to encode JSON response")
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(data)
}

func writeJSONError(w http.ResponseWriter, status int, detail string) {
	data, _ := json.Marshal(struct {
		Detail string `json:"detail"`
	}{Detail: detail})
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(data)
}

func writeJSONCodeError(w http.ResponseWriter, status int, code, detail string) {
	data, _ := json.Marshal(struct {
		Error  string `json:"error"`
		Detail string `json:"detail"`
	}{Error: code, Detail: detail})
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(data)
}
