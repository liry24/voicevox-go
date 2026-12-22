package server

import (
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/chunker"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/mem"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/tts"
)

// DefaultMaxTextRunes caps total input text runes accepted by POST /v1/tts.
const DefaultMaxTextRunes = tts.DefaultMaxTextRunes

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
	tts                *tts.Service
	reclaimer          mem.Reclaimer
	apiKey             string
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
		catalog: deps.Catalog,
		pool:    deps.Pool,
		engine:  deps.Engine,
		tts: tts.New(tts.Config{
			Catalog:       deps.Catalog,
			Pool:          deps.Pool,
			Engine:        deps.Engine,
			OpusFactory:   deps.OpusFactory,
			MaxChunkRunes: maxChunkRunes,
			MaxTextRunes:  maxTextRunes,
		}),
		reclaimer:          reclaimer,
		apiKey:             deps.APIKey,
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

// ServeHTTP dispatches incoming HTTP requests through draining and auth middleware.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.handler.ServeHTTP(w, r)
}

// Close releases pooled Opus encoders held by the server.
func (s *Server) Close() error {
	if s.tts != nil {
		return s.tts.Close()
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
