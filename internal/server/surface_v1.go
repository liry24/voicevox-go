package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"time"

	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/tts"
	"github.com/liry24/voicevox-go/internal/version"
)

const (
	maxControlBodyBytes   = 1 << 20 // 1 MiB
	contentTypeBufferedOp = "application/x-length-prefixed-opus"
	contentTypeStreamOp   = "application/x-opus-le32"
)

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
	var body ttsRequest
	if err := decodeJSONBody(w, r, maxControlBodyBytes, &body); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if body.StyleID == nil {
		writeJSONError(w, http.StatusBadRequest, "style_id is required")
		return
	}

	req, err := s.tts.Validate(tts.Request{
		Text:              body.Text,
		StyleID:           *body.StyleID,
		SpeedScale:        defaultFloat(body.SpeedScale, 1.0),
		PitchScale:        defaultFloat(body.PitchScale, 0.0),
		IntonationScale:   defaultFloat(body.IntonationScale, 1.0),
		VolumeScale:       defaultFloat(body.VolumeScale, 1.0),
		PrePhonemeLength:  defaultFloat(body.PrePhonemeLength, 0.0),
		PostPhonemeLength: defaultFloat(body.PostPhonemeLength, 0.0),
		OutputFormat:      body.OutputFormat,
		OpusBitrate:       body.OpusBitrate,
		Stream:            body.Stream,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}

	if body.Stream && req.OutputFormat == tts.FormatLengthPrefixedOpus {
		s.handleV1TTSStream(w, r, req)
		return
	}

	out, metrics, err := s.tts.SynthesizeBuffered(r.Context(), req)
	if err != nil {
		writeSynthesisError(w, r.Context(), err)
		return
	}
	writeTTSHeaders(w.Header(), metrics)
	if req.OutputFormat == tts.FormatWAV {
		writeBytes(w, "audio/wav", out)
		return
	}
	writeBytes(w, contentTypeBufferedOp, out)
}

func (s *Server) handleV1TTSStream(w http.ResponseWriter, r *http.Request, req tts.Request) {
	flusher, _ := w.(http.Flusher)
	var isSingle bool
	committed, metrics, err := s.tts.StreamOpus(
		r.Context(),
		req,
		func(singleChunk bool, m *tts.Metrics) error {
			isSingle = singleChunk
			writeTTSBaseHeaders(w.Header(), m)
			if singleChunk {
				writeTTSTimingHeaders(w.Header(), m)
			} else {
				w.Header().Add("Trailer", "X-VV-Query-Ms, X-VV-Synth-Ms, X-VV-Opus-Ms, X-VV-Audio-Ms")
			}
			w.Header().Set("Content-Type", contentTypeStreamOp)
			w.WriteHeader(http.StatusOK)
			return nil
		},
		func(opusBytes []byte) error {
			if _, wErr := w.Write(opusBytes); wErr != nil {
				return wErr
			}
			if flusher != nil {
				flusher.Flush()
			}
			return nil
		},
	)
	if err != nil {
		if !committed {
			writeSynthesisError(w, r.Context(), err)
			return
		}
		if errors.Is(err, tts.ErrClientWrite) || r.Context().Err() != nil {
			return
		}
		s.logger.Warn("streaming /v1/tts aborted after mid-stream error", "error", err)
		panic(http.ErrAbortHandler)
	}
	if !isSingle && metrics != nil {
		writeTTSTimingHeaders(w.Header(), metrics)
	}
	if flusher != nil {
		flusher.Flush()
	}
}

func writeTTSBaseHeaders(h http.Header, m *tts.Metrics) {
	h.Set("X-VV-Load-Ms", strconv.FormatInt(m.LoadMs, 10))
	if m.SlotHit {
		h.Set("X-VV-Slot-Hit", "1")
	} else {
		h.Set("X-VV-Slot-Hit", "0")
	}
	if m.ModelID != "" {
		h.Set("X-VV-Model-Id", m.ModelID)
	}
	if m.FirstSliceSynthSet.Load() {
		h.Set("X-VV-First-Slice-Synth-Ms", strconv.FormatInt(m.FirstSliceSynthNs.Load()/int64(time.Millisecond), 10))
	}
}

func writeTTSTimingHeaders(h http.Header, m *tts.Metrics) {
	h.Set("X-VV-Query-Ms", strconv.FormatInt(m.QueryNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Synth-Ms", strconv.FormatInt(m.SynthNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Opus-Ms", strconv.FormatInt(m.OpusNs.Load()/int64(time.Millisecond), 10))
	h.Set("X-VV-Audio-Ms", strconv.FormatInt(m.AudioMs(), 10))
}

func writeTTSHeaders(h http.Header, m *tts.Metrics) {
	writeTTSBaseHeaders(h, m)
	writeTTSTimingHeaders(h, m)
}

func writeSynthesisError(w http.ResponseWriter, ctx context.Context, err error) {
	var decErr *tts.DecodeError
	if errors.As(err, &decErr) {
		writeJSONError(w, http.StatusInternalServerError, decErr.Error())
		return
	}
	var opusErr *tts.OpusEncodeError
	if errors.As(err, &opusErr) {
		writeJSONError(w, http.StatusInternalServerError, opusErr.Error())
		return
	}
	writePoolOrEngineError(w, ctx, err)
}

type prewarmRequest struct {
	StyleIDs  []uint32 `json:"style_ids"`
	Unclaimed bool     `json:"unclaimed"`
}

type prewarmResponse struct {
	Results []pool.PrewarmResult `json:"results"`
	RSSMB   float64              `json:"rss_mb"`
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

	exiting := req.All && req.ExitWhenIdle && s.allowExitOnUnload
	var (
		res pool.UnloadResult
		err error
	)
	if exiting {
		s.BeginDrain()
		defer s.triggerShutdown()
		w.Header().Set("Connection", "close")
		res, err = s.pool.UnloadAll()
	} else {
		res, err = s.pool.Unload(req.All, req.StyleIDs)
	}
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	writeJSON(w, http.StatusOK, unloadResponse{
		UnloadResult: res,
		Exiting:      exiting,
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

	var update pool.PolicyUpdate
	ttlFields := []struct {
		name      string
		src       *float64
		dst       **time.Duration
		allowZero bool
	}{
		{"base_idle_ttl_seconds", req.BaseIdleTTLSeconds, &update.BaseIdleTTL, false},
		{"burst_idle_ttl_seconds", req.BurstIdleTTLSeconds, &update.BurstIdleTTL, false},
		{"min_dwell_ttl_seconds", req.MinDwellTTLSeconds, &update.MinDwellTTL, true},
		{"unclaimed_prewarm_ttl_seconds", req.UnclaimedPrewarmTTLSeconds, &update.UnclaimedPrewarmTTL, false},
	}
	for _, f := range ttlFields {
		d, err := parseOptionalSeconds(f.name, f.src, f.allowZero)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		*f.dst = d
	}

	update.BaseSlots = req.BaseSlots
	update.MaxSlots = req.MaxSlots
	update.MaxRSSMB = req.MaxRSSMB
	update.PurgeOnEvict = req.PurgeOnEvict
	update.FreeOSMemOnIdle = req.FreeOSMemOnIdle

	snap, err := s.pool.UpdatePolicy(update)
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
