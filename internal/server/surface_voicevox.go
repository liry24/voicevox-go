package server

import (
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"

	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/version"
)

const (
	maxAudioQueryBodyBytes = 10 << 20 // 10 MiB
	engineManifestUUID     = "6f61f12d-52d7-4f88-a76c-4eb11a4f7841"
	// 1x1 transparent PNG encoded in base64 for EngineManifest.icon compatibility.
	transparentPNGIconB64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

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
	writeBytes(w, "application/json; charset=utf-8", s.speakersJSON)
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

	releaseSynthSlot, err := s.pool.AcquireSynthSlot(r.Context())
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	defer releaseSynthSlot()

	lease, err := s.pool.Acquire(r.Context(), styleID)
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	defer lease.Release()

	releaseGate, err := lease.AcquireSynthGate(r.Context())
	if err != nil {
		writePoolOrEngineError(w, r.Context(), err)
		return
	}
	defer releaseGate()

	if be, ok := s.engine.(core.BorrowedEngine); ok {
		err := be.SynthesisWith(normalized, styleID, upspeak, func(wav []byte) error {
			writeBytes(w, "audio/wav", wav)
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

	writeBytes(w, "audio/wav", wav)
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
