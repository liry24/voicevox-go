package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/pool"
)

type apiError struct {
	Error  string `json:"error,omitempty"`
	Detail string `json:"detail"`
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

func writeBytes(w http.ResponseWriter, contentType string, data []byte) {
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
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
	writeJSON(w, status, apiError{Detail: detail})
}

func writeJSONCodeError(w http.ResponseWriter, status int, code, detail string) {
	writeJSON(w, status, apiError{Error: code, Detail: detail})
}
