package server

import (
	"crypto/subtle"
	"net/http"
	"strings"
	"time"
)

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

		shouldTouchActivity := false
		defer func() {
			s.stateMu.Lock()
			s.inFlight--
			if shouldTouchActivity {
				s.lastActive = s.now()
			}
			s.stateMu.Unlock()
		}()

		isReadOnlyMethod := r.Method == http.MethodGet || r.Method == http.MethodHead
		isPublicProbe := isReadOnlyMethod &&
			(r.URL.Path == "/version" || r.URL.Path == "/health")
		if s.apiKey != "" && !isPublicProbe {
			if !s.authorize(r.Header.Get("Authorization")) {
				writeJSONError(rw, http.StatusUnauthorized, "unauthorized")
				return
			}
		}

		// Do not let read-only observability probes (/health, /version, /v1/status)
		// or rejected unauthorized requests extend VV_IDLE_EXIT_TTL.
		isObservabilityProbe := isPublicProbe || (isReadOnlyMethod && r.URL.Path == "/v1/status")
		if !isObservabilityProbe {
			shouldTouchActivity = true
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
