package main

import (
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"
)

func TestLoadConfigDefaults(t *testing.T) {
	cfg, err := LoadConfig(func(string) string { return "" })
	if err != nil {
		t.Fatalf("LoadConfig defaults: %v", err)
	}
	if cfg.Host != "" || cfg.Port != "50021" || cfg.CPUNumThreads != 2 {
		t.Fatalf("unexpected network/thread defaults: %+v", cfg)
	}
	if cfg.BaseSlots != 1 || cfg.MaxSlots != 2 || cfg.MaxRSSMB != 2400 {
		t.Fatalf("unexpected pool defaults: %+v", cfg)
	}
	if cfg.MaxChunkRunes != 95 || cfg.MaxTextRunes != 1000 || cfg.MaxAudioQueryRunes != 95 {
		t.Fatalf("unexpected rune limit defaults: %+v", cfg)
	}
	if cfg.BaseIdleTTL != 90*time.Second || cfg.BurstIdleTTL != 45*time.Second ||
		cfg.MinDwellTTL != 30*time.Second || cfg.UnclaimedPrewarmTTL != 30*time.Second {
		t.Fatalf("unexpected TTL defaults: %+v", cfg)
	}
}

func TestLoadConfigOverridesAndDurationFormats(t *testing.T) {
	env := map[string]string{
		"VV_HOST":                  "127.0.0.1",
		"VV_PORT":                  "8080",
		"PORT":                     "9090",
		"VV_API_KEY":               "my-secret",
		"VV_CPU_NUM_THREADS":       "4",
		"VV_BASE_SLOTS":            "2",
		"VV_MAX_SLOTS":             "4",
		"VV_BASE_IDLE_TTL":         "180",
		"VV_BURST_IDLE_TTL":        "2m",
		"VV_MIN_DWELL_TTL":         "0s",
		"VV_UNCLAIMED_PREWARM_TTL": "45s",
		"VV_MAX_RSS_MB":            "0",
		"VV_MAX_CHUNK_RUNES":       "90",
		"VV_MAX_TEXT_RUNES":        "500",
		"VV_MAX_AUDIO_QUERY_RUNES": "120",
		"VV_LOG_LEVEL":             "debug",
	}

	cfg, err := LoadConfig(func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("LoadConfig overrides: %v", err)
	}
	if cfg.Host != "127.0.0.1" || cfg.Port != "8080" || cfg.APIKey != "my-secret" {
		t.Fatalf("unexpected server overrides: %+v", cfg)
	}
	if cfg.CPUNumThreads != 4 || cfg.BaseSlots != 2 || cfg.MaxSlots != 4 ||
		cfg.MaxChunkRunes != 90 || cfg.MaxTextRunes != 500 || cfg.MaxAudioQueryRunes != 120 {
		t.Fatalf("unexpected numeric overrides: %+v", cfg)
	}
	if cfg.BaseIdleTTL != 180*time.Second || cfg.BurstIdleTTL != 2*time.Minute ||
		cfg.MinDwellTTL != -1 || cfg.UnclaimedPrewarmTTL != 45*time.Second || cfg.MaxRSSMB != -1 {
		t.Fatalf("unexpected TTL/RSS overrides: %+v", cfg)
	}
	if cfg.LogLevel != slog.LevelDebug {
		t.Fatalf("expected debug log level, got %v", cfg.LogLevel)
	}
}

func TestLoadConfigValidationErrors(t *testing.T) {
	badCases := []map[string]string{
		{"VV_CPU_NUM_THREADS": "0"},
		{"VV_PORT": "99999"},
		{"PORT": "99999"},
		{"VV_MAX_TEXT_RUNES": "0"},
		{"VV_MAX_AUDIO_QUERY_RUNES": "0"},
		{"VV_BASE_SLOTS": "4", "VV_MAX_SLOTS": "2"},
		{"VV_BASE_IDLE_TTL": "0s"},
		{"VV_BASE_IDLE_TTL": "invalid"},
		{"VV_LOG_LEVEL": "verbose"},
	}

	for _, env := range badCases {
		if _, err := LoadConfig(func(k string) string { return env[k] }); err == nil {
			t.Fatalf("expected validation error for %v", env)
		}
	}
}

func TestLoadConfigPortFallbackAndAudioQueryTracking(t *testing.T) {
	env := map[string]string{
		"PORT":               "8081",
		"VV_MAX_CHUNK_RUNES": "77",
	}
	cfg, err := LoadConfig(func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("LoadConfig PORT fallback: %v", err)
	}
	if cfg.Port != "8081" {
		t.Fatalf("Port = %q, want 8081", cfg.Port)
	}
	if cfg.MaxAudioQueryRunes != 77 {
		t.Fatalf("MaxAudioQueryRunes = %d, want 77 (tracking VV_MAX_CHUNK_RUNES)", cfg.MaxAudioQueryRunes)
	}
}

func TestLoadConfigWorkerAndLazyDefaults(t *testing.T) {
	cfg, err := LoadConfig(func(string) string { return "" })
	if err != nil {
		t.Fatalf("LoadConfig defaults: %v", err)
	}
	if cfg.UnixSocket != "" || cfg.UnixSocketMode != 0o600 {
		t.Fatalf("unexpected unix socket defaults: %+v", cfg)
	}
	if cfg.WatchStdin || cfg.IdleExitTTL != 0 || cfg.AllowExitOnUnload {
		t.Fatalf("unexpected worker defaults: %+v", cfg)
	}
	if cfg.LazyVVMTier != "" || cfg.LazyCacheDir != "/var/cache/voicevox/models" || cfg.LazyCacheMaxMB != 512 || cfg.CacheVerifyMode != "mtime" {
		t.Fatalf("unexpected lazy defaults: %+v", cfg)
	}
	if cfg.VVMBaseURL != "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1" {
		t.Fatalf("unexpected VVMBaseURL default: %q", cfg.VVMBaseURL)
	}
	if cfg.AcquireWaitTimeout != 2*time.Second {
		t.Fatalf("unexpected AcquireWaitTimeout default: %v", cfg.AcquireWaitTimeout)
	}
}

func TestLoadConfigWorkerAndLazyOverrides(t *testing.T) {
	env := map[string]string{
		"VV_UNIX_SOCKET":          "/run/voicevox/vv.sock",
		"VV_UNIX_SOCKET_MODE":     "0660",
		"VV_WATCH_STDIN":          "yes",
		"VV_IDLE_EXIT_TTL":        "3m",
		"VV_LAZY_VVM_TIER":        "commercial",
		"VV_LAZY_CACHE_DIR":       "/data/vvm-cache",
		"VV_LAZY_CACHE_MAX_MB":    "1024",
		"VV_CACHE_VERIFY_MODE":    "always",
		"VV_VVM_BASE_URL":         "https://mirror.example.com/vvm///",
		"VV_ACQUIRE_WAIT_TIMEOUT": "0s",
	}
	cfg, err := LoadConfig(func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("LoadConfig overrides: %v", err)
	}
	if cfg.UnixSocket != "/run/voicevox/vv.sock" || cfg.UnixSocketMode != os.FileMode(0o660) {
		t.Fatalf("unexpected socket config: %q %o", cfg.UnixSocket, cfg.UnixSocketMode)
	}
	if !cfg.WatchStdin || cfg.IdleExitTTL != 3*time.Minute || !cfg.AllowExitOnUnload {
		t.Fatalf("expected auto AllowExitOnUnload=true and worker flags set, got %+v", cfg)
	}
	if cfg.LazyVVMTier != "commercial" || cfg.LazyCacheDir != "/data/vvm-cache" || cfg.LazyCacheMaxMB != 1024 || cfg.CacheVerifyMode != "always" {
		t.Fatalf("unexpected lazy config: %+v", cfg)
	}
	if cfg.VVMBaseURL != "https://mirror.example.com/vvm" {
		t.Fatalf("VVMBaseURL not normalized: %q", cfg.VVMBaseURL)
	}
	if cfg.AcquireWaitTimeout != -1 {
		t.Fatalf("AcquireWaitTimeout = %v, want -1 for explicit 0", cfg.AcquireWaitTimeout)
	}

	// Explicit VV_ALLOW_EXIT_ON_UNLOAD=false overrides auto-enable.
	env["VV_ALLOW_EXIT_ON_UNLOAD"] = "off"
	cfg, err = LoadConfig(func(k string) string { return env[k] })
	if err != nil || cfg.AllowExitOnUnload {
		t.Fatalf("expected explicit AllowExitOnUnload=false, got (%v, %v)", cfg.AllowExitOnUnload, err)
	}

	// Auto-enabled when only VV_IDLE_EXIT_TTL > 0.
	cfg, err = LoadConfig(func(k string) string {
		if k == "VV_IDLE_EXIT_TTL" {
			return "30"
		}
		return ""
	})
	if err != nil || !cfg.AllowExitOnUnload {
		t.Fatalf("expected AllowExitOnUnload=true when VV_IDLE_EXIT_TTL>0, got (%v, %v)", cfg.AllowExitOnUnload, err)
	}
}

func TestLoadConfigWorkerAndLazyValidationErrors(t *testing.T) {
	tooLong := "/" + strings.Repeat("a", MaxUnixSocketPathLen)
	badCases := []map[string]string{
		{"VV_UNIX_SOCKET": "relative/vv.sock"},
		{"VV_UNIX_SOCKET": tooLong},
		{"VV_UNIX_SOCKET_MODE": "0000"},
		{"VV_UNIX_SOCKET_MODE": "0888"},
		{"VV_UNIX_SOCKET_MODE": "1000"},
		{"VV_UNIX_SOCKET_MODE": "rwx"},
		{"VV_WATCH_STDIN": "maybe"},
		{"VV_ALLOW_EXIT_ON_UNLOAD": "nope"},
		{"VV_IDLE_EXIT_TTL": "-1s"},
		{"VV_IDLE_EXIT_TTL": "bad"},
		{"VV_LAZY_VVM_TIER": "enterprise"},
		{"VV_LAZY_CACHE_MAX_MB": "63"},
		{"VV_CACHE_VERIFY_MODE": "fast"},
		{"VV_VVM_BASE_URL": "ftp://example.com/vvm"},
		{"VV_VVM_BASE_URL": "https://"},
		{"VV_ACQUIRE_WAIT_TIMEOUT": "-5s"},
	}

	for _, env := range badCases {
		if _, err := LoadConfig(func(k string) string { return env[k] }); err == nil {
			t.Fatalf("expected validation error for %v", env)
		}
	}
}

func TestLoadConfigConcurrencySettings(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		cfg, err := LoadConfig(func(string) string { return "" })
		if err != nil {
			t.Fatalf("LoadConfig defaults: %v", err)
		}
		if cfg.ConcurrentSessions || cfg.MaxConcurrentSynth != 4 || cfg.SynthConcurrencyPerVVM != 1 {
			t.Fatalf("unexpected concurrency defaults: concurrent=%v max=%d perVVM=%d",
				cfg.ConcurrentSessions, cfg.MaxConcurrentSynth, cfg.SynthConcurrencyPerVVM)
		}
	})

	t.Run("concurrent sessions auto-defaults per-VVM cap", func(t *testing.T) {
		cfg, err := LoadConfig(func(k string) string {
			if k == "VV_CORE_CONCURRENT_SESSIONS" {
				return "true"
			}
			return ""
		})
		if err != nil {
			t.Fatalf("LoadConfig concurrent=true: %v", err)
		}
		if !cfg.ConcurrentSessions || cfg.MaxConcurrentSynth != 4 || cfg.SynthConcurrencyPerVVM != 4 {
			t.Fatalf("got concurrent=%v max=%d perVVM=%d, want true/4/4",
				cfg.ConcurrentSessions, cfg.MaxConcurrentSynth, cfg.SynthConcurrencyPerVVM)
		}

		// Capped by smaller VV_MAX_CONCURRENT_SYNTH.
		cfg2, err := LoadConfig(func(k string) string {
			switch k {
			case "VV_CORE_CONCURRENT_SESSIONS":
				return "1"
			case "VV_MAX_CONCURRENT_SYNTH":
				return "2"
			default:
				return ""
			}
		})
		if err != nil {
			t.Fatalf("LoadConfig concurrent=1 max=2: %v", err)
		}
		if !cfg2.ConcurrentSessions || cfg2.MaxConcurrentSynth != 2 || cfg2.SynthConcurrencyPerVVM != 2 {
			t.Fatalf("got concurrent=%v max=%d perVVM=%d, want true/2/2",
				cfg2.ConcurrentSessions, cfg2.MaxConcurrentSynth, cfg2.SynthConcurrencyPerVVM)
		}

		// Auto-default stays capped at 4 when VV_MAX_CONCURRENT_SYNTH > 4 unless explicitly overridden.
		cfg3, err := LoadConfig(func(k string) string {
			switch k {
			case "VV_CORE_CONCURRENT_SESSIONS":
				return "yes"
			case "VV_MAX_CONCURRENT_SYNTH":
				return "8"
			default:
				return ""
			}
		})
		if err != nil {
			t.Fatalf("LoadConfig concurrent=yes max=8: %v", err)
		}
		if cfg3.MaxConcurrentSynth != 8 || cfg3.SynthConcurrencyPerVVM != 4 {
			t.Fatalf("got max=%d perVVM=%d, want 8/4", cfg3.MaxConcurrentSynth, cfg3.SynthConcurrencyPerVVM)
		}

		// Explicit per-VVM override below max is respected.
		cfg4, err := LoadConfig(func(k string) string {
			switch k {
			case "VV_CORE_CONCURRENT_SESSIONS":
				return "on"
			case "VV_MAX_CONCURRENT_SYNTH":
				return "6"
			case "VV_SYNTH_CONCURRENCY_PER_VVM":
				return "2"
			default:
				return ""
			}
		})
		if err != nil {
			t.Fatalf("LoadConfig explicit per-VVM: %v", err)
		}
		if cfg4.MaxConcurrentSynth != 6 || cfg4.SynthConcurrencyPerVVM != 2 {
			t.Fatalf("got max=%d perVVM=%d, want 6/2", cfg4.MaxConcurrentSynth, cfg4.SynthConcurrencyPerVVM)
		}
	})

	t.Run("invalid VV_CORE_CONCURRENT_SESSIONS falls back to false like voicevox_core", func(t *testing.T) {
		cfg, err := LoadConfig(func(k string) string {
			if k == "VV_CORE_CONCURRENT_SESSIONS" {
				return "not-a-bool"
			}
			return ""
		})
		if err != nil {
			t.Fatalf("expected invalid VV_CORE_CONCURRENT_SESSIONS to fall back to false, got err=%v", err)
		}
		if cfg.ConcurrentSessions || cfg.SynthConcurrencyPerVVM != 1 {
			t.Fatalf("got concurrent=%v perVVM=%d, want false/1", cfg.ConcurrentSessions, cfg.SynthConcurrencyPerVVM)
		}
	})

	t.Run("validation errors", func(t *testing.T) {
		badCases := []map[string]string{
			{"VV_MAX_CONCURRENT_SYNTH": "0"},
			{"VV_MAX_CONCURRENT_SYNTH": "-1"},
			{"VV_MAX_CONCURRENT_SYNTH": "65"},
			{"VV_SYNTH_CONCURRENCY_PER_VVM": "0"},
			{"VV_SYNTH_CONCURRENCY_PER_VVM": "2"},
			{"VV_CORE_CONCURRENT_SESSIONS": "false", "VV_SYNTH_CONCURRENCY_PER_VVM": "2"},
			{"VV_CORE_CONCURRENT_SESSIONS": "true", "VV_MAX_CONCURRENT_SYNTH": "2", "VV_SYNTH_CONCURRENCY_PER_VVM": "3"},
		}
		for _, env := range badCases {
			if _, err := LoadConfig(func(k string) string { return env[k] }); err == nil {
				t.Fatalf("expected validation error for %v", env)
			}
		}
	})
}
