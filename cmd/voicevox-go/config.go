package main

import (
	"fmt"
	"log/slog"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/chunker"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/server"
)

const (
	// MaxUnixSocketPathLen enforces a conservative limit below Linux sockaddr_un.sun_path (108 bytes).
	MaxUnixSocketPathLen = 100
	minLazyCacheMaxMB    = 64
)

// Config holds all runtime parameters resolved from VV_* environment variables.
type Config struct {
	Host                   string
	Port                   string
	UnixSocket             string
	UnixSocketMode         os.FileMode
	WatchStdin             bool
	IdleExitTTL            time.Duration
	AllowExitOnUnload      bool
	APIKey                 string
	CPUNumThreads          uint16
	OnnxRuntimePath        string
	OpenJtalkDicDir        string
	ModelsDir              string
	LazyVVMTier            string
	LazyCacheDir           string
	LazyCacheMaxMB         int
	CacheVerifyMode        string
	VVMBaseURL             string
	AcquireWaitTimeout     time.Duration
	BaseSlots              int
	MaxSlots               int
	BaseIdleTTL            time.Duration
	BurstIdleTTL           time.Duration
	MinDwellTTL            time.Duration
	UnclaimedPrewarmTTL    time.Duration
	MaxRSSMB               int
	MaxConcurrentSynth     int
	SynthConcurrencyPerVVM int
	ConcurrentSessions     bool
	PurgeOnEvict           bool
	FreeOSMemOnIdle        bool
	MaxChunkRunes          int
	MaxTextRunes           int
	MaxAudioQueryRunes     int
	LogLevel               slog.Level
}

// LoadConfig parses VV_* environment variables using getenv and validates invariants.
func LoadConfig(getenv func(string) string) (Config, error) {
	cfg := Config{
		Host:                   "",
		Port:                   "50021",
		UnixSocketMode:         0o600,
		APIKey:                 getenv("VV_API_KEY"),
		CPUNumThreads:          core.DefaultCPUNumThreads,
		OnnxRuntimePath:        core.DefaultOnnxRuntimePath,
		OpenJtalkDicDir:        core.DefaultOpenJtalkDicDir,
		ModelsDir:              "/var/lib/voicevox/models",
		LazyCacheDir:           catalog.DefaultLazyCacheDir,
		LazyCacheMaxMB:         catalog.DefaultLazyCacheMaxMB,
		CacheVerifyMode:        catalog.DefaultCacheVerifyMode,
		VVMBaseURL:             catalog.DefaultVVMBaseURL,
		AcquireWaitTimeout:     pool.DefaultAcquireWaitTimeout,
		BaseSlots:              pool.DefaultBaseSlots,
		MaxSlots:               pool.DefaultMaxSlots,
		BaseIdleTTL:            pool.DefaultBaseIdleTTL,
		BurstIdleTTL:           pool.DefaultBurstIdleTTL,
		MinDwellTTL:            pool.DefaultMinDwellTTL,
		UnclaimedPrewarmTTL:    pool.DefaultUnclaimedPrewarmTTL,
		MaxRSSMB:               pool.DefaultMaxRSSMB,
		MaxConcurrentSynth:     pool.DefaultMaxConcurrentSynth,
		SynthConcurrencyPerVVM: pool.DefaultSynthConcurrencyPerVVM,
		PurgeOnEvict:           true,
		FreeOSMemOnIdle:        true,
		MaxChunkRunes:          chunker.DefaultMaxRunes,
		MaxTextRunes:           server.DefaultMaxTextRunes,
		LogLevel:               slog.LevelInfo,
	}

	if v := getenv("VV_HOST"); v != "" {
		cfg.Host = v
	}
	if v := strings.TrimSpace(getenv("VV_PORT")); v != "" {
		if _, err := parsePositiveUint16("VV_PORT", v); err != nil {
			return cfg, err
		}
		cfg.Port = v
	} else if v := strings.TrimSpace(getenv("PORT")); v != "" {
		if _, err := parsePositiveUint16("PORT", v); err != nil {
			return cfg, err
		}
		cfg.Port = v
	}

	if v := strings.TrimSpace(getenv("VV_UNIX_SOCKET")); v != "" {
		if !filepath.IsAbs(v) && !strings.HasPrefix(v, "/") {
			return cfg, fmt.Errorf("invalid VV_UNIX_SOCKET %q: must be an absolute path", v)
		}
		if len(v) > MaxUnixSocketPathLen {
			return cfg, fmt.Errorf("invalid VV_UNIX_SOCKET %q: path length %d exceeds %d bytes", v, len(v), MaxUnixSocketPathLen)
		}
		cfg.UnixSocket = v
	}
	if v := strings.TrimSpace(getenv("VV_UNIX_SOCKET_MODE")); v != "" {
		mode, err := strconv.ParseUint(v, 8, 32)
		if err != nil || mode < 0o001 || mode > 0o777 {
			return cfg, fmt.Errorf("invalid VV_UNIX_SOCKET_MODE %q: must be octal 0001..0777", v)
		}
		cfg.UnixSocketMode = os.FileMode(mode)
	}

	if err := parseBoolEnv(getenv, "VV_WATCH_STDIN", &cfg.WatchStdin); err != nil {
		return cfg, err
	}
	if err := parseDurationEnv(getenv, "VV_IDLE_EXIT_TTL", &cfg.IdleExitTTL, true); err != nil {
		return cfg, err
	}

	// Default AllowExitOnUnload to true when running in worker/UNIX-socket or idle-exit mode.
	cfg.AllowExitOnUnload = cfg.UnixSocket != "" || cfg.IdleExitTTL > 0
	if err := parseBoolEnv(getenv, "VV_ALLOW_EXIT_ON_UNLOAD", &cfg.AllowExitOnUnload); err != nil {
		return cfg, err
	}
	if v := strings.TrimSpace(getenv("VV_CPU_NUM_THREADS")); v != "" {
		n, err := parsePositiveUint16("VV_CPU_NUM_THREADS", v)
		if err != nil {
			return cfg, err
		}
		cfg.CPUNumThreads = n
	}
	if v := strings.TrimSpace(getenv("VV_ONNXRUNTIME_PATH")); v != "" {
		cfg.OnnxRuntimePath = v
	}
	if v := strings.TrimSpace(getenv("VV_OPEN_JTALK_DIC_DIR")); v != "" {
		cfg.OpenJtalkDicDir = v
	}
	if v := strings.TrimSpace(getenv("VV_MODELS_DIR")); v != "" {
		cfg.ModelsDir = v
	}

	if v := getenv("VV_LAZY_VVM_TIER"); strings.TrimSpace(v) != "" {
		tier, err := catalog.ValidateTier(v)
		if err != nil {
			return cfg, fmt.Errorf("VV_LAZY_VVM_TIER: %w", err)
		}
		cfg.LazyVVMTier = tier
	}
	if v := strings.TrimSpace(getenv("VV_LAZY_CACHE_DIR")); v != "" {
		cfg.LazyCacheDir = v
	}
	if err := parsePositiveIntEnv(getenv, "VV_LAZY_CACHE_MAX_MB", &cfg.LazyCacheMaxMB, minLazyCacheMaxMB); err != nil {
		return cfg, err
	}
	if v := getenv("VV_CACHE_VERIFY_MODE"); strings.TrimSpace(v) != "" {
		mode, err := catalog.ValidateVerifyMode(v)
		if err != nil {
			return cfg, fmt.Errorf("VV_CACHE_VERIFY_MODE: %w", err)
		}
		cfg.CacheVerifyMode = mode
	}
	if v := strings.TrimSpace(getenv("VV_VVM_BASE_URL")); v != "" {
		parsed, err := url.Parse(v)
		if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
			return cfg, fmt.Errorf("invalid VV_VVM_BASE_URL %q: must be an http or https URL with host", v)
		}
		cfg.VVMBaseURL = strings.TrimRight(v, "/")
	}

	if err := parseDurationEnv(getenv, "VV_ACQUIRE_WAIT_TIMEOUT", &cfg.AcquireWaitTimeout, true); err != nil {
		return cfg, err
	}
	// Map explicit 0 -> -1 so pool disables waiting rather than substituting DefaultAcquireWaitTimeout.
	if strings.TrimSpace(getenv("VV_ACQUIRE_WAIT_TIMEOUT")) != "" && cfg.AcquireWaitTimeout == 0 {
		cfg.AcquireWaitTimeout = -1
	}

	if err := parsePositiveIntEnv(getenv, "VV_BASE_SLOTS", &cfg.BaseSlots, 1); err != nil {
		return cfg, err
	}
	if err := parsePositiveIntEnv(getenv, "VV_MAX_SLOTS", &cfg.MaxSlots, 1); err != nil {
		return cfg, err
	}
	if cfg.MaxSlots < cfg.BaseSlots {
		return cfg, fmt.Errorf("VV_MAX_SLOTS (%d) must be >= VV_BASE_SLOTS (%d)", cfg.MaxSlots, cfg.BaseSlots)
	}

	if err := parseDurationEnv(getenv, "VV_BASE_IDLE_TTL", &cfg.BaseIdleTTL, false); err != nil {
		return cfg, err
	}
	if err := parseDurationEnv(getenv, "VV_BURST_IDLE_TTL", &cfg.BurstIdleTTL, false); err != nil {
		return cfg, err
	}
	if err := parseDurationEnv(getenv, "VV_MIN_DWELL_TTL", &cfg.MinDwellTTL, true); err != nil {
		return cfg, err
	}
	if err := parseDurationEnv(getenv, "VV_UNCLAIMED_PREWARM_TTL", &cfg.UnclaimedPrewarmTTL, false); err != nil {
		return cfg, err
	}

	if err := parsePositiveIntEnv(getenv, "VV_MAX_RSS_MB", &cfg.MaxRSSMB, 0); err != nil {
		return cfg, err
	}
	// Map 0 -> -1 so pool treats it as explicitly disabled rather than default.
	if strings.TrimSpace(getenv("VV_MAX_RSS_MB")) != "" && cfg.MaxRSSMB == 0 {
		cfg.MaxRSSMB = -1
	}
	if strings.TrimSpace(getenv("VV_MIN_DWELL_TTL")) != "" && cfg.MinDwellTTL == 0 {
		cfg.MinDwellTTL = -1
	}

	// Mirror voicevox_core's VV_CORE_CONCURRENT_SESSIONS flag (ignoring invalid values just like
	// voicevox_core's MemoryConfig::from_lookup, which falls back to false).
	if raw := strings.TrimSpace(getenv("VV_CORE_CONCURRENT_SESSIONS")); raw != "" {
		_ = parseBoolEnv(getenv, "VV_CORE_CONCURRENT_SESSIONS", &cfg.ConcurrentSessions)
	}
	if err := parsePositiveIntEnv(getenv, "VV_MAX_CONCURRENT_SYNTH", &cfg.MaxConcurrentSynth, 1); err != nil {
		return cfg, err
	}
	if cfg.MaxConcurrentSynth > 64 {
		return cfg, fmt.Errorf("VV_MAX_CONCURRENT_SYNTH (%d) must be <= 64", cfg.MaxConcurrentSynth)
	}
	if cfg.ConcurrentSessions {
		cfg.SynthConcurrencyPerVVM = min(cfg.MaxConcurrentSynth, pool.DefaultMaxConcurrentSynth)
	}
	if err := parsePositiveIntEnv(getenv, "VV_SYNTH_CONCURRENCY_PER_VVM", &cfg.SynthConcurrencyPerVVM, 1); err != nil {
		return cfg, err
	}
	if cfg.SynthConcurrencyPerVVM > 1 && !cfg.ConcurrentSessions {
		return cfg, fmt.Errorf("VV_SYNTH_CONCURRENCY_PER_VVM (%d) > 1 requires VV_CORE_CONCURRENT_SESSIONS=true", cfg.SynthConcurrencyPerVVM)
	}
	if cfg.SynthConcurrencyPerVVM > cfg.MaxConcurrentSynth {
		return cfg, fmt.Errorf("VV_SYNTH_CONCURRENCY_PER_VVM (%d) must be <= VV_MAX_CONCURRENT_SYNTH (%d)", cfg.SynthConcurrencyPerVVM, cfg.MaxConcurrentSynth)
	}

	if err := parseBoolEnv(getenv, "VV_PURGE_ON_EVICT", &cfg.PurgeOnEvict); err != nil {
		return cfg, err
	}
	if err := parseBoolEnv(getenv, "VV_FREE_OS_MEM_ON_IDLE", &cfg.FreeOSMemOnIdle); err != nil {
		return cfg, err
	}

	if err := parsePositiveIntEnv(getenv, "VV_MAX_CHUNK_RUNES", &cfg.MaxChunkRunes, 10); err != nil {
		return cfg, err
	}
	if err := parsePositiveIntEnv(getenv, "VV_MAX_TEXT_RUNES", &cfg.MaxTextRunes, 1); err != nil {
		return cfg, err
	}
	cfg.MaxAudioQueryRunes = cfg.MaxChunkRunes
	if err := parsePositiveIntEnv(getenv, "VV_MAX_AUDIO_QUERY_RUNES", &cfg.MaxAudioQueryRunes, 1); err != nil {
		return cfg, err
	}

	if v := strings.TrimSpace(getenv("VV_LOG_LEVEL")); v != "" {
		switch strings.ToLower(v) {
		case "debug":
			cfg.LogLevel = slog.LevelDebug
		case "info":
			cfg.LogLevel = slog.LevelInfo
		case "warn", "warning":
			cfg.LogLevel = slog.LevelWarn
		case "error":
			cfg.LogLevel = slog.LevelError
		default:
			return cfg, fmt.Errorf("invalid VV_LOG_LEVEL %q", v)
		}
	}

	return cfg, nil
}

func parsePositiveUint16(key, raw string) (uint16, error) {
	n, err := strconv.ParseUint(raw, 10, 16)
	if err != nil || n == 0 {
		return 0, fmt.Errorf("invalid %s %q: must be 1..65535", key, raw)
	}
	return uint16(n), nil
}

func parsePositiveIntEnv(getenv func(string) string, key string, dst *int, minVal int) error {
	raw := strings.TrimSpace(getenv(key))
	if raw == "" {
		return nil
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < minVal {
		return fmt.Errorf("invalid %s %q: must be >= %d", key, raw, minVal)
	}
	*dst = n
	return nil
}

// parseDurationEnv accepts either Go duration strings ("300s", "5m") or plain integer seconds ("300").
func parseDurationEnv(getenv func(string) string, key string, dst *time.Duration, allowZero bool) error {
	raw := strings.TrimSpace(getenv(key))
	if raw == "" {
		return nil
	}
	var d time.Duration
	if secs, err := strconv.Atoi(raw); err == nil {
		d = time.Duration(secs) * time.Second
	} else {
		parsed, err := time.ParseDuration(raw)
		if err != nil {
			return fmt.Errorf("invalid %s %q: %w", key, raw, err)
		}
		d = parsed
	}
	if d < 0 || (!allowZero && d == 0) {
		return fmt.Errorf("invalid %s %q: duration must be positive", key, raw)
	}
	*dst = d
	return nil
}

func parseBoolEnv(getenv func(string) string, key string, dst *bool) error {
	raw := strings.TrimSpace(getenv(key))
	if raw == "" {
		return nil
	}
	switch strings.ToLower(raw) {
	case "1", "true", "yes", "on":
		*dst = true
		return nil
	case "0", "false", "no", "off":
		*dst = false
		return nil
	default:
		return fmt.Errorf("invalid %s %q: must be a boolean (1/true/yes/on or 0/false/no/off)", key, raw)
	}
}
