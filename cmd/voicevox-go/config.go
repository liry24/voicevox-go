package main

import (
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"time"

	"github.com/liry24/voicevox-go/internal/chunker"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/server"
)

// Config holds all runtime parameters resolved from VV_* environment variables.
type Config struct {
	Host                string
	Port                string
	APIKey              string
	CPUNumThreads       uint16
	OnnxRuntimePath     string
	OpenJtalkDicDir     string
	ModelsDir           string
	BaseSlots           int
	MaxSlots            int
	BaseIdleTTL         time.Duration
	BurstIdleTTL        time.Duration
	MinDwellTTL         time.Duration
	UnclaimedPrewarmTTL time.Duration
	MaxRSSMB            int
	MaxChunkRunes       int
	MaxTextRunes        int
	MaxAudioQueryRunes  int
	LogLevel            slog.Level
}

// LoadConfig parses VV_* environment variables using getenv and validates invariants.
func LoadConfig(getenv func(string) string) (Config, error) {
	cfg := Config{
		Host:                "",
		Port:                "50021",
		APIKey:              getenv("VV_API_KEY"),
		CPUNumThreads:       2,
		OnnxRuntimePath:     "/usr/local/lib/libvoicevox_onnxruntime.so.1.23.2",
		OpenJtalkDicDir:     "/usr/local/share/open_jtalk_dic_utf_8-1.11",
		ModelsDir:           "/var/lib/voicevox/models",
		BaseSlots:           pool.DefaultBaseSlots,
		MaxSlots:            pool.DefaultMaxSlots,
		BaseIdleTTL:         pool.DefaultBaseIdleTTL,
		BurstIdleTTL:        pool.DefaultBurstIdleTTL,
		MinDwellTTL:         pool.DefaultMinDwellTTL,
		UnclaimedPrewarmTTL: pool.DefaultUnclaimedPrewarmTTL,
		MaxRSSMB:            pool.DefaultMaxRSSMB,
		MaxChunkRunes:       chunker.DefaultMaxRunes,
		MaxTextRunes:        server.DefaultMaxTextRunes,
		LogLevel:            slog.LevelInfo,
	}

	if v := getenv("VV_HOST"); v != "" {
		cfg.Host = v
	}
	if v := strings.TrimSpace(getenv("VV_PORT")); v != "" {
		p, err := strconv.Atoi(v)
		if err != nil || p < 1 || p > 65535 {
			return cfg, fmt.Errorf("invalid VV_PORT %q: must be 1..65535", v)
		}
		cfg.Port = v
	} else if v := strings.TrimSpace(getenv("PORT")); v != "" {
		p, err := strconv.Atoi(v)
		if err != nil || p < 1 || p > 65535 {
			return cfg, fmt.Errorf("invalid PORT %q: must be 1..65535", v)
		}
		cfg.Port = v
	}
	if v := strings.TrimSpace(getenv("VV_CPU_NUM_THREADS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 65535 {
			return cfg, fmt.Errorf("invalid VV_CPU_NUM_THREADS %q: must be 1..65535", v)
		}
		cfg.CPUNumThreads = uint16(n)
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
	if strings.TrimSpace(getenv("VV_MAX_RSS_MB")) == "0" {
		cfg.MaxRSSMB = -1
	}
	if strings.TrimSpace(getenv("VV_MIN_DWELL_TTL")) != "" && cfg.MinDwellTTL == 0 {
		cfg.MinDwellTTL = -1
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
