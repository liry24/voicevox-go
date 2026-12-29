package pool

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

const (
	DefaultBaseSlots              = 1
	DefaultMaxSlots               = 2
	DefaultBaseIdleTTL            = 90 * time.Second
	DefaultBurstIdleTTL           = 45 * time.Second
	DefaultMinDwellTTL            = 30 * time.Second
	DefaultUnclaimedPrewarmTTL    = 30 * time.Second
	DefaultMaxRSSMB               = 2400
	DefaultCohortWindow           = 10 * time.Minute
	DefaultCohortFloorTTL         = 45 * time.Second
	DefaultAcquireWaitTimeout     = 2 * time.Second
	DefaultMaxConcurrentSynth     = 4
	DefaultSynthConcurrencyPerVVM = 1
)

var (
	// ErrStyleNotFound indicates the requested style ID is missing from the catalog.
	ErrStyleNotFound = errors.New("style ID not found in catalog")
	// ErrPoolExhausted indicates every loaded slot is currently executing inference and no slot can be evicted.
	ErrPoolExhausted = errors.New("all VVM slots are busy with active inference")
	// ErrClosed indicates the pool has been closed.
	ErrClosed = errors.New("VVM pool is closed")
	// ErrInvalidPolicy indicates an invalid dynamic policy update.
	ErrInvalidPolicy = errors.New("invalid pool policy")

	errSkippedPoolBusy = errors.New("skipped prewarm because pool is busy")
)

// ModelLoader loads and unloads voice models in the synthesizer.
type ModelLoader interface {
	LoadVoiceModel(path string) (core.ModelID, error)
	UnloadVoiceModel(id core.ModelID) error
}

// PathResolver resolves a model UUID to a local file path and receives unload notifications
// for lazy disk cache eviction.
type PathResolver interface {
	ResolvePath(ctx context.Context, id core.ModelID) (string, error)
	OnModelUnloaded(id core.ModelID)
}

// Timer abstracts a cancellable one-shot timer for deterministic testing.
type Timer interface {
	Stop() bool
}

// Clock abstracts wall-clock time and timers. The production implementation uses pure
// in-process time.Now / time.AfterFunc with zero external traffic.
type Clock interface {
	Now() time.Time
	AfterFunc(d time.Duration, f func()) Timer
}

type realClock struct{}

func (realClock) Now() time.Time { return time.Now() }
func (realClock) AfterFunc(d time.Duration, f func()) Timer {
	return time.AfterFunc(d, f)
}

// Config configures the elastic VVM slot pool and TTL lifecycle.
type Config struct {
	BaseSlots           int
	MaxSlots            int
	BaseIdleTTL         time.Duration
	BurstIdleTTL        time.Duration
	MinDwellTTL         time.Duration
	UnclaimedPrewarmTTL time.Duration
	// MaxRSSMB caps burst expansion above BaseSlots. 0 uses DefaultMaxRSSMB; negative disables RSS gating.
	MaxRSSMB       int
	CohortWindow   time.Duration
	CohortFloorTTL time.Duration
	// AcquireWaitTimeout bounds waiting when all slots are busy. 0 uses DefaultAcquireWaitTimeout; negative disables waiting.
	AcquireWaitTimeout time.Duration
	// MaxConcurrentSynth caps process-wide active synthesis requests across all loaded VVMs.
	// 0 uses DefaultMaxConcurrentSynth (4).
	MaxConcurrentSynth int
	// SynthConcurrencyPerVVM caps concurrent synthesis requests sharing a single loaded VVM.
	// 0 uses DefaultSynthConcurrencyPerVVM (1); clamped to MaxConcurrentSynth.
	SynthConcurrencyPerVVM int
	// ConcurrentSessions reports whether voicevox_core shared-weight concurrent CPU sessions
	// (VV_CORE_CONCURRENT_SESSIONS) are enabled for observability in /v1/status.
	ConcurrentSessions bool
	// PurgeOnEvict controls whether native allocator arenas are purged after model load,
	// capacity eviction, or deferred unload (and on idle/explicit unload when FreeOSMemOnIdle is false).
	// Nil defaults to true.
	PurgeOnEvict *bool
	// FreeOSMemOnIdle controls whether full native + Go heap reclamation (debug.FreeOSMemory)
	// runs when a slot expires on idle TTL. Nil defaults to true.
	FreeOSMemOnIdle *bool
	PathResolver    PathResolver
	BaseContext     context.Context
	Clock           Clock
	Logger          *slog.Logger
}

// PolicyUpdate holds optional fields for dynamically updating pool residency policy via PUT /v1/pool/policy.
type PolicyUpdate struct {
	BaseSlots           *int
	MaxSlots            *int
	BaseIdleTTL         *time.Duration
	BurstIdleTTL        *time.Duration
	MinDwellTTL         *time.Duration
	UnclaimedPrewarmTTL *time.Duration
	MaxRSSMB            *int
	PurgeOnEvict        *bool
	FreeOSMemOnIdle     *bool
}

// PolicySnapshot reports the active dynamic pool residency policy.
type PolicySnapshot struct {
	BaseSlots                  int     `json:"base_slots"`
	MaxSlots                   int     `json:"max_slots"`
	BaseIdleTTLSeconds         float64 `json:"base_idle_ttl_seconds"`
	BurstIdleTTLSeconds        float64 `json:"burst_idle_ttl_seconds"`
	MinDwellTTLSeconds         float64 `json:"min_dwell_ttl_seconds"`
	UnclaimedPrewarmTTLSeconds float64 `json:"unclaimed_prewarm_ttl_seconds"`
	MaxRSSMB                   int     `json:"max_rss_mb"`
	PurgeOnEvict               bool    `json:"purge_on_evict"`
	FreeOSMemOnIdle            bool    `json:"free_os_mem_on_idle"`
}

const maxPolicySlots = 64

// DefaultConfig returns the specification's default pool parameters.
func DefaultConfig() Config {
	return Config{
		BaseSlots:              DefaultBaseSlots,
		MaxSlots:               DefaultMaxSlots,
		BaseIdleTTL:            DefaultBaseIdleTTL,
		BurstIdleTTL:           DefaultBurstIdleTTL,
		MinDwellTTL:            DefaultMinDwellTTL,
		UnclaimedPrewarmTTL:    DefaultUnclaimedPrewarmTTL,
		MaxRSSMB:               DefaultMaxRSSMB,
		CohortWindow:           DefaultCohortWindow,
		CohortFloorTTL:         DefaultCohortFloorTTL,
		AcquireWaitTimeout:     DefaultAcquireWaitTimeout,
		MaxConcurrentSynth:     DefaultMaxConcurrentSynth,
		SynthConcurrencyPerVVM: DefaultSynthConcurrencyPerVVM,
	}
}

func normalizeConfig(cfg Config) Config {
	if cfg.BaseSlots <= 0 {
		cfg.BaseSlots = DefaultBaseSlots
	}
	if cfg.MaxSlots <= 0 {
		cfg.MaxSlots = DefaultMaxSlots
	}
	if cfg.MaxSlots < cfg.BaseSlots {
		cfg.MaxSlots = cfg.BaseSlots
	}
	if cfg.BaseIdleTTL <= 0 {
		cfg.BaseIdleTTL = DefaultBaseIdleTTL
	}
	if cfg.BurstIdleTTL <= 0 {
		cfg.BurstIdleTTL = DefaultBurstIdleTTL
	}
	if cfg.MinDwellTTL < 0 {
		cfg.MinDwellTTL = 0
	} else if cfg.MinDwellTTL == 0 {
		cfg.MinDwellTTL = DefaultMinDwellTTL
	}
	if cfg.UnclaimedPrewarmTTL <= 0 {
		cfg.UnclaimedPrewarmTTL = DefaultUnclaimedPrewarmTTL
	}
	if cfg.MaxRSSMB == 0 {
		cfg.MaxRSSMB = DefaultMaxRSSMB
	}
	if cfg.CohortWindow <= 0 {
		cfg.CohortWindow = DefaultCohortWindow
	}
	if cfg.CohortFloorTTL <= 0 {
		cfg.CohortFloorTTL = DefaultCohortFloorTTL
	}
	if cfg.AcquireWaitTimeout < 0 {
		cfg.AcquireWaitTimeout = 0
	} else if cfg.AcquireWaitTimeout == 0 {
		cfg.AcquireWaitTimeout = DefaultAcquireWaitTimeout
	}
	if cfg.MaxConcurrentSynth <= 0 {
		cfg.MaxConcurrentSynth = DefaultMaxConcurrentSynth
	}
	if cfg.SynthConcurrencyPerVVM <= 0 {
		cfg.SynthConcurrencyPerVVM = DefaultSynthConcurrencyPerVVM
	}
	if cfg.SynthConcurrencyPerVVM > cfg.MaxConcurrentSynth {
		cfg.SynthConcurrencyPerVVM = cfg.MaxConcurrentSynth
	}
	if cfg.BaseContext == nil {
		cfg.BaseContext = context.Background()
	}
	if cfg.Clock == nil {
		cfg.Clock = realClock{}
	}
	return cfg
}

// Options holds immutable runtime dependencies and settings that never change after New.
type Options struct {
	CohortWindow           time.Duration
	CohortFloorTTL         time.Duration
	AcquireWaitTimeout     time.Duration
	MaxConcurrentSynth     int
	SynthConcurrencyPerVVM int
	ConcurrentSessions     bool
	PathResolver           PathResolver
	BaseContext            context.Context
	Clock                  Clock
	Logger                 *slog.Logger
}

// Policy holds mutable residency and reclamation parameters guarded by Pool.mu.
type Policy struct {
	BaseSlots           int
	MaxSlots            int
	BaseIdleTTL         time.Duration
	BurstIdleTTL        time.Duration
	MinDwellTTL         time.Duration
	UnclaimedPrewarmTTL time.Duration
	MaxRSSMB            int
	PurgeOnEvict        bool
	FreeOSMemOnIdle     bool
}

// ApplyUpdate validates u and returns the updated Policy and whether any idle TTL changed.
func (p Policy) ApplyUpdate(u PolicyUpdate) (Policy, bool, error) {
	next := p
	ttlChanged := false

	if u.BaseSlots != nil {
		if *u.BaseSlots < 1 || *u.BaseSlots > maxPolicySlots {
			return Policy{}, false, fmt.Errorf("%w: base_slots must be between 1 and %d", ErrInvalidPolicy, maxPolicySlots)
		}
		next.BaseSlots = *u.BaseSlots
	}
	if u.MaxSlots != nil {
		if *u.MaxSlots < 1 || *u.MaxSlots > maxPolicySlots {
			return Policy{}, false, fmt.Errorf("%w: max_slots must be between 1 and %d", ErrInvalidPolicy, maxPolicySlots)
		}
		next.MaxSlots = *u.MaxSlots
	}
	if next.MaxSlots < next.BaseSlots {
		return Policy{}, false, fmt.Errorf("%w: max_slots (%d) must be >= base_slots (%d)", ErrInvalidPolicy, next.MaxSlots, next.BaseSlots)
	}
	if u.BaseIdleTTL != nil {
		if *u.BaseIdleTTL <= 0 {
			return Policy{}, false, fmt.Errorf("%w: base_idle_ttl must be > 0", ErrInvalidPolicy)
		}
		if next.BaseIdleTTL != *u.BaseIdleTTL {
			next.BaseIdleTTL = *u.BaseIdleTTL
			ttlChanged = true
		}
	}
	if u.BurstIdleTTL != nil {
		if *u.BurstIdleTTL <= 0 {
			return Policy{}, false, fmt.Errorf("%w: burst_idle_ttl must be > 0", ErrInvalidPolicy)
		}
		if next.BurstIdleTTL != *u.BurstIdleTTL {
			next.BurstIdleTTL = *u.BurstIdleTTL
			ttlChanged = true
		}
	}
	if u.MinDwellTTL != nil {
		if *u.MinDwellTTL < 0 {
			return Policy{}, false, fmt.Errorf("%w: min_dwell_ttl must be >= 0", ErrInvalidPolicy)
		}
		next.MinDwellTTL = *u.MinDwellTTL
	}
	if u.UnclaimedPrewarmTTL != nil {
		if *u.UnclaimedPrewarmTTL <= 0 {
			return Policy{}, false, fmt.Errorf("%w: unclaimed_prewarm_ttl must be > 0", ErrInvalidPolicy)
		}
		if next.UnclaimedPrewarmTTL != *u.UnclaimedPrewarmTTL {
			next.UnclaimedPrewarmTTL = *u.UnclaimedPrewarmTTL
			ttlChanged = true
		}
	}
	if u.MaxRSSMB != nil {
		if *u.MaxRSSMB < -1 {
			return Policy{}, false, fmt.Errorf("%w: max_rss_mb must be >= -1", ErrInvalidPolicy)
		}
		if *u.MaxRSSMB == 0 {
			next.MaxRSSMB = -1
		} else {
			next.MaxRSSMB = *u.MaxRSSMB
		}
	}
	if u.PurgeOnEvict != nil {
		next.PurgeOnEvict = *u.PurgeOnEvict
	}
	if u.FreeOSMemOnIdle != nil {
		next.FreeOSMemOnIdle = *u.FreeOSMemOnIdle
	}
	return next, ttlChanged, nil
}

func splitConfig(cfg Config) (Options, Policy) {
	cfg = normalizeConfig(cfg)
	purgeOnEvict := true
	if cfg.PurgeOnEvict != nil {
		purgeOnEvict = *cfg.PurgeOnEvict
	}
	freeOSMemOnIdle := true
	if cfg.FreeOSMemOnIdle != nil {
		freeOSMemOnIdle = *cfg.FreeOSMemOnIdle
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	opts := Options{
		CohortWindow:           cfg.CohortWindow,
		CohortFloorTTL:         cfg.CohortFloorTTL,
		AcquireWaitTimeout:     cfg.AcquireWaitTimeout,
		MaxConcurrentSynth:     cfg.MaxConcurrentSynth,
		SynthConcurrencyPerVVM: cfg.SynthConcurrencyPerVVM,
		ConcurrentSessions:     cfg.ConcurrentSessions,
		PathResolver:           cfg.PathResolver,
		BaseContext:            cfg.BaseContext,
		Clock:                  cfg.Clock,
		Logger:                 logger,
	}
	policy := Policy{
		BaseSlots:           cfg.BaseSlots,
		MaxSlots:            cfg.MaxSlots,
		BaseIdleTTL:         cfg.BaseIdleTTL,
		BurstIdleTTL:        cfg.BurstIdleTTL,
		MinDwellTTL:         cfg.MinDwellTTL,
		UnclaimedPrewarmTTL: cfg.UnclaimedPrewarmTTL,
		MaxRSSMB:            cfg.MaxRSSMB,
		PurgeOnEvict:        purgeOnEvict,
		FreeOSMemOnIdle:     freeOSMemOnIdle,
	}
	return opts, policy
}
