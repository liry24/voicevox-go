package pool

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/singleflight"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/mem"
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
	// PurgeOnEvict controls whether native allocator arenas are purged after eviction or deferred unload.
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

type slot struct {
	record          catalog.VVMRecord
	loadedAt        time.Time
	lastUsedAt      time.Time
	lastInferenceAt time.Time
	expiresAt       time.Time
	inFlight        int
	unclaimed       bool
	isBurst         bool
	pendingUnload   bool
	timer           Timer
	timerGen        uint64
	synthGate       chan struct{}
}

// Lease represents an active inference reference to a loaded VVM model.
// Callers MUST invoke Release() once inference completes.
type Lease struct {
	ModelID   core.ModelID
	Hit       bool
	pool      *Pool
	synthGate chan struct{}
	once      sync.Once
}

// AcquireSynthGate acquires a per-VVM synthesis permit for this lease's loaded model.
// When SynthConcurrencyPerVVM == 1 (default with VV_CORE_CONCURRENT_SESSIONS=false),
// whole synthesis requests are serialized per VVM to prevent slice interleaving on
// mutex-locked sessions while allowing distinct VVMs to execute in parallel. When
// SynthConcurrencyPerVVM > 1 (with VV_CORE_CONCURRENT_SESSIONS=true), up to that many
// inferences may share the same loaded VVM's immutable weights concurrently.
// The returned release function is idempotent and must be called when synthesis finishes.
func (l *Lease) AcquireSynthGate(ctx context.Context) (func(), error) {
	if l == nil || l.synthGate == nil {
		return func() {}, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var closedCh <-chan struct{}
	if l.pool != nil {
		closedCh = l.pool.closedCh
		select {
		case <-closedCh:
			return nil, ErrClosed
		default:
		}
	}
	select {
	case <-closedCh:
		return nil, ErrClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	case l.synthGate <- struct{}{}:
		if closedCh != nil {
			select {
			case <-closedCh:
				<-l.synthGate
				return nil, ErrClosed
			default:
			}
		}
		if l.pool != nil {
			l.pool.activeExecSynth.Add(1)
		}
		var once sync.Once
		return func() {
			once.Do(func() {
				if l.pool != nil {
					l.pool.activeExecSynth.Add(-1)
				}
				<-l.synthGate
			})
		}, nil
	}
}

// Release decrements the active inference reference count and executes deferred unload
// or refreshes the slot's idle TTL timer once all concurrent leases finish.
func (l *Lease) Release() {
	if l == nil || l.pool == nil {
		return
	}
	l.once.Do(func() {
		l.pool.releaseLease(l.ModelID)
	})
}

// PrewarmResult reports the per-VVM outcome of a /v1/prewarm call.
type PrewarmResult struct {
	VVM        string   `json:"vvm"`
	ModelID    string   `json:"model_id"`
	StyleIDs   []uint32 `json:"style_ids"`
	Status     string   `json:"status"`
	TTLSeconds float64  `json:"ttl_seconds,omitempty"`
	Unclaimed  bool     `json:"unclaimed"`
}

// UnloadResult reports the outcome of a /v1/unload call.
type UnloadResult struct {
	Unloaded    []string `json:"unloaded"`
	Deferred    []string `json:"deferred"`
	RSSBeforeMB float64  `json:"rss_before_mb"`
	RSSAfterMB  float64  `json:"rss_after_mb"`
}

// SlotStatus describes a single currently loaded VVM slot for /v1/status.
type SlotStatus struct {
	VVM                 string   `json:"vvm"`
	ModelID             string   `json:"model_id"`
	StyleIDs            []uint32 `json:"style_ids"`
	InFlight            int      `json:"in_flight"`
	Unclaimed           bool     `json:"unclaimed"`
	IsBurst             bool     `json:"is_burst"`
	MinDwellProtected   bool     `json:"min_dwell_protected"`
	PendingUnload       bool     `json:"pending_unload"`
	RemainingTTLSeconds float64  `json:"remaining_ttl_seconds"`
	LoadedAt            string   `json:"loaded_at"`
}

// StatusSnapshot captures the current runtime pool state and cumulative counters.
type StatusSnapshot struct {
	LoadedSlots            int          `json:"loaded_slots"`
	BaseSlots              int          `json:"base_slots"`
	MaxSlots               int          `json:"max_slots"`
	BaseIdleTTLSeconds     float64      `json:"base_idle_ttl_seconds"`
	BurstIdleTTLSeconds    float64      `json:"burst_idle_ttl_seconds"`
	MaxRSSMB               int          `json:"max_rss_mb"`
	PurgeOnEvict           bool         `json:"purge_on_evict"`
	FreeOSMemOnIdle        bool         `json:"free_os_mem_on_idle"`
	ConcurrentSessions     bool         `json:"concurrent_sessions"`
	MaxConcurrentSynth     int          `json:"max_concurrent_synth"`
	SynthConcurrencyPerVVM int          `json:"synth_concurrency_per_vvm"`
	InFlight               int          `json:"in_flight"`
	RSSMB                  float64      `json:"rss_mb"`
	Hits                   uint64       `json:"hits"`
	Loads                  uint64       `json:"loads"`
	Reloads                uint64       `json:"reloads"`
	Evictions              uint64       `json:"evictions"`
	CapacityEvictions      uint64       `json:"capacity_evictions"`
	IdleExpirations        uint64       `json:"idle_expirations"`
	ExplicitUnloads        uint64       `json:"explicit_unloads"`
	SkippedPoolBusy        uint64       `json:"skipped_pool_busy"`
	Slots                  []SlotStatus `json:"slots"`
}

type loadMode uint8

const (
	loadModeAcquire loadMode = iota
	loadModePrewarmClaimed
	loadModePrewarmUnclaimed
)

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

type reclaimMode uint8

const (
	reclaimNone reclaimMode = iota
	reclaimAllocatorOnly
	reclaimOnIdle
	reclaimFull
)

// Pool manages elastic 1->2 VVM slot residency, TTL eviction, MinDwell protection,
// cohort floor-touching, and singleflight load coalescing.
type Pool struct {
	opts      Options // immutable after New; safe for unlocked reads
	catalog   *catalog.Catalog
	loader    ModelLoader
	reclaimer mem.Reclaimer

	globalSynthSem  chan struct{}
	inFlightSynth   atomic.Int64
	activeExecSynth atomic.Int64
	closedCh        chan struct{}

	sf     singleflight.Group
	loadMu sync.Mutex // serializes miss/admission/eviction decisions without blocking cache hits
	mu     sync.Mutex

	policy        Policy
	slots         map[core.ModelID]*slot
	unloading     map[core.ModelID]chan struct{}
	everLoaded    map[core.ModelID]bool
	loadingModels map[core.ModelID]int
	waitingModels map[core.ModelID]int
	loadingCount  int
	waitingCount  int
	lastIdleAt    time.Time
	slotNotify    chan struct{}
	closed        bool

	hits              uint64
	loads             uint64
	reloads           uint64
	evictions         uint64
	capacityEvictions uint64
	idleExpirations   uint64
	explicitUnloads   uint64
	skippedPoolBusy   uint64
}

// New constructs a Pool with the provided catalog, model loader, reclaimer, and configuration.
func New(cat *catalog.Catalog, loader ModelLoader, reclaimer mem.Reclaimer, cfg Config) *Pool {
	opts, policy := splitConfig(cfg)
	if reclaimer == nil {
		reclaimer = mem.DefaultReclaimer{}
	}
	return &Pool{
		opts:           opts,
		catalog:        cat,
		loader:         loader,
		reclaimer:      reclaimer,
		globalSynthSem: make(chan struct{}, opts.MaxConcurrentSynth),
		closedCh:       make(chan struct{}),
		policy:         policy,
		slots:          make(map[core.ModelID]*slot),
		unloading:      make(map[core.ModelID]chan struct{}),
		everLoaded:     make(map[core.ModelID]bool),
		loadingModels:  make(map[core.ModelID]int),
		waitingModels:  make(map[core.ModelID]int),
		lastIdleAt:     opts.Clock.Now(),
		slotNotify:     make(chan struct{}),
	}
}

// AcquireSynthSlot acquires a process-wide synthesis concurrency permit before calling Acquire.
// Acquiring the global cap ahead of pool.Acquire bounds total active syntheses across all loaded
// VVMs (preventing multi-VVM oversubscription) and ensures queued callers do not increment
// slot.inFlight or block VVM eviction/unload while waiting.
// The returned release function is idempotent and must be called after Lease.Release.
func (p *Pool) AcquireSynthSlot(ctx context.Context) (func(), error) {
	if p == nil || p.globalSynthSem == nil {
		return func() {}, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	select {
	case <-p.closedCh:
		return nil, ErrClosed
	default:
	}

	select {
	case <-p.closedCh:
		return nil, ErrClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	case p.globalSynthSem <- struct{}{}:
		select {
		case <-p.closedCh:
			<-p.globalSynthSem
			return nil, ErrClosed
		default:
		}
		p.inFlightSynth.Add(1)
		var once sync.Once
		return func() {
			once.Do(func() {
				rem := p.inFlightSynth.Add(-1)
				<-p.globalSynthSem
				if rem == 0 {
					p.mu.Lock()
					p.updateLastIdleLocked()
					p.mu.Unlock()
				}
			})
		}, nil
	}
}

// Policy returns a snapshot of the pool's active dynamic residency policy.
func (p *Pool) Policy() PolicySnapshot {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.policySnapshotLocked()
}

func (p *Pool) policySnapshotLocked() PolicySnapshot {
	return PolicySnapshot{
		BaseSlots:                  p.policy.BaseSlots,
		MaxSlots:                   p.policy.MaxSlots,
		BaseIdleTTLSeconds:         p.policy.BaseIdleTTL.Seconds(),
		BurstIdleTTLSeconds:        p.policy.BurstIdleTTL.Seconds(),
		MinDwellTTLSeconds:         p.policy.MinDwellTTL.Seconds(),
		UnclaimedPrewarmTTLSeconds: p.policy.UnclaimedPrewarmTTL.Seconds(),
		MaxRSSMB:                   p.policy.MaxRSSMB,
		PurgeOnEvict:               p.policy.PurgeOnEvict,
		FreeOSMemOnIdle:            p.policy.FreeOSMemOnIdle,
	}
}

// UpdatePolicy validates and atomically updates mutable slot, TTL, RSS, and purge flags.
// Idle slots have their timers rescheduled when TTLs change, and blocked Acquire waiters wake
// immediately if capacity increased.
func (p *Pool) UpdatePolicy(u PolicyUpdate) (PolicySnapshot, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return PolicySnapshot{}, ErrClosed
	}

	next, ttlChanged, err := p.policy.ApplyUpdate(u)
	if err != nil {
		return PolicySnapshot{}, err
	}
	p.policy = next

	now := p.opts.Clock.Now()
	p.promoteBurstSlotsLocked(now)
	if ttlChanged {
		for id, s := range p.slots {
			if s.inFlight > 0 || s.pendingUnload {
				continue
			}
			if _, busy := p.unloading[id]; busy {
				continue
			}
			rem := max(s.lastUsedAt.Add(p.slotIdleTTL(s)).Sub(now), time.Millisecond)
			p.scheduleIdleTimerLocked(s, now, rem)
		}
	}
	p.notifySlotAvailableLocked()
	return p.policySnapshotLocked(), nil
}

func (p *Pool) purgeFlags() (freeOSMem bool, purgeOnEvict bool) {
	p.mu.Lock()
	freeOSMem = p.policy.FreeOSMemOnIdle
	purgeOnEvict = p.policy.PurgeOnEvict
	p.mu.Unlock()
	return freeOSMem, purgeOnEvict
}

func (p *Pool) reclaimMemory(mode reclaimMode) {
	switch mode {
	case reclaimFull:
		_ = p.reclaimer.Purge()
	case reclaimOnIdle:
		freeOSMem, purgeEvict := p.purgeFlags()
		if freeOSMem {
			_ = p.reclaimer.Purge()
		} else if purgeEvict {
			_ = p.reclaimer.PurgeAllocator()
		}
	case reclaimAllocatorOnly:
		_, purgeEvict := p.purgeFlags()
		if purgeEvict {
			_ = p.reclaimer.PurgeAllocator()
		}
	}
}

type finishUnloadOpts struct {
	logMsg         string
	explicit       bool
	idleExpiration bool
	clearPending   bool
	resetFullTimer bool
	skipNotify     bool
}

func (p *Pool) finishUnload(id core.ModelID, ch chan struct{}, unloadErr error, opts finishUnloadOpts) (newCount int, baseSlots int) {
	p.mu.Lock()
	if unloadErr == nil {
		delete(p.slots, id)
		if opts.explicit {
			p.explicitUnloads++
		} else {
			p.evictions++
			if opts.idleExpiration {
				p.idleExpirations++
			} else {
				p.capacityEvictions++
			}
		}
		p.promoteBurstSlotsLocked(p.opts.Clock.Now())
		p.updateLastIdleLocked()
	} else {
		p.opts.Logger.Error(opts.logMsg, "model_id", id.String(), "error", unloadErr)
		if cur, ok := p.slots[id]; ok {
			if opts.clearPending {
				cur.pendingUnload = false
			}
			if !p.closed {
				now := p.opts.Clock.Now()
				if opts.resetFullTimer {
					p.scheduleIdleTimerLocked(cur, now, p.slotIdleTTL(cur))
				} else {
					p.rescheduleAfterUnloadFailureLocked(cur, now)
				}
			}
		}
	}
	close(ch)
	delete(p.unloading, id)
	p.notifySlotAvailableLocked()
	newCount = len(p.slots)
	baseSlots = p.policy.BaseSlots
	p.mu.Unlock()

	if unloadErr == nil && !opts.skipNotify {
		p.notifyModelUnloaded(id)
	}
	return newCount, baseSlots
}

// waitForUnload unlocks p.mu, waits until waitCh closes or ctx is cancelled, and tracks waiter count.
func (p *Pool) waitForUnload(ctx context.Context, modelID core.ModelID, waitCh <-chan struct{}) error {
	p.incWaitLocked(modelID)
	p.mu.Unlock()
	var err error
	select {
	case <-waitCh:
	case <-ctx.Done():
		err = ctx.Err()
	}
	p.mu.Lock()
	p.decWaitLocked(modelID)
	p.mu.Unlock()
	return err
}

// Acquire ensures the VVM owning styleID is loaded, triggers cohort floor-touching
// on recently active models, and returns an active Lease.
func (p *Pool) Acquire(ctx context.Context, styleID uint32) (*Lease, error) {
	rec, ok := p.catalog.LookupStyle(styleID)
	if !ok {
		return nil, fmt.Errorf("%w: %d", ErrStyleNotFound, styleID)
	}

	directHit := true
	waitStarted := false
	var waitDeadline time.Time
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return nil, ErrClosed
		}
		if waitCh, busy := p.unloading[rec.ModelID]; busy {
			directHit = false
			if err := p.waitForUnload(ctx, rec.ModelID, waitCh); err != nil {
				return nil, err
			}
			continue
		}

		if s, loaded := p.slots[rec.ModelID]; loaded {
			now := p.opts.Clock.Now()
			if directHit {
				p.hits++
			}
			s.inFlight++
			s.unclaimed = false
			s.pendingUnload = false
			s.lastUsedAt = now
			s.lastInferenceAt = now
			if len(p.slots) <= p.policy.BaseSlots {
				s.isBurst = false
			}
			p.scheduleIdleTimerLocked(s, now, p.slotIdleTTL(s))
			p.touchCohortLocked(rec.ModelID, now)
			p.mu.Unlock()
			return &Lease{
				ModelID:   rec.ModelID,
				Hit:       directHit,
				pool:      p,
				synthGate: s.synthGate,
			}, nil
		}
		p.mu.Unlock()

		directHit = false
		err := p.loadModelSingleflight(ctx, rec, loadModeAcquire)
		if err != nil {
			// If a concurrent Prewarm led the singleflight and gave up due to MinDwell,
			// retry as Acquire which can evict even MinDwell-protected idle slots if needed.
			if errors.Is(err, errSkippedPoolBusy) {
				continue
			}
			if errors.Is(err, ErrPoolExhausted) {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				if p.opts.AcquireWaitTimeout <= 0 {
					return nil, ErrPoolExhausted
				}
				if !waitStarted {
					waitStarted = true
					waitDeadline = p.opts.Clock.Now().Add(p.opts.AcquireWaitTimeout)
				}
				remaining := waitDeadline.Sub(p.opts.Clock.Now())
				if remaining <= 0 {
					return nil, ErrPoolExhausted
				}

				rssAllows := p.rssAllowsBurst()
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return nil, ErrClosed
				}
				effectiveCap := p.policy.BaseSlots
				if rssAllows {
					effectiveCap = p.policy.MaxSlots
				}
				if _, loaded := p.slots[rec.ModelID]; loaded || len(p.slots) < effectiveCap || p.hasEvictableIdleSlotLocked() {
					p.mu.Unlock()
					continue
				}
				notifyCh := p.slotNotify
				p.incWaitLocked(rec.ModelID)
				p.mu.Unlock()

				timerCh := make(chan struct{})
				timer := p.opts.Clock.AfterFunc(remaining, func() {
					close(timerCh)
				})
				var waitErr error
				select {
				case <-notifyCh:
					timer.Stop()
				case <-timerCh:
					waitErr = ErrPoolExhausted
				case <-ctx.Done():
					timer.Stop()
					waitErr = ctx.Err()
				}

				p.mu.Lock()
				p.decWaitLocked(rec.ModelID)
				p.mu.Unlock()

				if err := ctx.Err(); err != nil {
					return nil, err
				}
				if waitErr != nil {
					return nil, waitErr
				}
				continue
			}
			return nil, err
		}
	}
}

// Prewarm proactively loads the VVMs corresponding to styleIDs.
// When unclaimed is true, slots are given UnclaimedPrewarmTTL and MinDwell-protected
// slots are never evicted (returning "skipped_pool_busy" instead).
func (p *Pool) Prewarm(ctx context.Context, styleIDs []uint32, unclaimed bool) ([]PrewarmResult, float64, error) {
	if len(styleIDs) == 0 {
		rss, _ := p.reclaimer.CurrentRSSMB()
		return []PrewarmResult{}, rss, nil
	}

	// Validate all style IDs upfront.
	type target struct {
		record   catalog.VVMRecord
		styleIDs []uint32
	}
	var order []core.ModelID
	byModel := make(map[core.ModelID]*target)
	for _, id := range styleIDs {
		rec, ok := p.catalog.LookupStyle(id)
		if !ok {
			return nil, 0, fmt.Errorf("%w: %d", ErrStyleNotFound, id)
		}
		t, exists := byModel[rec.ModelID]
		if !exists {
			t = &target{record: rec}
			byModel[rec.ModelID] = t
			order = append(order, rec.ModelID)
		}
		t.styleIDs = append(t.styleIDs, id)
	}

	mode := loadModePrewarmClaimed
	if unclaimed {
		mode = loadModePrewarmUnclaimed
	}

	results := make([]PrewarmResult, 0, len(order))
	for _, modelID := range order {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		t := byModel[modelID]

		res, err := p.prewarmOne(ctx, t.record, t.styleIDs, mode)
		if err != nil {
			return nil, 0, err
		}
		results = append(results, res)
	}

	rss, _ := p.reclaimer.CurrentRSSMB()
	return results, rss, nil
}

func (p *Pool) prewarmOne(ctx context.Context, rec catalog.VVMRecord, styleIDs []uint32, mode loadMode) (PrewarmResult, error) {
	unclaimed := mode == loadModePrewarmUnclaimed

	for {
		if err := ctx.Err(); err != nil {
			return PrewarmResult{}, err
		}

		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return PrewarmResult{}, ErrClosed
		}
		if waitCh, busy := p.unloading[rec.ModelID]; busy {
			if err := p.waitForUnload(ctx, rec.ModelID, waitCh); err != nil {
				return PrewarmResult{}, err
			}
			continue
		}

		if s, loaded := p.slots[rec.ModelID]; loaded {
			now := p.opts.Clock.Now()
			if !unclaimed && s.unclaimed {
				s.unclaimed = false
				p.scheduleIdleTimerLocked(s, now, p.slotIdleTTL(s))
			} else if unclaimed && s.expiresAt.Sub(now) < p.policy.UnclaimedPrewarmTTL {
				p.scheduleIdleTimerLocked(s, now, p.policy.UnclaimedPrewarmTTL)
			}
			rem := max(0, s.expiresAt.Sub(now).Seconds())
			res := PrewarmResult{
				VVM:        rec.FileName,
				ModelID:    rec.ModelID.String(),
				StyleIDs:   styleIDs,
				Status:     "already_loaded",
				TTLSeconds: rem,
				Unclaimed:  s.unclaimed,
			}
			p.mu.Unlock()
			return res, nil
		}
		p.mu.Unlock()

		err := p.loadModelSingleflight(ctx, rec, mode)
		if err != nil {
			if errors.Is(err, errSkippedPoolBusy) {
				p.mu.Lock()
				p.skippedPoolBusy++
				p.mu.Unlock()
				return PrewarmResult{
					VVM:       rec.FileName,
					ModelID:   rec.ModelID.String(),
					StyleIDs:  styleIDs,
					Status:    "skipped_pool_busy",
					Unclaimed: unclaimed,
				}, nil
			}
			return PrewarmResult{}, err
		}

		p.mu.Lock()
		if s, loaded := p.slots[rec.ModelID]; loaded {
			if _, busy := p.unloading[rec.ModelID]; !busy {
				now := p.opts.Clock.Now()
				res := PrewarmResult{
					VVM:        rec.FileName,
					ModelID:    rec.ModelID.String(),
					StyleIDs:   styleIDs,
					Status:     "loaded",
					TTLSeconds: max(0, s.expiresAt.Sub(now).Seconds()),
					Unclaimed:  s.unclaimed,
				}
				p.mu.Unlock()
				return res, nil
			}
		}
		p.mu.Unlock()
	}
}

func (p *Pool) loadModelSingleflight(ctx context.Context, rec catalog.VVMRecord, mode loadMode) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	p.mu.Lock()
	p.incWaitLocked(rec.ModelID)
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		p.decWaitLocked(rec.ModelID)
		p.mu.Unlock()
	}()

	ch := p.sf.DoChan(rec.ModelID.String(), func() (any, error) {
		return nil, p.loadModel(rec, mode)
	})
	select {
	case res := <-ch:
		return res.Err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (p *Pool) loadModel(rec catalog.VVMRecord, mode loadMode) error {
	p.mu.Lock()
	p.loadingCount++
	p.loadingModels[rec.ModelID]++
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		p.loadingCount--
		if c := p.loadingModels[rec.ModelID] - 1; c <= 0 {
			delete(p.loadingModels, rec.ModelID)
		} else {
			p.loadingModels[rec.ModelID] = c
		}
		p.updateLastIdleLocked()
		p.notifySlotAvailableLocked()
		p.mu.Unlock()
	}()

	rssAllows := p.rssAllowsBurst()
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrClosed
	}
	if _, loaded := p.slots[rec.ModelID]; loaded {
		p.mu.Unlock()
		return nil
	}
	if mode != loadModeAcquire {
		effectiveCap := p.policy.BaseSlots
		if rssAllows {
			effectiveCap = p.policy.MaxSlots
		}
		if len(p.slots) >= effectiveCap && !p.hasPrewarmEvictableSlotLocked(p.opts.Clock.Now()) {
			p.mu.Unlock()
			return errSkippedPoolBusy
		}
	}
	p.mu.Unlock()

	filePath := rec.FilePath
	if p.opts.PathResolver != nil {
		resolved, err := p.opts.PathResolver.ResolvePath(p.opts.BaseContext, rec.ModelID)
		if err != nil {
			return fmt.Errorf("resolve model %s: %w", rec.FileName, err)
		}
		filePath = resolved
	}

	p.loadMu.Lock()
	defer p.loadMu.Unlock()

	for {
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return ErrClosed
		}
		waitCh := p.unloading[rec.ModelID]
		if waitCh != nil {
			p.mu.Unlock()
			<-waitCh
			continue
		}
		if _, loaded := p.slots[rec.ModelID]; loaded {
			p.mu.Unlock()
			return nil
		}

		now := p.opts.Clock.Now()
		loadedCount := len(p.slots)
		baseSlots := p.policy.BaseSlots
		maxSlots := p.policy.MaxSlots
		p.mu.Unlock()

		needEviction := false
		isBurst := false

		if loadedCount < baseSlots {
			isBurst = false
		} else if loadedCount < maxSlots {
			if p.rssAllowsBurst() {
				isBurst = true
			} else {
				needEviction = true
				isBurst = false
			}
		} else {
			needEviction = true
			isBurst = loadedCount > baseSlots
		}

		if needEviction {
			victimID, victimCh, err := p.selectVictimForUnload(mode, now)
			if err != nil {
				return err
			}
			unloadErr := p.loader.UnloadVoiceModel(victimID)
			if unloadErr == nil {
				// Avoid synchronous debug.FreeOSMemory() STW GC while holding loadMu during eviction.
				p.reclaimMemory(reclaimAllocatorOnly)
			}
			newCount, curBaseSlots := p.finishUnload(victimID, victimCh, unloadErr, finishUnloadOpts{
				logMsg: "failed to unload victim VVM",
			})
			if unloadErr != nil {
				return fmt.Errorf("evict victim %s: %w", victimID.String(), unloadErr)
			}
			isBurst = newCount >= curBaseSlots
		}

		loadedID, err := p.loader.LoadVoiceModel(filePath)
		_ = p.reclaimer.DropPageCache(filePath)
		if err != nil {
			return fmt.Errorf("load model %s: %w", rec.FileName, err)
		}
		if loadedID != rec.ModelID {
			if uErr := p.loader.UnloadVoiceModel(loadedID); uErr == nil {
				p.notifyModelUnloaded(loadedID)
			}
			return fmt.Errorf("loaded model UUID mismatch for %s: got %s, catalog %s", rec.FileName, loadedID.String(), rec.ModelID.String())
		}

		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			if uErr := p.loader.UnloadVoiceModel(loadedID); uErr == nil {
				p.notifyModelUnloaded(loadedID)
			}
			p.reclaimMemory(reclaimFull)
			return ErrClosed
		}
		now = p.opts.Clock.Now()
		if p.everLoaded[loadedID] {
			p.reloads++
		} else {
			p.loads++
			p.everLoaded[loadedID] = true
		}

		s := &slot{
			record:     rec,
			loadedAt:   now,
			lastUsedAt: now,
			unclaimed:  mode == loadModePrewarmUnclaimed,
			isBurst:    isBurst && len(p.slots) >= p.policy.BaseSlots,
			synthGate:  make(chan struct{}, p.opts.SynthConcurrencyPerVVM),
		}
		p.slots[loadedID] = s
		p.scheduleIdleTimerLocked(s, now, p.slotIdleTTL(s))
		p.mu.Unlock()
		return nil
	}
}

// projectedBurstSlotRSSMB estimates the steady RSS headroom required to load one additional
// VVM slot so burst admission does not overshoot MaxRSSMB by a full model footprint.
const projectedBurstSlotRSSMB = 90.0

// estimatedInFlightScratchMB estimates transient per-request ONNX Runtime activation scratch
// memory while synthesis executes inside AcquireSynthGate. Subtracting this transient delta
// avoids spurious burst suppression or 503 rejections during shared-weight concurrent bursts.
const estimatedInFlightScratchMB = 95.0

func (p *Pool) rssAllowsBurst() bool {
	p.mu.Lock()
	maxRSS := p.policy.MaxRSSMB
	canBurst := p.policy.MaxSlots > p.policy.BaseSlots
	p.mu.Unlock()
	if !canBurst {
		return false
	}
	if maxRSS < 0 {
		return true
	}
	// Sample activeExecSynth before CurrentRSSMB so a synthesis entering AcquireSynthGate
	// after the RSS snapshot cannot deduct scratch not yet reflected in rss.
	active := p.activeExecSynth.Load()
	if active < 0 {
		active = 0
	}
	rss, err := p.reclaimer.CurrentRSSMB()
	if err != nil || rss <= 0 {
		return true
	}
	effectiveRSS := max(0.0, rss-float64(active)*estimatedInFlightScratchMB)
	return effectiveRSS+projectedBurstSlotRSSMB <= float64(maxRSS)
}

func (p *Pool) releaseLease(modelID core.ModelID) {
	p.mu.Lock()
	s, ok := p.slots[modelID]
	if !ok {
		p.mu.Unlock()
		return
	}
	if s.inFlight > 0 {
		s.inFlight--
	}
	if s.inFlight > 0 {
		p.mu.Unlock()
		return
	}
	if p.closed {
		p.mu.Unlock()
		return
	}

	if s.pendingUnload {
		if _, busy := p.unloading[modelID]; busy {
			p.mu.Unlock()
			return
		}
		stopTimerLocked(s)
		ch := make(chan struct{})
		p.unloading[modelID] = ch
		p.mu.Unlock()

		err := p.loader.UnloadVoiceModel(modelID)
		if err == nil {
			// Avoid synchronous debug.FreeOSMemory() STW GC on the lease release hot path.
			p.reclaimMemory(reclaimAllocatorOnly)
		}
		p.finishUnload(modelID, ch, err, finishUnloadOpts{
			logMsg:       "failed deferred unload of VVM",
			explicit:     true,
			clearPending: true,
		})
		return
	}

	now := p.opts.Clock.Now()
	s.lastUsedAt = now
	if len(p.slots) <= p.policy.BaseSlots {
		s.isBurst = false
	}
	p.scheduleIdleTimerLocked(s, now, p.slotIdleTTL(s))
	p.notifySlotAvailableLocked()
	p.mu.Unlock()
}

// UnloadAll unloads all currently loaded models (deferring any with active inference leases).
func (p *Pool) UnloadAll() (UnloadResult, error) {
	return p.Unload(true, nil)
}

// Unload explicitly unloads all models (all=true) or the models corresponding to styleIDs.
// Idle models are unloaded immediately followed by memory purge; models with active inference
// are marked for deferred unload immediately upon lease release.
func (p *Pool) Unload(all bool, styleIDs []uint32) (UnloadResult, error) {
	rssBefore, _ := p.reclaimer.CurrentRSSMB()

	var targetIDs []core.ModelID
	if !all {
		seen := make(map[core.ModelID]bool)
		for _, sid := range styleIDs {
			rec, ok := p.catalog.LookupStyle(sid)
			if !ok {
				return UnloadResult{}, fmt.Errorf("%w: %d", ErrStyleNotFound, sid)
			}
			if !seen[rec.ModelID] {
				seen[rec.ModelID] = true
				targetIDs = append(targetIDs, rec.ModelID)
			}
		}
	}

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return UnloadResult{}, ErrClosed
	}

	if all {
		for id := range p.slots {
			targetIDs = append(targetIDs, id)
		}
		slices.SortFunc(targetIDs, func(a, b core.ModelID) int {
			return bytes.Compare(a[:], b[:])
		})
	}

	type immediateTarget struct {
		id       core.ModelID
		fileName string
		ch       chan struct{}
	}

	var immediate []immediateTarget
	deferred := make([]string, 0)

	for _, id := range targetIDs {
		s, ok := p.slots[id]
		if !ok {
			continue
		}
		if _, busy := p.unloading[id]; busy {
			continue
		}
		if s.inFlight > 0 {
			s.pendingUnload = true
			stopTimerLocked(s)
			deferred = append(deferred, s.record.FileName)
			continue
		}
		stopTimerLocked(s)
		ch := make(chan struct{})
		p.unloading[id] = ch
		immediate = append(immediate, immediateTarget{
			id:       id,
			fileName: s.record.FileName,
			ch:       ch,
		})
	}
	p.mu.Unlock()

	unloaded := make([]string, 0, len(immediate))
	unloadedIDs := make([]core.ModelID, 0, len(immediate))
	var firstErr error
	for _, tgt := range immediate {
		err := p.loader.UnloadVoiceModel(tgt.id)
		p.finishUnload(tgt.id, tgt.ch, err, finishUnloadOpts{
			logMsg:     "failed to unload VVM",
			explicit:   true,
			skipNotify: true,
		})
		if err == nil {
			unloaded = append(unloaded, tgt.fileName)
			unloadedIDs = append(unloadedIDs, tgt.id)
		} else if firstErr == nil {
			firstErr = err
		}
	}

	if len(unloaded) > 0 {
		p.reclaimMemory(reclaimOnIdle)
	}
	for _, id := range unloadedIDs {
		p.notifyModelUnloaded(id)
	}
	rssAfter, _ := p.reclaimer.CurrentRSSMB()

	res := UnloadResult{
		Unloaded:    unloaded,
		Deferred:    deferred,
		RSSBeforeMB: rssBefore,
		RSSAfterMB:  rssAfter,
	}
	if firstErr != nil {
		return res, firstErr
	}
	return res, nil
}

// IdleState atomically reports whether the pool is completely idle and the timestamp it became idle.
func (p *Pool) IdleState() (bool, time.Time) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.isIdleLocked(), p.lastIdleAt
}

// IsIdle reports whether zero slots are loaded, loading, or waiting.
func (p *Pool) IsIdle() bool {
	idle, _ := p.IdleState()
	return idle
}

// LastIdleAt returns the timestamp when the pool last entered the idle state.
func (p *Pool) LastIdleAt() time.Time {
	_, last := p.IdleState()
	return last
}

// IsModelActive reports whether model id is currently loaded, unloading, loading, or waited on.
func (p *Pool) IsModelActive(id core.ModelID) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, ok := p.slots[id]; ok {
		return true
	}
	if _, ok := p.unloading[id]; ok {
		return true
	}
	if p.loadingModels[id] > 0 || p.waitingModels[id] > 0 {
		return true
	}
	return false
}

// IsLoadedStyle reports whether the VVM owning styleID is currently loaded in the pool.
func (p *Pool) IsLoadedStyle(styleID uint32) (bool, error) {
	rec, ok := p.catalog.LookupStyle(styleID)
	if !ok {
		return false, fmt.Errorf("%w: %d", ErrStyleNotFound, styleID)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	_, loaded := p.slots[rec.ModelID]
	_, busy := p.unloading[rec.ModelID]
	return loaded && !busy, nil
}

// Status returns a snapshot of loaded VVM slots, remaining TTLs, RSS, and counters.
func (p *Pool) Status() StatusSnapshot {
	rss, _ := p.reclaimer.CurrentRSSMB()

	p.mu.Lock()
	defer p.mu.Unlock()

	now := p.opts.Clock.Now()
	slotStatuses := make([]SlotStatus, 0, len(p.slots))
	for _, s := range p.slots {
		rem := max(0, s.expiresAt.Sub(now).Seconds())
		if s.inFlight > 0 && !s.pendingUnload {
			rem = p.slotIdleTTL(s).Seconds()
		}

		slotStatuses = append(slotStatuses, SlotStatus{
			VVM:                 s.record.FileName,
			ModelID:             s.record.ModelID.String(),
			StyleIDs:            slices.Clone(s.record.StyleIDs),
			InFlight:            s.inFlight,
			Unclaimed:           s.unclaimed,
			IsBurst:             s.isBurst,
			MinDwellProtected:   now.Sub(s.loadedAt) < p.policy.MinDwellTTL,
			PendingUnload:       s.pendingUnload,
			RemainingTTLSeconds: rem,
			LoadedAt:            s.loadedAt.UTC().Format(time.RFC3339),
		})
	}

	slices.SortFunc(slotStatuses, func(a, b SlotStatus) int {
		return cmp.Compare(a.VVM, b.VVM)
	})

	return StatusSnapshot{
		LoadedSlots:            len(slotStatuses),
		BaseSlots:              p.policy.BaseSlots,
		MaxSlots:               p.policy.MaxSlots,
		BaseIdleTTLSeconds:     p.policy.BaseIdleTTL.Seconds(),
		BurstIdleTTLSeconds:    p.policy.BurstIdleTTL.Seconds(),
		MaxRSSMB:               p.policy.MaxRSSMB,
		PurgeOnEvict:           p.policy.PurgeOnEvict,
		FreeOSMemOnIdle:        p.policy.FreeOSMemOnIdle,
		ConcurrentSessions:     p.opts.ConcurrentSessions,
		MaxConcurrentSynth:     p.opts.MaxConcurrentSynth,
		SynthConcurrencyPerVVM: p.opts.SynthConcurrencyPerVVM,
		InFlight:               int(p.inFlightSynth.Load()),
		RSSMB:                  rss,
		Hits:                   p.hits,
		Loads:                  p.loads,
		Reloads:                p.reloads,
		Evictions:              p.evictions,
		CapacityEvictions:      p.capacityEvictions,
		IdleExpirations:        p.idleExpirations,
		ExplicitUnloads:        p.explicitUnloads,
		SkippedPoolBusy:        p.skippedPoolBusy,
		Slots:                  slotStatuses,
	}
}

// Close stops all TTL timers, unloads all loaded models, and purges allocator arenas.
func (p *Pool) Close() error {
	p.loadMu.Lock()
	defer p.loadMu.Unlock()

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	close(p.closedCh)
	p.notifySlotAvailableLocked()
	for _, s := range p.slots {
		stopTimerLocked(s)
	}
	for len(p.unloading) > 0 {
		waitChs := make([]chan struct{}, 0, len(p.unloading))
		for _, ch := range p.unloading {
			waitChs = append(waitChs, ch)
		}
		p.mu.Unlock()
		for _, ch := range waitChs {
			<-ch
		}
		p.mu.Lock()
	}
	ids := make([]core.ModelID, 0, len(p.slots))
	for id, s := range p.slots {
		stopTimerLocked(s)
		delete(p.slots, id)
		ids = append(ids, id)
	}
	p.updateLastIdleLocked()
	p.mu.Unlock()

	var firstErr error
	unloadedIDs := make([]core.ModelID, 0, len(ids))
	for _, id := range ids {
		if err := p.loader.UnloadVoiceModel(id); err != nil {
			if firstErr == nil {
				firstErr = err
			}
		} else {
			unloadedIDs = append(unloadedIDs, id)
		}
	}
	if len(ids) > 0 {
		p.reclaimMemory(reclaimFull)
	}
	for _, id := range unloadedIDs {
		p.notifyModelUnloaded(id)
	}
	return firstErr
}

func (p *Pool) isIdleLocked() bool {
	return len(p.slots) == 0 && p.loadingCount == 0 && p.waitingCount == 0 && p.inFlightSynth.Load() == 0
}

func (p *Pool) updateLastIdleLocked() {
	if p.isIdleLocked() {
		p.lastIdleAt = p.opts.Clock.Now()
	}
}

func (p *Pool) incWaitLocked(id core.ModelID) {
	p.waitingCount++
	p.waitingModels[id]++
}

func (p *Pool) decWaitLocked(id core.ModelID) {
	p.waitingCount--
	if c := p.waitingModels[id] - 1; c <= 0 {
		delete(p.waitingModels, id)
	} else {
		p.waitingModels[id] = c
	}
	p.updateLastIdleLocked()
}

func (p *Pool) notifySlotAvailableLocked() {
	close(p.slotNotify)
	p.slotNotify = make(chan struct{})
}

func (p *Pool) notifyModelUnloaded(id core.ModelID) {
	if p.opts.PathResolver != nil {
		p.opts.PathResolver.OnModelUnloaded(id)
	}
}

func (p *Pool) slotIdleTTL(s *slot) time.Duration {
	if s.unclaimed {
		return p.policy.UnclaimedPrewarmTTL
	}
	if s.isBurst {
		return p.policy.BurstIdleTTL
	}
	return p.policy.BaseIdleTTL
}

func (p *Pool) touchCohortLocked(excludeID core.ModelID, now time.Time) {
	for id, o := range p.slots {
		if id == excludeID || o.pendingUnload || o.lastInferenceAt.IsZero() {
			continue
		}
		if _, busy := p.unloading[id]; busy {
			continue
		}
		if now.Sub(o.lastInferenceAt) > p.opts.CohortWindow {
			continue
		}
		floor := min(p.opts.CohortFloorTTL, p.slotIdleTTL(o))
		if o.expiresAt.Sub(now) < floor {
			p.scheduleIdleTimerLocked(o, now, floor)
		}
	}
}

func (p *Pool) promoteBurstSlotsLocked(now time.Time) {
	if p.closed || len(p.slots) > p.policy.BaseSlots {
		return
	}
	for id, s := range p.slots {
		if !s.isBurst {
			continue
		}
		s.isBurst = false
		if s.inFlight > 0 || s.pendingUnload || s.unclaimed {
			continue
		}
		if _, busy := p.unloading[id]; busy {
			continue
		}
		newExpiresAt := s.lastUsedAt.Add(p.slotIdleTTL(s))
		if newExpiresAt.After(s.expiresAt) {
			if rem := newExpiresAt.Sub(now); rem > 0 {
				p.scheduleIdleTimerLocked(s, now, rem)
			}
		}
	}
}

func (p *Pool) rescheduleAfterUnloadFailureLocked(s *slot, now time.Time) {
	rem := s.expiresAt.Sub(now)
	if rem <= 0 {
		rem = p.slotIdleTTL(s)
	}
	p.scheduleIdleTimerLocked(s, now, rem)
}

func (p *Pool) scheduleIdleTimerLocked(s *slot, now time.Time, ttl time.Duration) {
	stopTimerLocked(s)
	s.timerGen++
	gen := s.timerGen
	s.expiresAt = now.Add(ttl)
	modelID := s.record.ModelID
	s.timer = p.opts.Clock.AfterFunc(ttl, func() {
		p.expireSlot(modelID, gen)
	})
}

func stopTimerLocked(s *slot) {
	s.timerGen++
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
}

func (p *Pool) expireSlot(modelID core.ModelID, gen uint64) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	s, ok := p.slots[modelID]
	if !ok || s.timerGen != gen || s.pendingUnload || s.inFlight > 0 {
		p.mu.Unlock()
		return
	}
	if _, busy := p.unloading[modelID]; busy {
		p.mu.Unlock()
		return
	}
	now := p.opts.Clock.Now()
	if now.Before(s.expiresAt) {
		// Clock did not reach expiresAt (e.g. spurious timer); reschedule remaining TTL.
		rem := s.expiresAt.Sub(now)
		p.scheduleIdleTimerLocked(s, now, rem)
		p.mu.Unlock()
		return
	}

	stopTimerLocked(s)
	ch := make(chan struct{})
	p.unloading[modelID] = ch
	p.mu.Unlock()

	err := p.loader.UnloadVoiceModel(modelID)
	if err == nil {
		p.reclaimMemory(reclaimOnIdle)
	}
	p.finishUnload(modelID, ch, err, finishUnloadOpts{
		logMsg:         "failed to expire VVM",
		idleExpiration: true,
		resetFullTimer: true,
	})
}
