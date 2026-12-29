package pool

import (
	"cmp"
	"fmt"
	"slices"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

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
