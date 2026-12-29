package pool

import (
	"bytes"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/singleflight"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/mem"
)

type reclaimMode uint8

const (
	reclaimNone reclaimMode = iota
	reclaimAllocatorOnly
	reclaimOnIdle
	reclaimFull
)

// UnloadResult reports the outcome of a /v1/unload call.
type UnloadResult struct {
	Unloaded    []string `json:"unloaded"`
	Deferred    []string `json:"deferred"`
	RSSBeforeMB float64  `json:"rss_before_mb"`
	RSSAfterMB  float64  `json:"rss_after_mb"`
}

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

func (p *Pool) finishUnload(id core.ModelID, ch chan struct{}, unloadErr error, opts finishUnloadOpts) {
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
	p.mu.Unlock()

	if unloadErr == nil && !opts.skipNotify {
		p.notifyModelUnloaded(id)
	}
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
