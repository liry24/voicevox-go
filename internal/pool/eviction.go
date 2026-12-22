package pool

import (
	"bytes"
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

func (p *Pool) isSlotEvictableLocked(id core.ModelID, s *slot) bool {
	if s.inFlight > 0 || s.pendingUnload {
		return false
	}
	_, busy := p.unloading[id]
	return !busy
}

func (p *Pool) hasEvictableIdleSlotLocked() bool {
	for id, s := range p.slots {
		if p.isSlotEvictableLocked(id, s) {
			return true
		}
	}
	return false
}

func (p *Pool) hasPrewarmEvictableSlotLocked(now time.Time) bool {
	for id, s := range p.slots {
		if p.isSlotEvictableLocked(id, s) && now.Sub(s.loadedAt) >= p.policy.MinDwellTTL {
			return true
		}
	}
	return false
}

func (p *Pool) pickLRULocked(match func(*slot) bool) *slot {
	var victim *slot
	for id, s := range p.slots {
		if !p.isSlotEvictableLocked(id, s) {
			continue
		}
		if match != nil && !match(s) {
			continue
		}
		if victim == nil || s.lastUsedAt.Before(victim.lastUsedAt) ||
			(s.lastUsedAt.Equal(victim.lastUsedAt) && bytes.Compare(s.record.ModelID[:], victim.record.ModelID[:]) < 0) {
			victim = s
		}
	}
	return victim
}

// selectVictimForUnload acquires p.mu (caller must hold loadMu, not p.mu), selects an idle
// eviction victim according to MinDwell and Acquire/Prewarm rules, and marks it unloading.
func (p *Pool) selectVictimForUnload(mode loadMode, now time.Time) (core.ModelID, chan struct{}, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.closed {
		return core.ModelID{}, nil, ErrClosed
	}

	isPrewarm := mode != loadModeAcquire

	// 1. Prefer idle slots past MinDwellTTL (strictly LRU).
	victim := p.pickLRULocked(func(s *slot) bool {
		return now.Sub(s.loadedAt) >= p.policy.MinDwellTTL
	})

	// Prewarm must never evict MinDwell-protected slots.
	if victim == nil && isPrewarm {
		return core.ModelID{}, nil, errSkippedPoolBusy
	}

	// 2. For real Acquire requests, fall back to idle unclaimed slots, then oldest idle slot.
	if victim == nil {
		victim = p.pickLRULocked(func(s *slot) bool { return s.unclaimed })
	}
	if victim == nil {
		victim = p.pickLRULocked(nil)
	}
	if victim == nil {
		return core.ModelID{}, nil, ErrPoolExhausted
	}

	id := victim.record.ModelID
	stopTimerLocked(victim)
	ch := make(chan struct{})
	p.unloading[id] = ch
	return id, ch, nil
}
