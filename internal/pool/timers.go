package pool

import (
	"time"

	"github.com/liry24/voicevox-go/internal/core"
)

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
