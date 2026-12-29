package pool

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
)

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
