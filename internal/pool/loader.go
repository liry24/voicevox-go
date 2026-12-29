package pool

import (
	"context"
	"errors"
	"fmt"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
)

type loadMode uint8

const (
	loadModeAcquire loadMode = iota
	loadModePrewarmClaimed
	loadModePrewarmUnclaimed
)

// PrewarmResult reports the per-VVM outcome of a /v1/prewarm call.
type PrewarmResult struct {
	VVM        string   `json:"vvm"`
	ModelID    string   `json:"model_id"`
	StyleIDs   []uint32 `json:"style_ids"`
	Status     string   `json:"status"`
	TTLSeconds float64  `json:"ttl_seconds,omitempty"`
	Unclaimed  bool     `json:"unclaimed"`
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
		if len(p.slots) >= effectiveCap {
			minEvictions := max(1, len(p.slots)-p.policy.MaxSlots+1)
			if p.prewarmEvictableCountLocked(p.opts.Clock.Now()) < minEvictions {
				p.mu.Unlock()
				return errSkippedPoolBusy
			}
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
		prewarmEvictable := 0
		if mode != loadModeAcquire {
			prewarmEvictable = p.prewarmEvictableCountLocked(now)
		}
		p.mu.Unlock()

		effectiveCap := baseSlots
		if p.rssAllowsBurst() {
			effectiveCap = maxSlots
		}

		if mode != loadModeAcquire && loadedCount >= effectiveCap {
			minEvictions := max(1, loadedCount-maxSlots+1)
			if prewarmEvictable < minEvictions {
				return errSkippedPoolBusy
			}
		}

		for loadedCount >= effectiveCap {
			victimID, victimCh, err := p.selectVictimForUnload(mode, now)
			if err != nil {
				return err
			}
			unloadErr := p.loader.UnloadVoiceModel(victimID)
			if unloadErr == nil {
				// Avoid synchronous debug.FreeOSMemory() STW GC while holding loadMu during eviction.
				p.reclaimMemory(reclaimAllocatorOnly)
			}
			p.finishUnload(victimID, victimCh, unloadErr, finishUnloadOpts{
				logMsg: "failed to unload victim VVM",
			})
			if unloadErr != nil {
				return fmt.Errorf("evict victim %s: %w", victimID.String(), unloadErr)
			}

			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return ErrClosed
			}
			loadedCount = len(p.slots)
			baseSlots = p.policy.BaseSlots
			maxSlots = p.policy.MaxSlots
			now = p.opts.Clock.Now()
			p.mu.Unlock()

			effectiveCap = baseSlots
			if p.rssAllowsBurst() {
				effectiveCap = maxSlots
			}
		}

		isBurst := loadedCount >= baseSlots

		loadedID, err := p.loader.LoadVoiceModel(filePath)
		if err != nil {
			_ = p.reclaimer.DropPageCache(filePath)
			return fmt.Errorf("load model %s: %w", rec.FileName, err)
		}
		if loadedID != rec.ModelID {
			_ = p.reclaimer.DropPageCache(filePath)
			if uErr := p.loader.UnloadVoiceModel(loadedID); uErr == nil {
				p.notifyModelUnloaded(loadedID)
			}
			return fmt.Errorf("loaded model UUID mismatch for %s: got %s, catalog %s", rec.FileName, loadedID.String(), rec.ModelID.String())
		}
		// Reclaim transient ORT session-build scratch pages under Pool's PurgeOnEvict policy
		// (replaces unconditional Rust-side VV_CORE_PURGE_ALLOCATOR so purge_on_evict=false is honored),
		// immediately after LoadVoiceModel before DropPageCache I/O.
		p.reclaimMemory(reclaimAllocatorOnly)
		_ = p.reclaimer.DropPageCache(filePath)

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
