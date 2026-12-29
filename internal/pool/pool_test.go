package pool

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
)

type fakeTimer struct {
	clock  *fakeClock
	fireAt time.Time
	fn     func()
	active bool
}

func (t *fakeTimer) Stop() bool {
	t.clock.mu.Lock()
	defer t.clock.mu.Unlock()
	was := t.active
	t.active = false
	return was
}

type fakeClock struct {
	mu     sync.Mutex
	now    time.Time
	timers []*fakeTimer
}

func newFakeClock() *fakeClock {
	return &fakeClock{now: time.Date(2026, 12, 19, 0, 0, 0, 0, time.UTC)}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) AfterFunc(d time.Duration, f func()) Timer {
	c.mu.Lock()
	defer c.mu.Unlock()
	t := &fakeTimer{
		clock:  c,
		fireAt: c.now.Add(d),
		fn:     f,
		active: true,
	}
	c.timers = append(c.timers, t)
	return t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	target := c.now
	c.mu.Unlock()

	// Fire due timers iteratively (timers may schedule new timers).
	for {
		var due []*fakeTimer
		c.mu.Lock()
		var remaining []*fakeTimer
		for _, t := range c.timers {
			if !t.active {
				continue
			}
			if !t.fireAt.After(target) {
				t.active = false
				due = append(due, t)
			} else {
				remaining = append(remaining, t)
			}
		}
		c.timers = remaining
		c.mu.Unlock()

		if len(due) == 0 {
			return
		}
		for _, t := range due {
			t.fn()
		}
	}
}

type fakeLoader struct {
	mu          sync.Mutex
	idByPath    map[string]core.ModelID
	loaded      map[core.ModelID]bool
	loadDelay   time.Duration
	unloadErr   func(core.ModelID) error
	onLoad      func(path string)
	onUnload    func(id core.ModelID)
	loadCalls   atomic.Int32
	unloadCalls atomic.Int32
}

func newFakeLoader(idByPath map[string]core.ModelID) *fakeLoader {
	return &fakeLoader{
		idByPath: idByPath,
		loaded:   make(map[core.ModelID]bool),
	}
}

func (l *fakeLoader) LoadVoiceModel(path string) (core.ModelID, error) {
	if l.onLoad != nil {
		l.onLoad(path)
	}
	if l.loadDelay > 0 {
		time.Sleep(l.loadDelay)
	}
	l.loadCalls.Add(1)
	l.mu.Lock()
	defer l.mu.Unlock()
	id, ok := l.idByPath[path]
	if !ok {
		return core.ModelID{}, fmt.Errorf("unknown path %s", path)
	}
	l.loaded[id] = true
	return id, nil
}

func (l *fakeLoader) UnloadVoiceModel(id core.ModelID) error {
	if l.onUnload != nil {
		l.onUnload(id)
	}
	l.unloadCalls.Add(1)
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.unloadErr != nil {
		if err := l.unloadErr(id); err != nil {
			return err
		}
	}
	delete(l.loaded, id)
	return nil
}

func (l *fakeLoader) IsLoaded(id core.ModelID) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.loaded[id]
}

type fakeReclaimer struct {
	rssMB               atomic.Int64
	purgeCalls          atomic.Int32
	purgeAllocatorCalls atomic.Int32
	dropPageCacheCalls  atomic.Int32
}

func (r *fakeReclaimer) Purge() error {
	r.purgeCalls.Add(1)
	return nil
}

func (r *fakeReclaimer) PurgeAllocator() error {
	r.purgeAllocatorCalls.Add(1)
	return nil
}

func (r *fakeReclaimer) DropPageCache(string) error {
	r.dropPageCacheCalls.Add(1)
	return nil
}

type testPoolEnv struct {
	pool      *Pool
	cat       *catalog.Catalog
	idByPath  map[string]core.ModelID
	loader    *fakeLoader
	reclaimer *fakeReclaimer
	clk       *fakeClock
}

func newTestPoolEnv(t *testing.T, count int, mutate func(*Config)) *testPoolEnv {
	t.Helper()
	cat, idByPath := newTestCatalog(t, count)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()
	cfg := DefaultConfig()
	cfg.Clock = clk
	if mutate != nil {
		mutate(&cfg)
	}
	p := New(cat, loader, reclaimer, cfg)
	t.Cleanup(func() { _ = p.Close() })
	return &testPoolEnv{
		pool:      p,
		cat:       cat,
		idByPath:  idByPath,
		loader:    loader,
		reclaimer: reclaimer,
		clk:       clk,
	}
}

func ptr[T any](v T) *T { return &v }

func (r *fakeReclaimer) CurrentRSSMB() (float64, error) {
	return float64(r.rssMB.Load()), nil
}

func (r *fakeReclaimer) Allocator() string { return "jemalloc" }

func newTestCatalog(t *testing.T, count int) (*catalog.Catalog, map[string]core.ModelID) {
	t.Helper()
	dir := t.TempDir()
	idByPath := make(map[string]core.ModelID)

	for i := 0; i < count; i++ {
		name := fmt.Sprintf("%d.vvm", i)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("vvm"), 0o644); err != nil {
			t.Fatal(err)
		}
		id, _ := core.ParseModelID(fmt.Sprintf("00000000-0000-0000-0000-0000000000%02x", i+1))
		idByPath[p] = id
	}

	cat, err := catalog.ScanDir(dir, catalog.InspectorFunc(func(path string) (core.ModelID, string, error) {
		var idx int
		fmt.Sscanf(filepath.Base(path), "%d.vvm", &idx)
		id := idByPath[path]
		metas := fmt.Sprintf(`[{"name":"Speaker%d","speaker_uuid":"uuid-%d","version":"0.17.0","styles":[{"id":%d,"name":"Normal","type":"talk"}]}]`, idx, idx, idx)
		return id, metas, nil
	}))
	if err != nil {
		t.Fatalf("ScanDir: %v", err)
	}
	return cat, idByPath
}

func TestPoolElasticBurstAndRSSSuppression(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 6)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	reclaimer.rssMB.Store(1000) // Below 2400 MB limit.
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()

	// Load 1 base slot (style 0).
	l0, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatalf("Acquire(0): %v", err)
	}
	l0.Release()

	// Expand to 2nd burst slot (style 1).
	l1, err := p.Acquire(ctx, 1)
	if err != nil {
		t.Fatalf("Acquire(1): %v", err)
	}
	l1.Release()

	st := p.Status()
	if st.LoadedSlots != 2 {
		t.Fatalf("LoadedSlots = %d, want 2", st.LoadedSlots)
	}
	if st.Evictions != 0 {
		t.Fatalf("expected 0 evictions during burst, got %d", st.Evictions)
	}

	// Burst slot (1.vvm) should expire after BurstIdleTTL (45s), while base slot (0.vvm) remains until 90s!
	clk.Advance(45 * time.Second)
	st = p.Status()
	if st.LoadedSlots != 1 {
		t.Fatalf("expected 1 slot remaining after burst TTL 45s, got %d", st.LoadedSlots)
	}
	if reclaimer.purgeCalls.Load() != 1 {
		t.Fatalf("expected 1 purge after 1 burst expiration, got %d", reclaimer.purgeCalls.Load())
	}

	// Now simulate high RSS (> 2400 MB): 2nd distinct model MUST evict instead of bursting!
	reclaimer.rssMB.Store(2500)
	lease, err := p.Acquire(ctx, 5)
	if err != nil {
		t.Fatalf("Acquire(5) under high RSS: %v", err)
	}
	lease.Release()

	st = p.Status()
	if st.LoadedSlots != 1 {
		t.Fatalf("expected burst suppression to keep 1 slot, got %d", st.LoadedSlots)
	}
	if st.Evictions != 2 {
		t.Fatalf("expected 2 total evictions, got %d", st.Evictions)
	}
	if st.IdleExpirations != 1 || st.CapacityEvictions != 1 {
		t.Fatalf("expected 1 idle expiration and 1 capacity eviction, got idle=%d capacity=%d", st.IdleExpirations, st.CapacityEvictions)
	}

	// Headroom check: even when RSS <= MaxRSSMB (2350 <= 2400), RSS + projectedBurstSlotRSSMB (90) > 2400
	// must suppress bursting into a 2nd slot instead of overshooting MaxRSSMB.
	reclaimer.rssMB.Store(2350)
	lease2, err := p.Acquire(ctx, 2)
	if err != nil {
		t.Fatalf("Acquire(2) near MaxRSSMB headroom: %v", err)
	}
	lease2.Release()
	st = p.Status()
	if st.LoadedSlots != 1 {
		t.Fatalf("expected RSS headroom check to keep 1 slot, got %d", st.LoadedSlots)
	}
	if st.CapacityEvictions != 2 || st.IdleExpirations != 1 || st.Evictions != 3 {
		t.Fatalf("unexpected eviction breakdown after headroom eviction: %+v", st)
	}
}

func TestPoolMinDwellAndPrewarmSemantics(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	reclaimer.rssMB.Store(2500) // Force capacity 1 so 2nd requires eviction.
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()
	lease, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()

	// Prewarm style 1 immediately while slot 0 is within MinDwell (30s).
	results, _, err := p.Prewarm(ctx, []uint32{1}, true)
	if err != nil {
		t.Fatalf("Prewarm: %v", err)
	}
	if len(results) != 1 || results[0].Status != "skipped_pool_busy" {
		t.Fatalf("expected skipped_pool_busy during MinDwell, got %+v", results)
	}

	// Advance past MinDwell (30s); now Prewarm can evict oldest slot (0.vvm).
	clk.Advance(31 * time.Second)
	results, _, err = p.Prewarm(ctx, []uint32{1}, true)
	if err != nil {
		t.Fatalf("Prewarm after MinDwell: %v", err)
	}
	if results[0].Status != "loaded" || !results[0].Unclaimed {
		t.Fatalf("expected loaded unclaimed, got %+v", results[0])
	}

	// Unclaimed prewarm slot expires after 30s if never inferred.
	clk.Advance(30 * time.Second)
	loaded, err := p.IsLoadedStyle(1)
	if err != nil || loaded {
		t.Fatalf("expected unclaimed prewarm slot to expire at 30s, loaded=%v err=%v", loaded, err)
	}
}

func TestPoolCohortFloorTouch(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()

	// Infer style 0 at t=0 -> expires at t=90s.
	l0, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()

	// Advance 60s: style 0 has 30s left (< 45s floor), lastInferenceAt is 60s ago (<= 10m cohort window).
	clk.Advance(60 * time.Second)

	// Infer style 1 -> style 0 should be floor-touched to 45s (t=105s)!
	l1, err := p.Acquire(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	l1.Release()

	// Advance 40s (to t=100s): without floor touch, style 0 would have expired at 90s!
	clk.Advance(40 * time.Second)
	loaded, err := p.IsLoadedStyle(0)
	if err != nil || !loaded {
		t.Fatalf("expected style 0 to survive past 90s due to cohort floor touch, loaded=%v err=%v", loaded, err)
	}

	// Advance another 5s (to t=105s): style 0 expires now.
	clk.Advance(5 * time.Second)
	loaded, err = p.IsLoadedStyle(0)
	if err != nil || loaded {
		t.Fatalf("expected style 0 to expire at t=105s, loaded=%v", loaded)
	}

	// CohortFloorTTL larger than a burst slot's BurstIdleTTL must be capped at BurstIdleTTL.
	clkCap := newFakeClock()
	cfgCap := DefaultConfig()
	cfgCap.Clock = clkCap
	cfgCap.CohortFloorTTL = 120 * time.Second
	pCap := New(cat, newFakeLoader(idByPath), &fakeReclaimer{}, cfgCap)
	defer pCap.Close()

	c0, err := pCap.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	c0.Release()
	c1, err := pCap.Acquire(ctx, 1) // burst slot (expires at t=45s)
	if err != nil {
		t.Fatal(err)
	}
	c1.Release()

	clkCap.Advance(30 * time.Second) // burst slot has 15s left
	c0b, err := pCap.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	c0b.Release()

	// Even with CohortFloorTTL=120s, burst slot 1 must be capped to BurstIdleTTL (45s from touch = t=75s).
	clkCap.Advance(44 * time.Second) // t=74s
	if loaded, _ := pCap.IsLoadedStyle(1); !loaded {
		t.Fatal("expected burst slot 1 to remain loaded at t=74s")
	}
	clkCap.Advance(1 * time.Second) // t=75s
	if loaded, _ := pCap.IsLoadedStyle(1); loaded {
		t.Fatal("expected burst slot 1 cohort touch capped at BurstIdleTTL (45s)")
	}
}

func TestPoolSingleflightCoalescing(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 1)
	loader := newFakeLoader(idByPath)
	loader.loadDelay = 30 * time.Millisecond
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	const n = 10
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			lease, err := p.Acquire(context.Background(), 0)
			if err != nil {
				t.Errorf("Acquire: %v", err)
				return
			}
			lease.Release()
		})
	}
	wg.Wait()

	if calls := loader.loadCalls.Load(); calls != 1 {
		t.Fatalf("expected 1 LoadVoiceModel call via singleflight, got %d", calls)
	}
}

func TestPoolExplicitAndDeferredUnload(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()
	l0, err := p.Acquire(ctx, 0) // held active
	if err != nil {
		t.Fatal(err)
	}
	l1, err := p.Acquire(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	l1.Release() // idle

	res, err := p.Unload(true, nil)
	if err != nil {
		t.Fatalf("Unload(all): %v", err)
	}
	if len(res.Unloaded) != 1 || res.Unloaded[0] != "1.vvm" {
		t.Fatalf("expected 1.vvm unloaded immediately, got %+v", res.Unloaded)
	}
	if len(res.Deferred) != 1 || res.Deferred[0] != "0.vvm" {
		t.Fatalf("expected 0.vvm deferred while in-flight, got %+v", res.Deferred)
	}
	if reclaimer.purgeCalls.Load() != 1 {
		t.Fatalf("expected 1 purge after immediate unload, got %d", reclaimer.purgeCalls.Load())
	}

	// Releasing l0 should immediately unload 0.vvm using allocator-only purge (no STW GC).
	allocBeforeDeferred := reclaimer.purgeAllocatorCalls.Load()
	l0.Release()
	loaded0, _ := p.IsLoadedStyle(0)
	if loaded0 {
		t.Fatal("expected 0.vvm to be unloaded immediately on lease release")
	}
	if reclaimer.purgeCalls.Load() != 1 {
		t.Fatalf("expected full purge count to remain 1 on deferred release, got %d", reclaimer.purgeCalls.Load())
	}
	if got := reclaimer.purgeAllocatorCalls.Load() - allocBeforeDeferred; got != 1 {
		t.Fatalf("expected 1 PurgeAllocator call on deferred release, got %d", got)
	}

	// Re-acquiring style 0 should increment Reloads (not Loads).
	l0Again, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0Again.Release()
	st := p.Status()
	if st.Loads != 2 || st.Reloads != 1 {
		t.Fatalf("expected loads=2 reloads=1, got loads=%d reloads=%d", st.Loads, st.Reloads)
	}
}

func TestPoolUnloadFailureRetainsSlotAndAllowsRetry(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 4)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	reclaimer.rssMB.Store(2500) // Force eviction when loading 4th model.
	clk := newFakeClock()

	var failUnload atomic.Bool
	boom := errors.New("unload failed")
	loader.unloadErr = func(core.ModelID) error {
		if failUnload.Load() {
			return boom
		}
		return nil
	}

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()

	// 1. Explicit Unload failure retains slot and allows retry.
	l0, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()

	failUnload.Store(true)
	res, err := p.Unload(false, []uint32{0})
	if !errors.Is(err, boom) {
		t.Fatalf("expected unload error %v, got %v", boom, err)
	}
	if len(res.Unloaded) != 0 {
		t.Fatalf("expected no unloaded models on error, got %+v", res.Unloaded)
	}
	if loaded, _ := p.IsLoadedStyle(0); !loaded {
		t.Fatal("expected style 0 to remain tracked after explicit unload failure")
	}

	failUnload.Store(false)
	res, err = p.Unload(false, []uint32{0})
	if err != nil || len(res.Unloaded) != 1 || res.Unloaded[0] != "0.vvm" {
		t.Fatalf("retry Unload(0) = (%+v, %v), want 0.vvm unloaded", res, err)
	}
	if loaded, _ := p.IsLoadedStyle(0); loaded {
		t.Fatal("expected style 0 unloaded on retry")
	}

	// 2. TTL expireSlot failure retains slot and reschedules timer for retry.
	l0, err = p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()

	failUnload.Store(true)
	clk.Advance(cfg.BaseIdleTTL)
	if loaded, _ := p.IsLoadedStyle(0); !loaded {
		t.Fatal("expected style 0 to remain tracked after expireSlot unload failure")
	}

	failUnload.Store(false)
	clk.Advance(cfg.BaseIdleTTL)
	if loaded, _ := p.IsLoadedStyle(0); loaded {
		t.Fatal("expected style 0 to expire on retried timer")
	}

	// 3. Deferred releaseLease unload failure retains slot and clears pendingUnload.
	l0, err = p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err = p.Unload(false, []uint32{0})
	if err != nil || len(res.Deferred) != 1 {
		t.Fatalf("expected deferred unload for 0.vvm, got res=%+v err=%v", res, err)
	}
	failUnload.Store(true)
	l0.Release()
	if loaded, _ := p.IsLoadedStyle(0); !loaded {
		t.Fatal("expected style 0 retained after deferred unload failure")
	}
	for _, s := range p.Status().Slots {
		if s.VVM == "0.vvm" && s.PendingUnload {
			t.Fatal("expected pendingUnload reset after deferred unload failure")
		}
	}

	// 4. Eviction unload failure in loadModel retains victim slot and allows retry.
	clk.Advance(cfg.MinDwellTTL + time.Second)
	failUnload.Store(true)
	if _, err := p.Acquire(ctx, 1); !errors.Is(err, boom) {
		t.Fatalf("expected eviction unload error %v, got %v", boom, err)
	}
	if st := p.Status(); st.LoadedSlots != 1 {
		t.Fatalf("expected 1 slot retained after eviction failure, got %d", st.LoadedSlots)
	}

	failUnload.Store(false)
	l1, err := p.Acquire(ctx, 1)
	if err != nil {
		t.Fatalf("retry Acquire(1) after eviction failure: %v", err)
	}
	l1.Release()
	if st := p.Status(); st.LoadedSlots != 1 {
		t.Fatalf("expected 1 slot after successful retry eviction, got %d", st.LoadedSlots)
	}
}

func TestPoolSingleflightContextCancellation(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 1)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	loadStarted := make(chan struct{})
	loadRelease := make(chan struct{})
	var startOnce sync.Once
	loader.onLoad = func(string) {
		startOnce.Do(func() { close(loadStarted) })
		<-loadRelease
	}

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	// Caller A leads singleflight and completes once loadRelease closes.
	aDone := make(chan error, 1)
	go func() {
		lease, err := p.Acquire(context.Background(), 0)
		if err == nil {
			lease.Release()
		}
		aDone <- err
	}()
	<-loadStarted

	// Caller B (Acquire) joins singleflight and cancels early.
	ctxB, cancelB := context.WithCancel(context.Background())
	bDone := make(chan error, 1)
	go func() {
		_, err := p.Acquire(ctxB, 0)
		bDone <- err
	}()
	cancelB()
	select {
	case err := <-bDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Acquire caller B got %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Acquire caller B did not return promptly on context cancellation")
	}

	// Caller C (Prewarm) joins singleflight and cancels early.
	ctxC, cancelC := context.WithCancel(context.Background())
	cDone := make(chan error, 1)
	go func() {
		_, _, err := p.Prewarm(ctxC, []uint32{0}, false)
		cDone <- err
	}()
	cancelC()
	select {
	case err := <-cDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Prewarm caller C got %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Prewarm caller C did not return promptly on context cancellation")
	}

	// Unblock load and verify caller A completes with exactly 1 LoadVoiceModel call.
	close(loadRelease)
	if err := <-aDone; err != nil {
		t.Fatalf("Acquire caller A failed: %v", err)
	}
	if calls := loader.loadCalls.Load(); calls != 1 {
		t.Fatalf("expected 1 LoadVoiceModel call, got %d", calls)
	}
}

func TestPoolBurstPromotionOnUnload(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	reclaimer.rssMB.Store(1000) // Allow burst up to 2 slots.
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()
	for i := uint32(0); i < 2; i++ {
		lease, err := p.Acquire(ctx, i)
		if err != nil {
			t.Fatal(err)
		}
		lease.Release()
	}

	// Confirm 1.vvm started as a burst slot.
	var burstBefore bool
	for _, s := range p.Status().Slots {
		if s.VVM == "1.vvm" {
			burstBefore = s.IsBurst
		}
	}
	if !burstBefore {
		t.Fatal("expected 1.vvm to be marked isBurst=true when 2 slots are loaded")
	}

	// Unload base slot (0.vvm); total drops to 1 (BaseSlots) so 1.vvm must be promoted immediately.
	if _, err := p.Unload(false, []uint32{0}); err != nil {
		t.Fatalf("Unload(0): %v", err)
	}
	for _, s := range p.Status().Slots {
		if s.VVM == "1.vvm" && s.IsBurst {
			t.Fatal("expected 1.vvm to be promoted (isBurst=false) immediately after unload dropped slots to BaseSlots")
		}
	}

	// Advance past BurstIdleTTL (45s): 1.vvm must remain loaded until BaseIdleTTL (90s).
	clk.Advance(cfg.BurstIdleTTL)
	if loaded, _ := p.IsLoadedStyle(1); !loaded {
		t.Fatal("expected promoted slot 1.vvm to survive past BurstIdleTTL")
	}

	clk.Advance(cfg.BaseIdleTTL - cfg.BurstIdleTTL)
	if loaded, _ := p.IsLoadedStyle(1); loaded {
		t.Fatal("expected promoted slot 1.vvm to expire at BaseIdleTTL")
	}
}

func TestPoolCloseWaitsForInFlightUnload(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 1)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	unloadStarted := make(chan struct{})
	unloadRelease := make(chan struct{})
	var startOnce sync.Once
	loader.onUnload = func(core.ModelID) {
		startOnce.Do(func() { close(unloadStarted) })
		<-unloadRelease
	}

	cfg := DefaultConfig()
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)

	lease, err := p.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()

	unloadDone := make(chan error, 1)
	go func() {
		_, err := p.Unload(false, []uint32{0})
		unloadDone <- err
	}()
	<-unloadStarted

	closeDone := make(chan error, 1)
	go func() {
		closeDone <- p.Close()
	}()

	select {
	case err := <-closeDone:
		t.Fatalf("Close returned before in-flight unload completed (err=%v)", err)
	case <-time.After(50 * time.Millisecond):
	}

	close(unloadRelease)
	if err := <-unloadDone; err != nil {
		t.Fatalf("Unload failed: %v", err)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if calls := loader.unloadCalls.Load(); calls != 1 {
		t.Fatalf("expected exactly 1 UnloadVoiceModel call (no double-unload), got %d", calls)
	}
}

func TestPoolAcquireWaitQueueTimeoutAndCancel(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}

	cfg := DefaultConfig()
	cfg.BaseSlots = 1
	cfg.MaxSlots = 1
	cfg.AcquireWaitTimeout = 120 * time.Millisecond
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	// Hold slot 0 busy.
	l0, err := p.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Waiter wakes immediately when l0 is released.
	woke := make(chan error, 1)
	go func() {
		l1, err := p.Acquire(context.Background(), 1)
		if err == nil {
			l1.Release()
		}
		woke <- err
	}()
	time.Sleep(25 * time.Millisecond)
	l0.Release()
	select {
	case err := <-woke:
		if err != nil {
			t.Fatalf("waiter should succeed after releaseLease, got %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("waiter did not wake after releaseLease")
	}

	// Hold slot 1 busy for timeout and cancel tests.
	l1, err := p.Acquire(context.Background(), 1)
	if err != nil {
		t.Fatal(err)
	}
	defer l1.Release()

	// 2. Pure saturation returns ErrPoolExhausted after AcquireWaitTimeout.
	start := time.Now()
	if _, err := p.Acquire(context.Background(), 0); !errors.Is(err, ErrPoolExhausted) {
		t.Fatalf("expected ErrPoolExhausted, got %v", err)
	}
	if elapsed := time.Since(start); elapsed < 80*time.Millisecond {
		t.Fatalf("expected wait before ErrPoolExhausted, returned in %v", elapsed)
	}

	// 3. Caller cancellation returns ctx.Err() instead of ErrPoolExhausted.
	ctxCancel, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := p.Acquire(ctxCancel, 0); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected context.DeadlineExceeded, got %v", err)
	}

	// 4. Negative AcquireWaitTimeout disables waiting completely.
	cfgNoWait := cfg
	cfgNoWait.AcquireWaitTimeout = -1
	pNoWait := New(cat, newFakeLoader(idByPath), reclaimer, cfgNoWait)
	defer pNoWait.Close()
	held, err := pNoWait.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer held.Release()
	start = time.Now()
	if _, err := pNoWait.Acquire(context.Background(), 1); !errors.Is(err, ErrPoolExhausted) {
		t.Fatalf("expected immediate ErrPoolExhausted, got %v", err)
	}
	if elapsed := time.Since(start); elapsed > 50*time.Millisecond {
		t.Fatalf("expected immediate return without waiting, took %v", elapsed)
	}
}

type fakeResolver struct {
	mu          sync.Mutex
	paths       map[core.ModelID]string
	unloaded    []core.ModelID
	resolveSeen context.Context
}

func (r *fakeResolver) ResolvePath(ctx context.Context, id core.ModelID) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.resolveSeen = ctx
	p, ok := r.paths[id]
	if !ok {
		return "", fmt.Errorf("no path for %s", id.String())
	}
	return p, nil
}

func (r *fakeResolver) OnModelUnloaded(id core.ModelID) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.unloaded = append(r.unloaded, id)
}

func TestPoolIdleStateAndResolverHooks(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 1)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	resolver := &fakeResolver{paths: make(map[core.ModelID]string)}
	var model0 core.ModelID
	for path, id := range idByPath {
		resolver.paths[id] = path
		model0 = id
	}

	baseCtx, cancelBase := context.WithCancel(context.Background())
	defer cancelBase()

	cfg := DefaultConfig()
	cfg.Clock = clk
	cfg.PathResolver = resolver
	cfg.BaseContext = baseCtx
	p := New(cat, loader, reclaimer, cfg)

	if idle, _ := p.IdleState(); !idle {
		t.Fatal("expected new pool to start idle")
	}

	clk.Advance(10 * time.Second)
	lease, err := p.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatalf("Acquire with resolver: %v", err)
	}
	if resolver.resolveSeen != baseCtx {
		t.Fatal("expected ResolvePath to receive BaseContext rather than caller ctx")
	}
	if !p.IsModelActive(model0) {
		t.Fatal("expected model0 active while loaded")
	}
	if p.IsIdle() {
		t.Fatal("expected pool non-idle while model0 loaded")
	}
	lease.Release()

	clk.Advance(20 * time.Second)
	if _, err := p.UnloadAll(); err != nil {
		t.Fatalf("UnloadAll: %v", err)
	}
	idle, lastIdle := p.IdleState()
	if !idle || !lastIdle.Equal(clk.Now()) {
		t.Fatalf("expected pool idle at %v, got idle=%v lastIdle=%v", clk.Now(), idle, lastIdle)
	}
	if p.IsModelActive(model0) {
		t.Fatal("expected model0 inactive after UnloadAll")
	}

	resolver.mu.Lock()
	defer resolver.mu.Unlock()
	if len(resolver.unloaded) != 1 || resolver.unloaded[0] != model0 {
		t.Fatalf("expected OnModelUnloaded(%s), got %v", model0.String(), resolver.unloaded)
	}

	_ = p.Close()
}

func TestPoolEvictionUsesPurgeAllocatorNotFullPurge(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 2)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.BaseSlots = 1
	cfg.MaxSlots = 1
	cfg.MinDwellTTL = 10 * time.Second
	cfg.Clock = clk

	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()
	l0, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()

	clk.Advance(15 * time.Second)
	l1, err := p.Acquire(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	l1.Release()

	// 1 after initial load of 0, 1 after evicting 0, 1 after loading 1 (0 full Purge calls).
	if got := reclaimer.purgeAllocatorCalls.Load(); got != 3 {
		t.Fatalf("expected 3 PurgeAllocator calls across load/evict/load, got %d", got)
	}
	if got := reclaimer.purgeCalls.Load(); got != 0 {
		t.Fatalf("expected 0 full Purge calls on eviction, got %d", got)
	}

	// Explicit Unload must still trigger full Purge (including Go heap scavenge).
	if _, err := p.UnloadAll(); err != nil {
		t.Fatal(err)
	}
	if got := reclaimer.purgeCalls.Load(); got != 1 {
		t.Fatalf("expected 1 full Purge call on UnloadAll, got %d", got)
	}
}

func TestPoolUpdatePolicyDynamicSlotsTTLsPurgeAndRace(t *testing.T) {
	cat, idByPath := newTestCatalog(t, 4)
	loader := newFakeLoader(idByPath)
	reclaimer := &fakeReclaimer{}
	reclaimer.rssMB.Store(100)
	clk := newFakeClock()

	cfg := DefaultConfig()
	cfg.BaseSlots = 1
	cfg.MaxSlots = 1
	cfg.BaseIdleTTL = 60 * time.Second
	cfg.BurstIdleTTL = 30 * time.Second
	cfg.MinDwellTTL = 10 * time.Second
	cfg.Clock = clk
	p := New(cat, loader, reclaimer, cfg)
	defer p.Close()

	ctx := context.Background()

	// 1. Lease.Hit is false on cold miss, true on warm hit.
	l0, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	if l0.Hit {
		t.Fatal("expected cold Acquire Lease.Hit=false")
	}
	l0Warm, err := p.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !l0Warm.Hit {
		t.Fatal("expected warm Acquire Lease.Hit=true")
	}
	l0Warm.Release()

	// 2. Increasing MaxSlots wakes a blocked Acquire waiter immediately.
	woke := make(chan error, 1)
	go func() {
		l1, err := p.Acquire(ctx, 1)
		if err == nil {
			l1.Release()
		}
		woke <- err
	}()
	time.Sleep(25 * time.Millisecond)
	allocBeforeDisable := reclaimer.purgeAllocatorCalls.Load()
	snap, err := p.UpdatePolicy(PolicyUpdate{
		BaseSlots:       ptr(2),
		MaxSlots:        ptr(3),
		BaseIdleTTL:     ptr(120 * time.Second),
		PurgeOnEvict:    ptr(false),
		FreeOSMemOnIdle: ptr(false),
	})
	if err != nil {
		t.Fatalf("UpdatePolicy expand: %v", err)
	}
	if snap.BaseSlots != 2 || snap.MaxSlots != 3 || snap.PurgeOnEvict || snap.FreeOSMemOnIdle {
		t.Fatalf("unexpected policy snapshot: %+v", snap)
	}
	select {
	case err := <-woke:
		if err != nil {
			t.Fatalf("blocked waiter should succeed after UpdatePolicy expanded capacity: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("blocked waiter did not wake after UpdatePolicy expanded capacity")
	}
	l0.Release()

	// 3. TTL reschedule: style 0 and 1 stay alive past original 60s TTL (now 120s).
	clk.Advance(70 * time.Second)
	if loaded, _ := p.IsLoadedStyle(0); !loaded {
		t.Fatal("expected style 0 alive after BaseIdleTTL extended to 120s")
	}

	// 4. FreeOSMemOnIdle=false & PurgeOnEvict=false suppress both post-load and idle expiry purges.
	clk.Advance(60 * time.Second) // t=130s -> both expire
	if st := p.Status(); st.LoadedSlots != 0 {
		t.Fatalf("expected 0 slots after 120s TTL, got %d", st.LoadedSlots)
	}
	if reclaimer.purgeCalls.Load() != 0 || reclaimer.purgeAllocatorCalls.Load() != allocBeforeDisable {
		t.Fatalf("expected zero purges after flags disabled, got full=%d allocDelta=%d",
			reclaimer.purgeCalls.Load(), reclaimer.purgeAllocatorCalls.Load()-allocBeforeDisable)
	}

	// 5. Validation errors.
	if _, err := p.UpdatePolicy(PolicyUpdate{BaseSlots: ptr(4), MaxSlots: ptr(2)}); !errors.Is(err, ErrInvalidPolicy) {
		t.Fatalf("expected ErrInvalidPolicy for max<base, got %v", err)
	}
	if _, err := p.UpdatePolicy(PolicyUpdate{BaseIdleTTL: ptr(-time.Second)}); !errors.Is(err, ErrInvalidPolicy) {
		t.Fatalf("expected ErrInvalidPolicy for negative BaseIdleTTL, got %v", err)
	}

	// 6. MaxRSSMB=0 normalizes to -1 (disabled).
	snap, err = p.UpdatePolicy(PolicyUpdate{MaxRSSMB: ptr(0)})
	if err != nil || snap.MaxRSSMB != -1 {
		t.Fatalf("expected MaxRSSMB=0 normalized to -1, got %+v err=%v", snap, err)
	}

	// 7. Concurrent UpdatePolicy + Acquire race check.
	var wg sync.WaitGroup
	wg.Go(func() {
		for i := range 40 {
			b := 1 + (i % 2)
			m := b + (i % 2)
			_, _ = p.UpdatePolicy(PolicyUpdate{
				BaseSlots:       ptr(b),
				MaxSlots:        ptr(m),
				MaxRSSMB:        ptr(500 + (i%3)*200),
				PurgeOnEvict:    ptr(i%2 == 0),
				FreeOSMemOnIdle: ptr(i%3 == 0),
			})
		}
	})
	wg.Go(func() {
		for i := range 40 {
			l, err := p.Acquire(ctx, uint32(i%2))
			if err == nil {
				l.Release()
			}
		}
	})
	wg.Wait()
}

func TestPoolDropPageCacheAndUnloadReclaimMode(t *testing.T) {
	env := newTestPoolEnv(t, 1, func(cfg *Config) {
		cfg.FreeOSMemOnIdle = ptr(false)
		cfg.PurgeOnEvict = ptr(true)
	})
	l, err := env.pool.Acquire(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	l.Release()

	if got := env.reclaimer.dropPageCacheCalls.Load(); got != 1 {
		t.Fatalf("expected 1 DropPageCache call on load, got %d", got)
	}
	if got := env.reclaimer.purgeAllocatorCalls.Load(); got != 1 {
		t.Fatalf("expected 1 PurgeAllocator call on load when PurgeOnEvict=true, got %d", got)
	}
	if _, err := env.pool.UnloadAll(); err != nil {
		t.Fatalf("UnloadAll: %v", err)
	}
	if got := env.reclaimer.purgeCalls.Load(); got != 0 {
		t.Fatalf("expected 0 full Purge calls when FreeOSMemOnIdle=false, got %d", got)
	}
	if got := env.reclaimer.purgeAllocatorCalls.Load(); got != 2 {
		t.Fatalf("expected 2 PurgeAllocator calls (load + unload) when FreeOSMemOnIdle=false and PurgeOnEvict=true, got %d", got)
	}
}

func TestLeaseAcquireSynthGatePerVVMAndCancel(t *testing.T) {
	env := newTestPoolEnv(t, 2, func(cfg *Config) {
		cfg.BaseSlots = 2
		cfg.MaxSlots = 2
	})
	ctx := context.Background()

	// Two leases on the same VVM (style 0) share one per-VVM synthesis gate.
	l1, err := env.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l1.Release()
	l2, err := env.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l2.Release()

	// Lease on a distinct VVM (style 1) gets an independent gate.
	lOther, err := env.pool.Acquire(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer lOther.Release()

	rel1, err := l1.AcquireSynthGate(ctx)
	if err != nil {
		t.Fatalf("l1 AcquireSynthGate: %v", err)
	}

	// Distinct VVM must not block while VVM 0 gate is held.
	relOther, err := lOther.AcquireSynthGate(ctx)
	if err != nil {
		t.Fatalf("lOther AcquireSynthGate: %v", err)
	}
	relOther()

	// Second caller on same VVM respects context cancellation while queued.
	cancelCtx, cancel := context.WithTimeout(ctx, 25*time.Millisecond)
	defer cancel()
	if _, err := l2.AcquireSynthGate(cancelCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded on same-VVM gate contention, got %v", err)
	}

	// Releasing rel1 (idempotently) unblocks l2 immediately.
	acquired := make(chan func(), 1)
	go func() {
		rel2, gErr := l2.AcquireSynthGate(ctx)
		if gErr == nil {
			acquired <- rel2
		}
	}()
	rel1()
	rel1() // idempotent second release must not block or corrupt gate

	select {
	case rel2 := <-acquired:
		rel2()
	case <-time.After(time.Second):
		t.Fatal("expected l2 to acquire same-VVM synth gate after l1 released")
	}
}

func TestPoolAcquireSynthSlotGlobalCapEvictionAndClose(t *testing.T) {
	env := newTestPoolEnv(t, 3, func(cfg *Config) {
		cfg.BaseSlots = 3
		cfg.MaxSlots = 3
		cfg.ConcurrentSessions = true
		cfg.MaxConcurrentSynth = 4
		cfg.SynthConcurrencyPerVVM = 4
	})
	ctx := context.Background()

	st := env.pool.Status()
	if !st.ConcurrentSessions || st.MaxConcurrentSynth != 4 || st.SynthConcurrencyPerVVM != 4 || st.InFlight != 0 {
		t.Fatalf("unexpected initial status concurrency fields: %+v", st)
	}

	// Acquire a VVM slot, then release its lease so it is loaded and idle.
	warmLease, err := env.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	warmLease.Release()

	// Fill all 4 global synthesis permits (without holding any VVM slot leases).
	releases := make([]func(), 0, 4)
	for i := range 4 {
		rel, err := env.pool.AcquireSynthSlot(ctx)
		if err != nil {
			t.Fatalf("AcquireSynthSlot #%d: %v", i, err)
		}
		releases = append(releases, rel)
	}

	if st := env.pool.Status(); st.InFlight != 4 {
		t.Fatalf("InFlight = %d, want 4", st.InFlight)
	}
	if env.pool.IsIdle() {
		t.Fatal("expected pool not idle while global synthesis permits are held")
	}

	// 5th caller blocks on global semaphore and honors context cancellation without touching VVM slot.inFlight.
	cancelCtx, cancel := context.WithTimeout(ctx, 25*time.Millisecond)
	defer cancel()
	if _, err := env.pool.AcquireSynthSlot(cancelCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded on 5th global synth slot, got %v", err)
	}

	// Start a queued waiter on the global cap; UnloadAll MUST unload the idle VVM immediately (no starvation).
	waiterDone := make(chan error, 1)
	go func() {
		rel, wErr := env.pool.AcquireSynthSlot(ctx)
		if wErr == nil {
			rel()
		}
		waiterDone <- wErr
	}()

	unloadRes, err := env.pool.UnloadAll()
	if err != nil {
		t.Fatalf("UnloadAll while global cap saturated: %v", err)
	}
	if len(unloadRes.Unloaded) != 1 || len(unloadRes.Deferred) != 0 {
		t.Fatalf("expected immediate unload without waiter starvation, got %+v", unloadRes)
	}

	// Releasing permits idempotently unblocks the waiter and returns InFlight to 0.
	releases[0]()
	releases[0]() // idempotent second call
	select {
	case wErr := <-waiterDone:
		if wErr != nil {
			t.Fatalf("queued AcquireSynthSlot waiter failed: %v", wErr)
		}
	case <-time.After(time.Second):
		t.Fatal("queued AcquireSynthSlot waiter did not unblock after permit release")
	}
	for _, rel := range releases[1:] {
		rel()
	}
	if st := env.pool.Status(); st.InFlight != 0 {
		t.Fatalf("InFlight after releases = %d, want 0", st.InFlight)
	}
	if !env.pool.IsIdle() {
		t.Fatal("expected pool idle after all slots unloaded and all global permits released")
	}

	// Verify Pool.Close() wakes both AcquireSynthSlot and Lease.AcquireSynthGate waiters with ErrClosed.
	closeEnv := newTestPoolEnv(t, 1, func(cfg *Config) {
		cfg.BaseSlots = 1
		cfg.MaxSlots = 1
		cfg.MaxConcurrentSynth = 1
		cfg.SynthConcurrencyPerVVM = 1
	})
	relGlobal, err := closeEnv.pool.AcquireSynthSlot(ctx)
	if err != nil {
		t.Fatal(err)
	}
	l1, err := closeEnv.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := closeEnv.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	relGate, err := l1.AcquireSynthGate(ctx)
	if err != nil {
		t.Fatal(err)
	}

	globalWaitErr := make(chan error, 1)
	go func() {
		_, e := closeEnv.pool.AcquireSynthSlot(ctx)
		globalWaitErr <- e
	}()
	gateWaitErr := make(chan error, 1)
	go func() {
		_, e := l2.AcquireSynthGate(ctx)
		gateWaitErr <- e
	}()

	time.Sleep(15 * time.Millisecond)
	if err := closeEnv.pool.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-globalWaitErr:
		if !errors.Is(err, ErrClosed) {
			t.Fatalf("global waiter err = %v, want ErrClosed", err)
		}
	case <-time.After(time.Second):
		t.Fatal("global waiter did not wake on Pool.Close()")
	}
	select {
	case err := <-gateWaitErr:
		if !errors.Is(err, ErrClosed) {
			t.Fatalf("gate waiter err = %v, want ErrClosed", err)
		}
	case <-time.After(time.Second):
		t.Fatal("gate waiter did not wake on Pool.Close()")
	}
	relGate()
	l2.Release()
	l1.Release()
	relGlobal()
}

func TestPoolSynthConcurrencyPerVVMSharedWeight(t *testing.T) {
	env := newTestPoolEnv(t, 1, func(cfg *Config) {
		cfg.BaseSlots = 1
		cfg.MaxSlots = 1
		cfg.ConcurrentSessions = true
		cfg.MaxConcurrentSynth = 4
		cfg.SynthConcurrencyPerVVM = 4
	})
	ctx := context.Background()

	leases := make([]*Lease, 5)
	for i := range 5 {
		l, err := env.pool.Acquire(ctx, 0)
		if err != nil {
			t.Fatalf("Acquire #%d: %v", i, err)
		}
		leases[i] = l
		defer l.Release()
	}

	// Up to 4 leases share the same VVM's synthGate simultaneously.
	rels := make([]func(), 4)
	for i := range 4 {
		r, err := leases[i].AcquireSynthGate(ctx)
		if err != nil {
			t.Fatalf("AcquireSynthGate #%d: %v", i, err)
		}
		rels[i] = r
	}

	// 5th lease on the same VVM blocks while 4 are active.
	cancelCtx, cancel := context.WithTimeout(ctx, 25*time.Millisecond)
	defer cancel()
	if _, err := leases[4].AcquireSynthGate(cancelCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded for 5th same-VVM synth gate caller, got %v", err)
	}

	// Releasing one unblocks the 5th.
	rels[0]()
	r5, err := leases[4].AcquireSynthGate(ctx)
	if err != nil {
		t.Fatalf("5th AcquireSynthGate after release: %v", err)
	}
	r5()
	for _, r := range rels[1:] {
		r()
	}
}

func TestPoolRSSAllowsBurstDeductsInFlightScratch(t *testing.T) {
	env := newTestPoolEnv(t, 3, func(cfg *Config) {
		cfg.BaseSlots = 1
		cfg.MaxSlots = 2
		cfg.MaxRSSMB = 1024
		cfg.ConcurrentSessions = true
		cfg.MaxConcurrentSynth = 4
		cfg.SynthConcurrencyPerVVM = 4
	})
	ctx := context.Background()

	// Load VVM 0 and hold 4 active synthesis gates (4 * 95 = 380 MiB transient scratch).
	leases := make([]*Lease, 4)
	rels := make([]func(), 4)
	for i := range 4 {
		l, err := env.pool.Acquire(ctx, 0)
		if err != nil {
			t.Fatalf("Acquire VVM 0 #%d: %v", i, err)
		}
		leases[i] = l
		r, err := l.AcquireSynthGate(ctx)
		if err != nil {
			t.Fatalf("AcquireSynthGate #%d: %v", i, err)
		}
		rels[i] = r
	}

	// Total live RSS = 1200 MiB (> MaxRSSMB 1024), but steady RSS = 1200 - 380 = 820,
	// 820 + 90 = 910 <= 1024 -> bursting to a 2nd VVM MUST be allowed.
	env.reclaimer.rssMB.Store(1200)
	lBurst, err := env.pool.Acquire(ctx, 1)
	if err != nil {
		t.Fatalf("Acquire burst VVM 1 during 4-way active synth: %v", err)
	}
	lBurst.Release()
	if st := env.pool.Status(); st.LoadedSlots != 2 {
		t.Fatalf("LoadedSlots = %d, want 2 (burst allowed after scratch deduction)", st.LoadedSlots)
	}

	// Steady RSS still enforced: live RSS = 1350 -> effective = 970, 970 + 90 = 1060 > 1024 -> suppressed.
	env.reclaimer.rssMB.Store(1350)
	if env.pool.rssAllowsBurst() {
		t.Fatal("expected rssAllowsBurst() == false when effective steady RSS + headroom > MaxRSSMB")
	}

	// Release all active synth gates -> activeExecSynth == 0; live RSS = 1000 (1000+90 > 1024) must suppress burst.
	for i := range 4 {
		rels[i]()
		leases[i].Release()
	}
	env.reclaimer.rssMB.Store(1000)
	if env.pool.rssAllowsBurst() {
		t.Fatal("expected rssAllowsBurst() == false when activeExecSynth == 0 and rss + headroom > MaxRSSMB")
	}
}

func TestPoolLoadModelEnforcesShrinkAndRSSBurstCap(t *testing.T) {
	t.Run("shrink MaxSlots evicts down to new cap on next load", func(t *testing.T) {
		env := newTestPoolEnv(t, 5, func(cfg *Config) {
			cfg.BaseSlots = 1
			cfg.MaxSlots = 4
			cfg.MaxRSSMB = -1
			cfg.MinDwellTTL = 5 * time.Second
		})
		ctx := context.Background()

		for sid := range uint32(4) {
			l, err := env.pool.Acquire(ctx, sid)
			if err != nil {
				t.Fatalf("Acquire(%d): %v", sid, err)
			}
			l.Release()
			env.clk.Advance(time.Second)
		}
		if got := env.pool.Status().LoadedSlots; got != 4 {
			t.Fatalf("LoadedSlots before shrink = %d, want 4", got)
		}

		// Shrink MaxSlots from 4 -> 2, then load a 5th model.
		// Must evict 3 models so final LoadedSlots == 2 (not 4).
		if _, err := env.pool.UpdatePolicy(PolicyUpdate{MaxSlots: ptr(2)}); err != nil {
			t.Fatalf("UpdatePolicy shrink: %v", err)
		}
		env.clk.Advance(10 * time.Second)
		l4, err := env.pool.Acquire(ctx, 4)
		if err != nil {
			t.Fatalf("Acquire(4) after shrink: %v", err)
		}
		l4.Release()

		st := env.pool.Status()
		if st.LoadedSlots != 2 {
			t.Fatalf("LoadedSlots after shrink load = %d, want 2", st.LoadedSlots)
		}
		if st.CapacityEvictions != 3 {
			t.Fatalf("CapacityEvictions = %d, want 3", st.CapacityEvictions)
		}
	})

	t.Run("RSS above MaxRSSMB evicts burst slots down to BaseSlots", func(t *testing.T) {
		env := newTestPoolEnv(t, 4, func(cfg *Config) {
			cfg.BaseSlots = 1
			cfg.MaxSlots = 3
			cfg.MaxRSSMB = 500
			cfg.MinDwellTTL = 5 * time.Second
		})
		ctx := context.Background()
		env.reclaimer.rssMB.Store(200)

		for sid := range uint32(3) {
			l, err := env.pool.Acquire(ctx, sid)
			if err != nil {
				t.Fatalf("Acquire(%d): %v", sid, err)
			}
			l.Release()
			env.clk.Advance(time.Second)
		}
		if got := env.pool.Status().LoadedSlots; got != 3 {
			t.Fatalf("LoadedSlots before RSS pressure = %d, want 3", got)
		}

		// Simulate RSS exceeding MaxRSSMB so rssAllowsBurst() returns false.
		env.reclaimer.rssMB.Store(600)
		env.clk.Advance(10 * time.Second)
		l3, err := env.pool.Acquire(ctx, 3)
		if err != nil {
			t.Fatalf("Acquire(3) under RSS pressure: %v", err)
		}
		l3.Release()

		st := env.pool.Status()
		if st.LoadedSlots != 1 {
			t.Fatalf("LoadedSlots under RSS pressure = %d, want BaseSlots=1", st.LoadedSlots)
		}
		if st.CapacityEvictions != 3 {
			t.Fatalf("CapacityEvictions = %d, want 3", st.CapacityEvictions)
		}
	})
}

func TestPoolLoadPurgeOnEvictPolicy(t *testing.T) {
	env := newTestPoolEnv(t, 2, func(cfg *Config) {
		cfg.BaseSlots = 1
		cfg.MaxSlots = 1
		cfg.MinDwellTTL = -1
		cfg.PurgeOnEvict = ptr(false)
	})
	ctx := context.Background()

	l0, err := env.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()

	l1, err := env.pool.Acquire(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	l1.Release()

	if got := env.reclaimer.purgeAllocatorCalls.Load(); got != 0 {
		t.Fatalf("PurgeOnEvict=false: expected 0 PurgeAllocator calls across load+evict+load, got %d", got)
	}
}

func TestPoolPrewarmShrinkAvoidsPartialEviction(t *testing.T) {
	env := newTestPoolEnv(t, 5, func(cfg *Config) {
		cfg.BaseSlots = 1
		cfg.MaxSlots = 4
		cfg.MaxRSSMB = -1
		cfg.MinDwellTTL = 30 * time.Second
	})
	ctx := context.Background()

	// Load slot 0 early so it passes MinDwell, then slots 1..3 recently so they remain MinDwell-protected.
	l0, err := env.pool.Acquire(ctx, 0)
	if err != nil {
		t.Fatal(err)
	}
	l0.Release()
	env.clk.Advance(40 * time.Second)
	for _, sid := range []uint32{1, 2, 3} {
		l, err := env.pool.Acquire(ctx, sid)
		if err != nil {
			t.Fatal(err)
		}
		l.Release()
	}

	// Shrink MaxSlots 4 -> 2: loading a 5th model needs 3 evictions, but only 1 slot is past MinDwell.
	if _, err := env.pool.UpdatePolicy(PolicyUpdate{MaxSlots: ptr(2)}); err != nil {
		t.Fatal(err)
	}

	res, _, err := env.pool.Prewarm(ctx, []uint32{4}, true)
	if err != nil {
		t.Fatalf("Prewarm: %v", err)
	}
	if len(res) != 1 || res[0].Status != "skipped_pool_busy" {
		t.Fatalf("expected skipped_pool_busy, got %+v", res)
	}
	st := env.pool.Status()
	if st.LoadedSlots != 4 || st.CapacityEvictions != 0 {
		t.Fatalf("expected zero destructive evictions when Prewarm skips after shrink, got loaded=%d evictions=%d",
			st.LoadedSlots, st.CapacityEvictions)
	}
}
