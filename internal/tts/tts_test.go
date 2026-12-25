package tts

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/liry24/voicevox-go/internal/audio"
	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
)

func TestStreamPCMBufPoolBounds(t *testing.T) {
	// Oversized buffer is dropped instead of pooled.
	oversized := make([]byte, streamPCMBufMaxCap+1024)
	putStreamPCMBuf(&oversized)
	bp := getStreamPCMBuf(128)
	if cap(*bp) > streamPCMBufMaxCap {
		t.Fatalf("expected oversized buffer dropped from pool, got cap=%d", cap(*bp))
	}
	putStreamPCMBuf(bp)
}

const stubBytesPerFrame = 512 // 256 samples at 24 kHz 16-bit LE mono = 93.75 fps

func makeDeterministicFramesPCM(totalFrames int) []byte {
	samples := totalFrames * (stubBytesPerFrame / 2)
	pcm := make([]byte, samples*2)
	for i := 0; i < samples; i++ {
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16((i*31)&0x7fff))
	}
	return pcm
}

type streamCallRecord struct {
	firstChunkFrames int
	nextChunkFrames  int
	slices           int
}

type streamingStubEngine struct {
	mu             sync.Mutex
	idByPath       map[string]core.ModelID
	loaded         map[core.ModelID]bool
	framesPerCall  int
	streamErr      error
	renderPCMErr   error
	renderPCMCalls int
	synthesisCalls int
	synthWithCalls int
	calls          []streamCallRecord
	onSlice        func(callIdx int, sliceIdx int, ctx context.Context) error
}

var (
	_ core.Engine             = (*streamingStubEngine)(nil)
	_ core.BorrowedEngine     = (*streamingStubEngine)(nil)
	_ core.StreamingPCMEngine = (*streamingStubEngine)(nil)
)

func (e *streamingStubEngine) Version() string { return "0.17.1-liry.5" }

func (e *streamingStubEngine) LoadVoiceModel(path string) (core.ModelID, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	id, ok := e.idByPath[path]
	if !ok {
		return core.ModelID{}, fmt.Errorf("missing vvm %s", path)
	}
	e.loaded[id] = true
	return id, nil
}

func (e *streamingStubEngine) UnloadVoiceModel(id core.ModelID) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	delete(e.loaded, id)
	return nil
}

func (e *streamingStubEngine) IsLoadedVoiceModel(id core.ModelID) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.loaded[id]
}

func (e *streamingStubEngine) CreateAudioQuery(_ string, _ uint32) ([]byte, error) {
	return []byte(`{"accent_phrases":[],"speedScale":1.0,"pitchScale":0.0,"intonationScale":1.0,"volumeScale":1.0,"prePhonemeLength":0.1,"postPhonemeLength":0.1,"outputSamplingRate":24000,"outputStereo":false}`), nil
}

func (e *streamingStubEngine) Synthesis(_ []byte, _ uint32, _ bool) ([]byte, error) {
	e.mu.Lock()
	e.synthesisCalls++
	frames := e.framesPerCall
	e.mu.Unlock()
	return audio.EncodeWAV24kMono(makeDeterministicFramesPCM(frames)), nil
}

func (e *streamingStubEngine) SynthesisWith(q []byte, styleID uint32, upspeak bool, fn func(wav []byte) error) error {
	e.mu.Lock()
	e.synthWithCalls++
	e.mu.Unlock()
	wav, err := e.Synthesis(q, styleID, upspeak)
	if err != nil {
		return err
	}
	return fn(wav)
}

func (e *streamingStubEngine) TTS(text string, styleID uint32, upspeak bool) ([]byte, error) {
	q, err := e.CreateAudioQuery(text, styleID)
	if err != nil {
		return nil, err
	}
	return e.Synthesis(q, styleID, upspeak)
}

func (e *streamingStubEngine) RenderPCM(_ []byte, _ uint32, _ bool) ([]byte, error) {
	e.mu.Lock()
	if e.renderPCMErr != nil {
		err := e.renderPCMErr
		e.mu.Unlock()
		return nil, err
	}
	e.renderPCMCalls++
	frames := e.framesPerCall
	e.mu.Unlock()
	return makeDeterministicFramesPCM(frames), nil
}

func (e *streamingStubEngine) RenderPCMWith(q []byte, styleID uint32, upspeak bool, fn func(pcm []byte) error) error {
	pcm, err := e.RenderPCM(q, styleID, upspeak)
	if err != nil {
		return err
	}
	return fn(pcm)
}

func (e *streamingStubEngine) RenderPCMStreamWith(
	ctx context.Context,
	_ []byte,
	_ uint32,
	_ bool,
	firstChunkFrames int,
	nextChunkFrames int,
	fn func(pcm []byte, lastSlice bool) error,
) error {
	e.mu.Lock()
	if e.streamErr != nil {
		err := e.streamErr
		e.mu.Unlock()
		return err
	}
	callIdx := len(e.calls)
	e.calls = append(e.calls, streamCallRecord{
		firstChunkFrames: firstChunkFrames,
		nextChunkFrames:  nextChunkFrames,
	})
	e.renderPCMCalls++
	totalFrames := e.framesPerCall
	onSlice := e.onSlice
	e.mu.Unlock()

	if totalFrames == 0 {
		return fn(nil, true)
	}

	fullPCM := makeDeterministicFramesPCM(totalFrames)
	sliceIdx := 0
	for pos := 0; pos < totalFrames; {
		if err := ctx.Err(); err != nil {
			return err
		}
		if onSlice != nil {
			if err := onSlice(callIdx, sliceIdx, ctx); err != nil {
				return err
			}
		}
		if err := ctx.Err(); err != nil {
			return err
		}

		step := nextChunkFrames
		if pos == 0 && firstChunkFrames > 0 {
			step = firstChunkFrames
		}
		if step <= 0 {
			step = totalFrames - pos
		}
		end := pos + step
		if end > totalFrames {
			end = totalFrames
		}
		lastSlice := end >= totalFrames

		e.mu.Lock()
		e.calls[callIdx].slices++
		e.mu.Unlock()

		if err := fn(fullPCM[pos*stubBytesPerFrame:end*stubBytesPerFrame], lastSlice); err != nil {
			return err
		}
		pos = end
		sliceIdx++
	}
	return nil
}

func (e *streamingStubEngine) Close() error { return nil }

type stubReclaimer struct{}

func (*stubReclaimer) Purge() error                   { return nil }
func (*stubReclaimer) PurgeAllocator() error          { return nil }
func (*stubReclaimer) DropPageCache(string) error     { return nil }
func (*stubReclaimer) CurrentRSSMB() (float64, error) { return 42.0, nil }
func (*stubReclaimer) Allocator() string              { return "jemalloc" }

type stubOpusEncoder struct{ bitrate int }

func (e *stubOpusEncoder) EncodePCMToLengthPrefixed(pcm []byte) ([]byte, error) {
	return opus.EncodeLengthPrefixed(pcm, func([]int16) ([]byte, error) {
		return []byte{0x01, 0x02, byte(e.bitrate / 1000)}, nil
	})
}

func (e *stubOpusEncoder) EncodeFrameAppend(dst []byte, _ []int16) ([]byte, error) {
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], 3)
	dst = append(dst, lenBuf[:]...)
	return append(dst, 0x01, 0x02, byte(e.bitrate/1000)), nil
}

func (*stubOpusEncoder) Reset() error { return nil }
func (*stubOpusEncoder) Close() error { return nil }

func newTestService(t *testing.T, framesPerCall int, maxChunkRunes int) (*Service, *streamingStubEngine, *pool.Pool) {
	t.Helper()
	dir := t.TempDir()
	p0 := filepath.Join(dir, "0.vvm")
	if err := os.WriteFile(p0, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	id0, _ := core.ParseModelID("11111111-1111-1111-1111-111111111111")
	cat, err := catalog.ScanDir(dir, catalog.InspectorFunc(func(string) (core.ModelID, string, error) {
		return id0, `[{
			"name": "ずんだもん",
			"speaker_uuid": "u0",
			"version": "0.17.1",
			"styles": [
				{"name": "ノーマル", "id": 3, "type": "streaming_talk"},
				{"name": "レガシー", "id": 4, "type": "talk"}
			]
		}]`, nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	eng := &streamingStubEngine{
		idByPath:      map[string]core.ModelID{p0: id0},
		loaded:        make(map[core.ModelID]bool),
		framesPerCall: framesPerCall,
	}
	p := pool.New(cat, eng, &stubReclaimer{}, pool.DefaultConfig())
	t.Cleanup(func() { _ = p.Close() })

	svc := New(Config{
		Catalog:       cat,
		Pool:          p,
		Engine:        eng,
		MaxChunkRunes: maxChunkRunes,
		OpusFactory: func(bitrate int) (opus.Encoder, error) {
			return &stubOpusEncoder{bitrate: bitrate}, nil
		},
	})
	t.Cleanup(func() { _ = svc.Close() })
	return svc, eng, p
}

func assertSlotsIdle(t *testing.T, p *pool.Pool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		busy := false
		for _, s := range p.Status().Slots {
			if s.InFlight != 0 {
				busy = true
			}
		}
		if !busy {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, s := range p.Status().Slots {
		if s.InFlight != 0 {
			t.Fatalf("expected slot lease released, got in_flight=%d", s.InFlight)
		}
	}
}

func TestStreamOpusShortSingleClause(t *testing.T) {
	svc, eng, p := newTestService(t, 20, 100)
	req, err := svc.Validate(Request{
		Text:         "短い文です",
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
	})
	if err != nil {
		t.Fatal(err)
	}

	wantBytes, _, err := svc.SynthesizeBuffered(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}

	var (
		gotSingle bool
		startSeen bool
		gotBytes  []byte
	)
	committed, metrics, err := svc.StreamOpus(
		context.Background(),
		req,
		func(singleChunk bool, _ *Metrics) error {
			startSeen = true
			gotSingle = singleChunk
			return nil
		},
		func(b []byte) error {
			gotBytes = append(gotBytes, b...)
			return nil
		},
	)
	if err != nil || !committed || !startSeen {
		t.Fatalf("StreamOpus: committed=%v startSeen=%v err=%v", committed, startSeen, err)
	}
	if !gotSingle {
		t.Fatal("expected singleChunk=true for <= 38 frame single clause")
	}
	if !bytes.Equal(gotBytes, wantBytes) {
		t.Fatalf("stream vs buffered mismatch: got=%d want=%d", len(gotBytes), len(wantBytes))
	}
	if wantPCM := int64(20 * stubBytesPerFrame); metrics.PCMBytes.Load() != wantPCM {
		t.Fatalf("PCMBytes = %d, want %d", metrics.PCMBytes.Load(), wantPCM)
	}

	eng.mu.Lock()
	calls := append([]streamCallRecord(nil), eng.calls...)
	eng.mu.Unlock()
	if len(calls) != 1 || calls[0].firstChunkFrames != FirstStreamChunkFrames || calls[0].nextChunkFrames != NextStreamChunkFrames || calls[0].slices != 1 {
		t.Fatalf("unexpected stream calls: %+v", calls)
	}
	assertSlotsIdle(t, p)
}

func TestStreamOpusLongUnpunctuatedSingleClause(t *testing.T) {
	// 260 frames -> slices 38 + 188 + 34 from a single unpunctuated clause.
	svc, eng, p := newTestService(t, 260, 100)
	req, err := svc.Validate(Request{
		Text:         "句読点のないとても長い単一の文章テストです",
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(req.Chunks) != 1 {
		t.Fatalf("expected 1 chunk, got %d", len(req.Chunks))
	}

	wantBytes, _, err := svc.SynthesizeBuffered(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}

	slice1Started := make(chan struct{})
	var slice1Once sync.Once
	releaseSlice1 := make(chan struct{})
	eng.mu.Lock()
	eng.calls = nil
	eng.onSlice = func(callIdx, sliceIdx int, _ context.Context) error {
		if callIdx == 0 && sliceIdx == 1 {
			slice1Once.Do(func() { close(slice1Started) })
			<-releaseSlice1
		}
		return nil
	}
	eng.mu.Unlock()

	var (
		gotSingle   bool
		gotBytes    []byte
		chunkWrites int
		releaseOnce sync.Once
	)
	committed, _, err := svc.StreamOpus(
		context.Background(),
		req,
		func(singleChunk bool, _ *Metrics) error {
			gotSingle = singleChunk
			return nil
		},
		func(b []byte) error {
			chunkWrites++
			gotBytes = append(gotBytes, b...)
			if chunkWrites == 1 {
				// Slice 1 prefetch must already be running while slice 0 is delivered.
				select {
				case <-slice1Started:
				case <-time.After(2 * time.Second):
					return errors.New("slice 1 prefetch did not start before slice 0 flushed")
				}
				releaseOnce.Do(func() { close(releaseSlice1) })
			}
			return nil
		},
	)
	releaseOnce.Do(func() { close(releaseSlice1) })
	if err != nil || !committed {
		t.Fatalf("StreamOpus: committed=%v err=%v", committed, err)
	}
	if gotSingle {
		t.Fatal("expected singleChunk=false for multi-slice single unpunctuated clause")
	}
	if chunkWrites < 3 {
		t.Fatalf("expected multiple streamed chunk writes, got %d", chunkWrites)
	}
	if !bytes.Equal(gotBytes, wantBytes) {
		t.Fatalf("stream vs buffered byte mismatch: got=%d want=%d", len(gotBytes), len(wantBytes))
	}

	eng.mu.Lock()
	calls := append([]streamCallRecord(nil), eng.calls...)
	eng.mu.Unlock()
	if len(calls) != 1 || calls[0].firstChunkFrames != FirstStreamChunkFrames || calls[0].nextChunkFrames != NextStreamChunkFrames || calls[0].slices != 3 {
		t.Fatalf("unexpected calls: %+v", calls)
	}
	assertSlotsIdle(t, p)
}

func TestStreamOpusMultiChunkParamsAndMidClauseCancel(t *testing.T) {
	svc, eng, p := newTestService(t, 260, 10)
	req, err := svc.Validate(Request{
		Text:         "これはテスト文です。二番目の文です。",
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(req.Chunks) != 2 {
		t.Fatalf("expected 2 chunks, got %d", len(req.Chunks))
	}

	// 1. Chunk 0 uses (FirstStreamChunkFrames, NextStreamChunkFrames); chunk 1 uses (NextStreamChunkFrames, NextStreamChunkFrames).
	committed, _, err := svc.StreamOpus(
		context.Background(),
		req,
		func(bool, *Metrics) error { return nil },
		func([]byte) error { return nil },
	)
	if err != nil || !committed {
		t.Fatalf("StreamOpus multi-chunk: committed=%v err=%v", committed, err)
	}
	eng.mu.Lock()
	calls := append([]streamCallRecord(nil), eng.calls...)
	eng.mu.Unlock()
	if len(calls) != 2 {
		t.Fatalf("expected 2 calls, got %+v", calls)
	}
	if calls[0].firstChunkFrames != FirstStreamChunkFrames || calls[0].nextChunkFrames != NextStreamChunkFrames || calls[0].slices != 3 {
		t.Fatalf("chunk 0 unexpected: %+v", calls[0])
	}
	if calls[1].firstChunkFrames != NextStreamChunkFrames || calls[1].nextChunkFrames != NextStreamChunkFrames || calls[1].slices != 2 {
		t.Fatalf("chunk 1 unexpected: %+v", calls[1])
	}

	// 2. Canceling during slice 1 of chunk 0 cancels RenderPCMStreamWith ctx and stops subsequent slices/chunks.
	slice1Entered := make(chan struct{})
	var slice1Once sync.Once
	var sawCanceled atomic.Bool
	eng.mu.Lock()
	eng.calls = nil
	eng.onSlice = func(callIdx, sliceIdx int, ctx context.Context) error {
		if callIdx == 0 && sliceIdx == 1 {
			slice1Once.Do(func() { close(slice1Entered) })
			<-ctx.Done()
			sawCanceled.Store(true)
			return ctx.Err()
		}
		return nil
	}
	eng.mu.Unlock()

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, _, sErr := svc.StreamOpus(
			ctx,
			req,
			func(bool, *Metrics) error { return nil },
			func([]byte) error { return nil },
		)
		done <- sErr
	}()

	<-slice1Entered
	cancel()
	if sErr := <-done; !errors.Is(sErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", sErr)
	}
	if !sawCanceled.Load() {
		t.Fatal("expected RenderPCMStreamWith context to be canceled")
	}
	assertSlotsIdle(t, p)

	eng.mu.Lock()
	cancelCalls := append([]streamCallRecord(nil), eng.calls...)
	eng.mu.Unlock()
	if len(cancelCalls) != 1 || cancelCalls[0].slices != 1 {
		t.Fatalf("expected only chunk 0 slice 0 emitted before cancel, got %+v", cancelCalls)
	}
}

func TestStreamOpusSliceErrorAndFallbackAndWAVDirectRenderPCM(t *testing.T) {
	svc, eng, p := newTestService(t, 260, 100)

	// 1. Mid-clause slice 1 error reports committed=true, err!=nil and releases slot lease.
	eng.mu.Lock()
	eng.onSlice = func(callIdx, sliceIdx int, _ context.Context) error {
		if callIdx == 0 && sliceIdx == 1 {
			return errors.New("boom slice 1")
		}
		return nil
	}
	eng.mu.Unlock()

	req, err := svc.Validate(Request{
		Text:         "句読点のない長い文です",
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
	})
	if err != nil {
		t.Fatal(err)
	}
	committed, _, err := svc.StreamOpus(
		context.Background(),
		req,
		func(bool, *Metrics) error { return nil },
		func([]byte) error { return nil },
	)
	if !committed || err == nil {
		t.Fatalf("expected committed=true and error on mid-clause failure, got committed=%v err=%v", committed, err)
	}
	assertSlotsIdle(t, p)

	// 2. StreamingTalkDomain unsupported (ErrStyleNotFound before emitting) falls back to SynthesisWith.
	eng.mu.Lock()
	eng.onSlice = nil
	eng.streamErr = core.ErrStyleNotFound
	eng.renderPCMErr = core.ErrStyleNotFound
	eng.synthWithCalls = 0
	eng.renderPCMCalls = 0
	eng.synthesisCalls = 0
	eng.mu.Unlock()

	var (
		gotSingle bool
		fbBytes   []byte
	)
	committed, _, err = svc.StreamOpus(
		context.Background(),
		req,
		func(singleChunk bool, _ *Metrics) error {
			gotSingle = singleChunk
			return nil
		},
		func(b []byte) error {
			fbBytes = append(fbBytes, b...)
			return nil
		},
	)
	if err != nil || !committed || !gotSingle || len(fbBytes) == 0 {
		t.Fatalf("StreamOpus fallback: committed=%v single=%v len=%d err=%v", committed, gotSingle, len(fbBytes), err)
	}
	eng.mu.Lock()
	fbSynthWith := eng.synthWithCalls
	eng.mu.Unlock()
	if fbSynthWith != 1 {
		t.Fatalf("expected 1 SynthesisWith fallback call in StreamOpus, got %d", fbSynthWith)
	}

	// Buffered FormatWAV and FormatLengthPrefixedOpus also fall back cleanly.
	wavReq, _ := svc.Validate(Request{Text: "テスト", StyleID: 3, SpeedScale: 1.0, OutputFormat: FormatWAV})
	fbWAV, _, err := svc.SynthesizeBuffered(context.Background(), wavReq)
	if err != nil {
		t.Fatalf("SynthesizeBuffered WAV fallback failed: %v", err)
	}
	fbOpus, _, err := svc.SynthesizeBuffered(context.Background(), req)
	if err != nil || len(fbOpus) == 0 {
		t.Fatalf("SynthesizeBuffered Opus fallback failed: len=%d err=%v", len(fbOpus), err)
	}

	// 3. Direct RenderPCM on FormatWAV matches Synthesis WAV byte-for-byte.
	eng.mu.Lock()
	eng.streamErr = nil
	eng.renderPCMErr = nil
	eng.renderPCMCalls = 0
	eng.synthesisCalls = 0
	eng.mu.Unlock()

	wavStreamTalk, _, err := svc.SynthesizeBuffered(context.Background(), wavReq)
	if err != nil {
		t.Fatal(err)
	}
	talkReq, _ := svc.Validate(Request{Text: "テスト", StyleID: 4, SpeedScale: 1.0, OutputFormat: FormatWAV})
	wavTalk, _, err := svc.SynthesizeBuffered(context.Background(), talkReq)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(wavStreamTalk, wavTalk) || !bytes.Equal(wavStreamTalk, fbWAV) {
		t.Fatalf("WAV byte mismatch: render=%d syn=%d fallback=%d", len(wavStreamTalk), len(wavTalk), len(fbWAV))
	}
	eng.mu.Lock()
	rc, sc := eng.renderPCMCalls, eng.synthesisCalls
	eng.mu.Unlock()
	if rc != 1 || sc != 1 {
		t.Fatalf("expected renderPCMCalls=1 synthesisCalls=1 for streaming_talk+talk WAV, got render=%d syn=%d", rc, sc)
	}
}

func TestValidateSplitsMultiSentenceEarlyOnlyForStreamingOpus(t *testing.T) {
	svc, _, _ := newTestService(t, 40, 95)
	text := "本日は晴天なり。音声合成のメモリ使用量と推論品質を確認するために、少し長めの日本語テキストを読み上げています。"

	buffered, err := svc.Validate(Request{
		Text:         text,
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
		Stream:       false,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(buffered.Chunks) != 1 {
		t.Fatalf("buffered Opus expected 1 chunk under 95 runes, got %d: %q", len(buffered.Chunks), buffered.Chunks)
	}

	wavReq, err := svc.Validate(Request{
		Text:         text,
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatWAV,
		Stream:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(wavReq.Chunks) != 1 {
		t.Fatalf("WAV expected 1 chunk under 95 runes even if Stream=true, got %d: %q", len(wavReq.Chunks), wavReq.Chunks)
	}

	streamed, err := svc.Validate(Request{
		Text:         text,
		StyleID:      3,
		SpeedScale:   1.0,
		OutputFormat: FormatLengthPrefixedOpus,
		Stream:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(streamed.Chunks) != 2 || streamed.Chunks[0] != "本日は晴天なり。" {
		t.Fatalf("streaming Opus expected early sentence split, got %q", streamed.Chunks)
	}
}
