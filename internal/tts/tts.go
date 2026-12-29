package tts

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/liry24/voicevox-go/internal/audio"
	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/chunker"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
)

const (
	// DefaultMaxTextRunes caps total input text runes accepted by /v1/tts.
	DefaultMaxTextRunes = 1000

	// FirstStreamChunkFrames is the frame budget (45 frames = 480 ms = exact 24 Opus frames)
	// for the very first slice of a streaming /v1/tts response.
	FirstStreamChunkFrames = 45

	// SecondStreamChunkFrames is the frame budget (78 frames; 45+78=123f = 65 Opus frames)
	// for the second slice so Slice 1 finishes well inside Slice 0's 480 ms playback window
	// and avoids any 1-frame cliff with legacy 65-frame prebuffer clients.
	SecondStreamChunkFrames = 78

	// ThirdStreamChunkFrames ramps up smoothly (150 frames = 1.60 s = exact 80 Opus frames)
	// before settling at steady-state slices.
	ThirdStreamChunkFrames = 150

	// NextStreamChunkFrames is the steady-state frame budget (195 frames = 2.08 s = exact 104 Opus frames),
	// bounding vocoder overlap overhead and peak RAM within decode_chunk_frames (250).
	NextStreamChunkFrames = 195

	// DefaultStreamTailAbsorbFrames absorbs tiny trailing slices (<= 2*MARGIN = 28 frames)
	// into the current slice to eliminate redundant vocoder invocations.
	DefaultStreamTailAbsorbFrames = 28

	// InterSentencePauseLength is the post-phoneme silence duration (in seconds at 1.0x speed,
	// scaled automatically by voicevox_core using speedScale) preserved on non-final
	// sentence/paragraph-boundary streaming chunks so early sentence splitting neither erases
	// natural inter-sentence pauses nor splices vocoder waveforms with 0 ms separation.
	InterSentencePauseLength = 0.28

	// FormatLengthPrefixedOpus returns buffered 4-byte LE length-prefixed Opus frames.
	FormatLengthPrefixedOpus = "length_prefixed_opus"
	// FormatWAV returns a 24 kHz 16-bit LE mono RIFF/WAVE payload.
	FormatWAV = "wav"
)

var (
	// ErrClientWrite marks errors returned by streaming consumer write callbacks (no abort panic).
	ErrClientWrite = errors.New("client stream write failed")
)

// ValidationError represents invalid caller-supplied synthesis parameters (HTTP 400).
type ValidationError struct {
	Msg string
}

func (e *ValidationError) Error() string { return e.Msg }

// DecodeError represents unexpected synthesized audio format or WAV decode failures (HTTP 500).
type DecodeError struct {
	Msg string
}

func (e *DecodeError) Error() string { return e.Msg }

// OpusEncodeError represents failures acquiring or driving an Opus encoder (HTTP 500).
type OpusEncodeError struct {
	Err error
}

func (e *OpusEncodeError) Error() string { return e.Err.Error() }
func (e *OpusEncodeError) Unwrap() error { return e.Err }

// Metrics tracks per-request synthesis latency and audio duration counters.
type Metrics struct {
	LoadMs             int64
	SlotHit            bool
	ModelID            string
	QueryNs            atomic.Int64
	SynthNs            atomic.Int64
	OpusNs             atomic.Int64
	PCMBytes           atomic.Int64
	FirstSliceSynthNs  atomic.Int64
	FirstSliceSynthSet atomic.Bool
}

// AudioMs returns the synthesized audio duration in milliseconds (24 kHz mono 16-bit = 48 B/ms).
func (m *Metrics) AudioMs() int64 {
	return (m.PCMBytes.Load() * 1000) / int64(core.NativeSamplingRate*2)
}

// Request describes a validated or raw /v1/tts synthesis request.
type Request struct {
	Text              string
	StyleID           uint32
	SpeedScale        float64
	PitchScale        float64
	IntonationScale   float64
	VolumeScale       float64
	PrePhonemeLength  float64
	PostPhonemeLength float64
	OutputFormat      string
	OpusBitrate       int
	Stream            bool
	Chunks            []string
	ChunkSentenceEnds []bool
}

type streamTuning struct {
	sliceSchedule        []int
	tailAbsorb           int
	streamMinChunkRunes  int
	streamMaxMergedRunes int
}

func loadStreamTuningFromEnv() streamTuning {
	t := streamTuning{
		sliceSchedule:        []int{FirstStreamChunkFrames, SecondStreamChunkFrames, ThirdStreamChunkFrames, NextStreamChunkFrames},
		tailAbsorb:           DefaultStreamTailAbsorbFrames,
		streamMinChunkRunes:  chunker.DefaultMinStreamChunkRunes,
		streamMaxMergedRunes: chunker.DefaultMaxMergedStreamChunkRunes,
	}
	if raw := strings.TrimSpace(os.Getenv("VV_STREAM_SLICE_FRAMES")); raw != "" {
		var sched []int
		for _, part := range strings.Split(raw, ",") {
			if n, err := strconv.Atoi(strings.TrimSpace(part)); err == nil && n > 0 {
				sched = append(sched, n)
			}
		}
		if len(sched) > 0 {
			t.sliceSchedule = sched
		}
	}
	if raw := strings.TrimSpace(os.Getenv("VV_STREAM_TAIL_ABSORB")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 0 {
			t.tailAbsorb = n
		}
	}
	if raw := strings.TrimSpace(os.Getenv("VV_STREAM_MIN_CHUNK_RUNES")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			t.streamMinChunkRunes = n
		}
	}
	if raw := strings.TrimSpace(os.Getenv("VV_STREAM_MAX_MERGED_RUNES")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			t.streamMaxMergedRunes = n
		}
	}
	return t
}

// Service orchestrates chunked VOICEVOX synthesis, AudioQuery patching, single-copy WAV
// assembly, pooled Opus encoding, and depth-1 prefetch streaming without HTTP dependencies.
type Service struct {
	catalog       *catalog.Catalog
	pool          *pool.Pool
	engine        core.Engine
	opusPool      *opus.Pool
	maxChunkRunes int
	maxTextRunes  int
	tuning        streamTuning
}

// Config configures a Service.
type Config struct {
	Catalog       *catalog.Catalog
	Pool          *pool.Pool
	Engine        core.Engine
	OpusFactory   opus.Factory
	MaxChunkRunes int
	MaxTextRunes  int
}

// New constructs a Service owning a bounded Opus encoder pool.
func New(cfg Config) *Service {
	opusFactory := cfg.OpusFactory
	if opusFactory == nil {
		opusFactory = opus.NewEncoder
	}
	maxChunkRunes := cfg.MaxChunkRunes
	if maxChunkRunes <= 0 {
		maxChunkRunes = chunker.DefaultMaxRunes
	}
	maxTextRunes := cfg.MaxTextRunes
	if maxTextRunes <= 0 {
		maxTextRunes = DefaultMaxTextRunes
	}
	return &Service{
		catalog:       cfg.Catalog,
		pool:          cfg.Pool,
		engine:        cfg.Engine,
		opusPool:      opus.NewPool(opusFactory, opus.DefaultPoolPerBitrate),
		maxChunkRunes: maxChunkRunes,
		maxTextRunes:  maxTextRunes,
		tuning:        loadStreamTuningFromEnv(),
	}
}

// Close releases pooled Opus encoders.
func (s *Service) Close() error {
	if s.opusPool != nil {
		return s.opusPool.Close()
	}
	return nil
}

// Validate checks text limits, validates format, splits chunks, and validates Opus bitrate and synthesis scales.
func (s *Service) Validate(req Request) (Request, error) {
	if utf8.RuneCountInString(req.Text) > s.maxTextRunes {
		return Request{}, &ValidationError{Msg: fmt.Sprintf("text exceeds maximum length of %d runes", s.maxTextRunes)}
	}

	if req.OutputFormat == "" {
		req.OutputFormat = FormatLengthPrefixedOpus
	}
	if req.OutputFormat != FormatLengthPrefixedOpus && req.OutputFormat != FormatWAV {
		return Request{}, &ValidationError{Msg: fmt.Sprintf("unsupported output_format %q (expected length_prefixed_opus or wav)", req.OutputFormat)}
	}

	var (
		chunks            []string
		chunkSentenceEnds []bool
	)
	var splitChunks []chunker.StreamChunk
	if req.Stream && req.OutputFormat == FormatLengthPrefixedOpus {
		splitChunks = chunker.SplitForStreamingChunksWithLimits(
			req.Text,
			s.maxChunkRunes,
			s.tuning.streamMinChunkRunes,
			s.tuning.streamMaxMergedRunes,
		)
	} else {
		splitChunks = chunker.SplitChunks(req.Text, s.maxChunkRunes)
	}
	if len(splitChunks) > 0 {
		chunks = make([]string, len(splitChunks))
		chunkSentenceEnds = make([]bool, len(splitChunks))
		for i, sc := range splitChunks {
			chunks[i] = sc.Text
			chunkSentenceEnds[i] = sc.SentenceEnd
		}
	}
	if len(chunks) == 0 {
		return Request{}, &ValidationError{Msg: "text must not be empty"}
	}
	req.Chunks = chunks
	req.ChunkSentenceEnds = chunkSentenceEnds

	bitrate, err := opus.ValidateBitrate(req.OpusBitrate)
	if err != nil {
		return Request{}, &ValidationError{Msg: err.Error()}
	}
	req.OpusBitrate = bitrate

	if err := validateScales(req.SpeedScale, req.PitchScale, req.IntonationScale, req.VolumeScale, req.PrePhonemeLength, req.PostPhonemeLength); err != nil {
		return Request{}, &ValidationError{Msg: err.Error()}
	}
	return req, nil
}

func validateScales(speed, pitch, intonation, volume, pre, post float64) error {
	for _, val := range []float64{speed, pitch, intonation, volume, pre, post} {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return errors.New("numeric synthesis parameters must be finite")
		}
	}
	if speed <= 0 {
		return errors.New("speed_scale must be > 0")
	}
	if volume < 0 {
		return errors.New("volume_scale must be >= 0")
	}
	if pre < 0 {
		return errors.New("pre_phoneme_length must be >= 0")
	}
	if post < 0 {
		return errors.New("post_phoneme_length must be >= 0")
	}
	return nil
}

type chunkSynthFn func(ctx context.Context, i int, chunk string, fn func(pcm []byte) error) error
type chunkStreamSynthFn func(ctx context.Context, i int, chunk string, fn func(pcm []byte, lastSlice bool) error) error
type chunkQueryFn func(ctx context.Context, i int, chunk string) ([]byte, error)

func (s *Service) prepareSynthesis(ctx context.Context, req Request) (*pool.Lease, *Metrics, bool, chunkQueryFn, error) {
	loadStart := time.Now()
	lease, err := s.pool.Acquire(ctx, req.StyleID)
	loadMs := time.Since(loadStart).Milliseconds()
	if err != nil {
		return nil, nil, false, nil, err
	}
	metrics := &Metrics{
		LoadMs:  loadMs,
		SlotHit: lease.Hit,
		ModelID: lease.ModelID.String(),
	}

	useRenderPCM := s.catalog.StyleType(req.StyleID) == "streaming_talk"
	zero := 0.0
	interSentencePause := InterSentencePauseLength
	speed, pitch, intonation, volume := req.SpeedScale, req.PitchScale, req.IntonationScale, req.VolumeScale
	prePhoneme, postPhoneme := req.PrePhonemeLength, req.PostPhonemeLength
	chunks := req.Chunks
	chunkSentenceEnds := req.ChunkSentenceEnds
	styleID := req.StyleID

	buildChunkQuery := func(cctx context.Context, i int, chunk string) ([]byte, error) {
		if err := cctx.Err(); err != nil {
			return nil, err
		}
		qStart := time.Now()
		queryJSON, err := s.engine.CreateAudioQuery(chunk, styleID)
		if err != nil {
			metrics.QueryNs.Add(time.Since(qStart).Nanoseconds())
			return nil, err
		}

		chunkPre := &zero
		if i == 0 {
			chunkPre = &prePhoneme
		}
		chunkPost := &zero
		if i == len(chunks)-1 {
			chunkPost = &postPhoneme
		} else if i < len(chunkSentenceEnds) && chunkSentenceEnds[i] {
			chunkPost = &interSentencePause
		}

		patched, err := core.ApplyAudioQueryOverrides(queryJSON, core.AudioQueryOverrides{
			SpeedScale:        &speed,
			PitchScale:        &pitch,
			IntonationScale:   &intonation,
			VolumeScale:       &volume,
			PrePhonemeLength:  chunkPre,
			PostPhonemeLength: chunkPost,
		})
		metrics.QueryNs.Add(time.Since(qStart).Nanoseconds())
		if err != nil {
			return nil, fmt.Errorf("patch audio_query: %w", err)
		}

		if err := cctx.Err(); err != nil {
			return nil, err
		}
		return patched, nil
	}

	return lease, metrics, useRenderPCM, buildChunkQuery, nil
}

func (s *Service) acquireAndPrepare(ctx context.Context, req Request) (*pool.Lease, *Metrics, chunkSynthFn, error) {
	lease, metrics, useRenderPCM, buildChunkQuery, err := s.prepareSynthesis(ctx, req)
	if err != nil {
		return nil, nil, nil, err
	}
	styleID := req.StyleID

	synthChunkWith := func(cctx context.Context, i int, chunk string, fn func(pcm []byte) error) error {
		patched, err := buildChunkQuery(cctx, i, chunk)
		if err != nil {
			return err
		}

		validateAndCall := func(pcm []byte) error {
			if len(pcm)%2 != 0 {
				return &DecodeError{Msg: fmt.Sprintf("unexpected odd PCM byte length: %d", len(pcm))}
			}
			metrics.PCMBytes.Add(int64(len(pcm)))
			return fn(pcm)
		}
		sStart := time.Now()
		if useRenderPCM {
			err = s.renderPCMWith(cctx, patched, styleID, validateAndCall)
			if errors.Is(err, core.ErrStyleNotFound) {
				// Defensive fallback to Synthesis if a model lacks StreamingTalkDomain at runtime.
				err = s.synthesizePCMWith(patched, styleID, validateAndCall)
			}
			metrics.SynthNs.Add(time.Since(sStart).Nanoseconds())
			return err
		}
		err = s.synthesizePCMWith(patched, styleID, validateAndCall)
		metrics.SynthNs.Add(time.Since(sStart).Nanoseconds())
		return err
	}

	return lease, metrics, synthChunkWith, nil
}

func (s *Service) acquireAndPrepareStream(ctx context.Context, req Request) (*pool.Lease, *Metrics, chunkStreamSynthFn, error) {
	lease, metrics, useRenderPCM, buildChunkQuery, err := s.prepareSynthesis(ctx, req)
	if err != nil {
		return nil, nil, nil, err
	}
	styleID := req.StyleID

	synthChunkStreamWith := func(cctx context.Context, i int, chunk string, fn func(pcm []byte, lastSlice bool) error) error {
		patched, err := buildChunkQuery(cctx, i, chunk)
		if err != nil {
			return err
		}

		var sched []int
		if i == 0 {
			sched = slices.Clone(s.tuning.sliceSchedule)
		} else {
			lastStep := s.tuning.sliceSchedule[len(s.tuning.sliceSchedule)-1]
			sched = []int{lastStep}
		}
		tailAbsorb := s.tuning.tailAbsorb

		sStart := time.Now()
		emitted := false
		validateAndCall := func(pcm []byte, lastSlice bool) error {
			sliceDur := time.Since(sStart).Nanoseconds()
			metrics.SynthNs.Add(sliceDur)
			if i == 0 && !emitted {
				metrics.FirstSliceSynthNs.Store(sliceDur)
				metrics.FirstSliceSynthSet.Store(true)
			}
			emitted = true
			if len(pcm)%2 != 0 {
				return &DecodeError{Msg: fmt.Sprintf("unexpected odd PCM byte length: %d", len(pcm))}
			}
			metrics.PCMBytes.Add(int64(len(pcm)))
			cbErr := fn(pcm, lastSlice)
			sStart = time.Now()
			return cbErr
		}

		if useRenderPCM {
			err = s.renderPCMStreamScheduledWith(cctx, patched, styleID, sched, tailAbsorb, validateAndCall)
			if !emitted && errors.Is(err, core.ErrStyleNotFound) {
				// Defensive fallback to Synthesis if a model lacks StreamingTalkDomain at runtime.
				metrics.SynthNs.Add(time.Since(sStart).Nanoseconds())
				sStart = time.Now()
				err = s.synthesizePCMWith(patched, styleID, func(pcm []byte) error {
					return validateAndCall(pcm, true)
				})
			}
		} else {
			err = s.synthesizePCMWith(patched, styleID, func(pcm []byte) error {
				return validateAndCall(pcm, true)
			})
		}
		if !emitted || err != nil {
			metrics.SynthNs.Add(time.Since(sStart).Nanoseconds())
		}
		return err
	}

	return lease, metrics, synthChunkStreamWith, nil
}

// SynthesizeBuffered synthesizes all chunks into a single WAV (single-copy with 44-byte header
// prefix) or length-prefixed Opus payload, releasing the VVM slot lease before returning.
func (s *Service) SynthesizeBuffered(ctx context.Context, req Request) ([]byte, *Metrics, error) {
	releaseGlobal, err := s.pool.AcquireSynthSlot(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer releaseGlobal()

	lease, metrics, synthChunkWith, err := s.acquireAndPrepare(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	defer lease.Release()

	releaseGate, err := lease.AcquireSynthGate(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer releaseGate()

	if req.OutputFormat == FormatWAV {
		wavOut := make([]byte, audio.WAVHeaderSize)
		for i, chunk := range req.Chunks {
			if err := synthChunkWith(ctx, i, chunk, func(pcm []byte) error {
				wavOut = append(wavOut, pcm...)
				return nil
			}); err != nil {
				return nil, nil, err
			}
		}
		releaseGate()
		lease.Release()
		releaseGlobal()
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		audio.WriteWAV24kMonoHeader(wavOut[:audio.WAVHeaderSize], uint32(len(wavOut)-audio.WAVHeaderSize))
		return wavOut, metrics, nil
	}

	var (
		enc        opus.Encoder
		se         *opus.StreamEncoder
		opusStream []byte
	)
	defer func() {
		if enc != nil {
			s.opusPool.Release(req.OpusBitrate, enc)
		}
	}()

	for i, chunk := range req.Chunks {
		if err := synthChunkWith(ctx, i, chunk, func(pcm []byte) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if enc == nil {
				var acqErr error
				enc, acqErr = s.opusPool.Acquire(req.OpusBitrate)
				if acqErr != nil {
					return &OpusEncodeError{Err: fmt.Errorf("create opus encoder: %w", acqErr)}
				}
				se = opus.NewStreamEncoder(enc)
			}
			var encErr error
			oStart := time.Now()
			opusStream, encErr = se.WritePCM(pcm, opusStream)
			metrics.OpusNs.Add(time.Since(oStart).Nanoseconds())
			return encErr
		}); err != nil {
			return nil, nil, err
		}
	}

	// Release the per-VVM gate, VVM slot lease, and global synthesis permit before flushing the final Opus frame.
	releaseGate()
	lease.Release()
	releaseGlobal()
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	if se != nil {
		oStart := time.Now()
		opusStream, err = se.Flush(opusStream)
		metrics.OpusNs.Add(time.Since(oStart).Nanoseconds())
		if err != nil {
			return nil, nil, &OpusEncodeError{Err: fmt.Errorf("encode opus stream: %w", err)}
		}
	}
	return opusStream, metrics, nil
}

type chunkResult struct {
	buf   *[]byte
	err   error
	final bool
}

func (r chunkResult) pcmBytes() []byte {
	if r.buf == nil {
		return nil
	}
	return *r.buf
}

// StreamOpus runs depth-1 prefetched synthesis and Opus encoding with adaptive intra-clause slicing.
// Slice 0 is synthesized and encoded BEFORE onStart is invoked so callers can still emit
// HTTP error responses pre-commit. Once onStart returns nil, committed is true and any
// subsequent non-ErrClientWrite error signals a post-commit producer/encoder failure.
func (s *Service) StreamOpus(
	ctx context.Context,
	req Request,
	onStart func(singleChunk bool, metrics *Metrics) error,
	onChunk func(opusBytes []byte) error,
) (committed bool, metrics *Metrics, err error) {
	releaseGlobal, err := s.pool.AcquireSynthSlot(ctx)
	if err != nil {
		return false, nil, err
	}

	lease, metrics, synthChunkStreamWith, err := s.acquireAndPrepareStream(ctx, req)
	if err != nil {
		releaseGlobal()
		return false, nil, err
	}

	pipeCtx, pipeCancel := context.WithCancel(ctx)
	ch := make(chan chunkResult, 1)
	done := make(chan struct{})

	// Depth-1 prefetch producer overlaps synthesis of slice k+1 with Opus encode/write of slice k.
	go func() {
		defer close(done)
		defer close(ch)
		defer releaseGlobal()
		defer lease.Release()
		releaseGate, gateErr := lease.AcquireSynthGate(pipeCtx)
		if gateErr != nil {
			if pipeCtx.Err() == nil {
				select {
				case ch <- chunkResult{err: gateErr}:
				case <-pipeCtx.Done():
				}
			}
			return
		}
		defer releaseGate()
		for i, chunk := range req.Chunks {
			isLastChunk := i == len(req.Chunks)-1
			synthErr := synthChunkStreamWith(pipeCtx, i, chunk, func(pcm []byte, lastSlice bool) error {
				var owned *[]byte
				if len(pcm) > 0 {
					owned = getStreamPCMBuf(len(pcm))
					copy(*owned, pcm)
				}
				select {
				case ch <- chunkResult{buf: owned, final: isLastChunk && lastSlice}:
					return nil
				case <-pipeCtx.Done():
					putStreamPCMBuf(owned)
					return pipeCtx.Err()
				}
			})
			if synthErr != nil {
				if pipeCtx.Err() != nil {
					return
				}
				select {
				case ch <- chunkResult{err: synthErr}:
				case <-pipeCtx.Done():
				}
				return
			}
		}
	}()
	// Single defer guarantees producer cancellation, wait, and pooled buffer draining on every exit path.
	defer func() {
		pipeCancel()
		<-done
		for rem := range ch {
			putStreamPCMBuf(rem.buf)
		}
	}()

	first, ok := <-ch
	if !ok {
		return false, metrics, ctx.Err()
	}
	if first.err != nil {
		putStreamPCMBuf(first.buf)
		return false, metrics, first.err
	}

	singleChunk := first.final

	enc, err := s.opusPool.Acquire(req.OpusBitrate)
	if err != nil {
		putStreamPCMBuf(first.buf)
		return false, metrics, &OpusEncodeError{Err: fmt.Errorf("create opus encoder: %w", err)}
	}
	defer s.opusPool.Release(req.OpusBitrate, enc)

	se := opus.NewStreamEncoder(enc)
	firstPCM := first.pcmBytes()
	oStart := time.Now()
	outBuf, err := se.WritePCM(firstPCM, make([]byte, 0, max(256, len(firstPCM)/8)))
	if err == nil && singleChunk {
		outBuf, err = se.Flush(outBuf)
	}
	metrics.OpusNs.Add(time.Since(oStart).Nanoseconds())
	putStreamPCMBuf(first.buf)
	first.buf = nil
	if err != nil {
		return false, metrics, &OpusEncodeError{Err: fmt.Errorf("encode opus stream: %w", err)}
	}

	if err := onStart(singleChunk, metrics); err != nil {
		return false, metrics, err
	}
	committed = true

	if len(outBuf) > 0 {
		if err := onChunk(outBuf); err != nil {
			return true, metrics, fmt.Errorf("%w: %w", ErrClientWrite, err)
		}
	}

	for res := range ch {
		if res.err != nil {
			putStreamPCMBuf(res.buf)
			if ctx.Err() != nil {
				return true, metrics, ctx.Err()
			}
			return true, metrics, fmt.Errorf("stream chunk failed: %w", res.err)
		}
		oStart = time.Now()
		outBuf, err = se.WritePCM(res.pcmBytes(), outBuf[:0])
		metrics.OpusNs.Add(time.Since(oStart).Nanoseconds())
		putStreamPCMBuf(res.buf)
		if err != nil {
			return true, metrics, fmt.Errorf("stream opus encode failed: %w", err)
		}
		if len(outBuf) > 0 {
			if err := onChunk(outBuf); err != nil {
				return true, metrics, fmt.Errorf("%w: %w", ErrClientWrite, err)
			}
		}
	}

	if err := ctx.Err(); err != nil {
		return true, metrics, err
	}
	if !singleChunk {
		oStart = time.Now()
		outBuf, err = se.Flush(outBuf[:0])
		metrics.OpusNs.Add(time.Since(oStart).Nanoseconds())
		if err != nil {
			return true, metrics, fmt.Errorf("stream opus flush failed: %w", err)
		}
		if len(outBuf) > 0 {
			if err := onChunk(outBuf); err != nil {
				return true, metrics, fmt.Errorf("%w: %w", ErrClientWrite, err)
			}
		}
	}
	return true, metrics, nil
}

func (s *Service) renderPCMStreamScheduledWith(
	ctx context.Context,
	patched []byte,
	styleID uint32,
	schedule []int,
	tailAbsorb int,
	fn func(pcm []byte, lastSlice bool) error,
) error {
	if sse, ok := s.engine.(core.ScheduledStreamingPCMEngine); ok {
		return sse.RenderPCMStreamScheduledWith(ctx, patched, styleID, true, schedule, tailAbsorb, fn)
	}
	first := 0
	next := 0
	if len(schedule) > 0 {
		first = schedule[0]
		next = schedule[len(schedule)-1]
	}
	if se, ok := s.engine.(core.StreamingPCMEngine); ok {
		return se.RenderPCMStreamWith(ctx, patched, styleID, true, first, next, fn)
	}
	return s.renderPCMWith(ctx, patched, styleID, func(pcm []byte) error {
		return fn(pcm, true)
	})
}

func (s *Service) renderPCMWith(ctx context.Context, patched []byte, styleID uint32, fn func(pcm []byte) error) error {
	if be, ok := s.engine.(core.BorrowedEngine); ok {
		return be.RenderPCMWith(ctx, patched, styleID, true, fn)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	pcm, err := s.engine.RenderPCM(patched, styleID, true)
	if err != nil {
		return err
	}
	return fn(pcm)
}

func (s *Service) synthesizePCMWith(patched []byte, styleID uint32, fn func(pcm []byte) error) error {
	decodeAndCall := func(wavBytes []byte) error {
		pcm, sr, ch, bps, err := audio.ExtractPCMFromWAV(wavBytes)
		if err != nil {
			return &DecodeError{Msg: fmt.Sprintf("decode synthesized wav: %v", err)}
		}
		if sr != core.NativeSamplingRate || ch != 1 || bps != 16 {
			return &DecodeError{Msg: fmt.Sprintf("unexpected native synthesis format: %dHz %dch %dbit", sr, ch, bps)}
		}
		return fn(pcm)
	}
	if be, ok := s.engine.(core.BorrowedEngine); ok {
		return be.SynthesisWith(patched, styleID, true, decodeAndCall)
	}
	wavBytes, err := s.engine.Synthesis(patched, styleID, true)
	if err != nil {
		return err
	}
	return decodeAndCall(wavBytes)
}
