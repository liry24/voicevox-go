package opus

import (
	"errors"
	"sync"
)

// DefaultPoolPerBitrate bounds how many idle Opus encoders are retained per target bitrate.
const DefaultPoolPerBitrate = 4

// DefaultMaxPoolBuckets bounds how many distinct bitrate buckets are retained in the pool
// so arbitrary client-supplied bitrates cannot accumulate native C OpusEncoder allocations.
const DefaultMaxPoolBuckets = 8

// Pool reuses stateful Opus encoders across requests, keyed by validated bitrate.
// Only encoders implementing FrameEncoder (with Reset) are returned to the pool.
type Pool struct {
	factory    Factory
	maxPerRate int
	maxBuckets int

	mu      sync.Mutex
	closed  bool
	buckets map[int]chan Encoder
}

// NewPool creates a bounded per-bitrate Opus encoder pool.
func NewPool(factory Factory, maxPerBitrate int) *Pool {
	if factory == nil {
		factory = NewEncoder
	}
	if maxPerBitrate <= 0 {
		maxPerBitrate = DefaultPoolPerBitrate
	}
	return &Pool{
		factory:    factory,
		maxPerRate: maxPerBitrate,
		maxBuckets: DefaultMaxPoolBuckets,
		buckets:    make(map[int]chan Encoder),
	}
}

// Acquire returns a reset Opus encoder for bitrate (0 maps to DefaultBitrate).
func (p *Pool) Acquire(bitrate int) (Encoder, error) {
	br, err := ValidateBitrate(bitrate)
	if err != nil {
		return nil, err
	}

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, errors.New("opus pool is closed")
	}
	ch := p.buckets[br]
	p.mu.Unlock()

	if ch != nil {
		select {
		case enc := <-ch:
			if fe, ok := enc.(FrameEncoder); ok {
				if err := fe.Reset(); err == nil {
					return enc, nil
				}
			}
			_ = enc.Close()
		default:
		}
	}

	return p.factory(br)
}

// Release returns enc to the pool for bitrate, or closes it if the pool is closed,
// full, at bucket capacity, or enc does not implement FrameEncoder.
func (p *Pool) Release(bitrate int, enc Encoder) {
	if enc == nil {
		return
	}
	if _, ok := enc.(FrameEncoder); !ok {
		_ = enc.Close()
		return
	}
	br, err := ValidateBitrate(bitrate)
	if err != nil {
		_ = enc.Close()
		return
	}

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		_ = enc.Close()
		return
	}
	ch := p.buckets[br]
	if ch == nil {
		if len(p.buckets) >= p.maxBuckets {
			p.mu.Unlock()
			_ = enc.Close()
			return
		}
		ch = make(chan Encoder, p.maxPerRate)
		p.buckets[br] = ch
	}
	select {
	case ch <- enc:
		p.mu.Unlock()
	default:
		p.mu.Unlock()
		_ = enc.Close()
	}
}

// Close destroys all pooled encoders and prevents subsequent reuse.
func (p *Pool) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	buckets := p.buckets
	p.buckets = nil
	p.mu.Unlock()

	var firstErr error
	for _, ch := range buckets {
	drain:
		for {
			select {
			case enc := <-ch:
				if err := enc.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
			default:
				break drain
			}
		}
	}
	return firstErr
}
