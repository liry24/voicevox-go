package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/liry24/voicevox-go/internal/catalog"
	"github.com/liry24/voicevox-go/internal/core"
	"github.com/liry24/voicevox-go/internal/mem"
	"github.com/liry24/voicevox-go/internal/opus"
	"github.com/liry24/voicevox-go/internal/pool"
	"github.com/liry24/voicevox-go/internal/server"
	"github.com/liry24/voicevox-go/internal/version"
)

type runtimeDeps struct {
	NewEngine   func(core.Config) (core.Engine, error)
	Inspector   catalog.Inspector
	Reclaimer   mem.Reclaimer
	OpusFactory opus.Factory
	HTTPClient  *http.Client
	Clock       func() time.Time
	OnReady     func(addr string)
}

func defaultRuntimeDeps() runtimeDeps {
	return runtimeDeps{
		NewEngine: func(cfg core.Config) (core.Engine, error) {
			return core.NewSynthesizer(cfg)
		},
		Inspector:   catalog.InspectorFunc(core.InspectVoiceModelFile),
		Reclaimer:   mem.DefaultReclaimer{},
		OpusFactory: opus.NewEncoder,
	}
}

func main() {
	if err := run(os.Args[1:], os.Getenv, os.Stdin, os.Stdout, os.Stderr); err != nil {
		os.Exit(1)
	}
}

func run(args []string, getenv func(string) string, stdin io.Reader, stdout, stderr io.Writer) error {
	return runWithDeps(args, getenv, stdin, stdout, stderr, defaultRuntimeDeps())
}

func runWithDeps(args []string, getenv func(string) string, stdin io.Reader, stdout, stderr io.Writer, deps runtimeDeps) error {
	errLogger := slog.New(slog.NewJSONHandler(stderr, nil))

	fs := flag.NewFlagSet("voicevox-go", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dumpSpeakers := fs.Bool("dump-speakers", false, "Print /speakers compatible JSON catalog to stdout without loading ONNX Runtime and exit")
	if err := fs.Parse(args); err != nil {
		return err
	}

	cfg, err := LoadConfig(getenv)
	if err != nil {
		errLogger.Error("configuration error", "error", err)
		return err
	}

	if *dumpSpeakers {
		return dumpSpeakersCatalog(cfg, deps.Inspector, stdout, errLogger)
	}

	logger := slog.New(slog.NewJSONHandler(stdout, &slog.HandlerOptions{
		Level: cfg.LogLevel,
	}))

	// Acquire the UNIX socket flock before initializing heavy runtime state;
	// registered first so LIFO defers guarantee cleanup happens AFTER pool and synth close.
	var sockGuard *unixSocketGuard
	if cfg.UnixSocket != "" {
		sockGuard, err = acquireUnixSocketLock(cfg.UnixSocket)
		if err != nil {
			logger.Error("failed to acquire unix socket lock", "socket", cfg.UnixSocket, "error", err)
			return err
		}
		defer func() {
			if err := sockGuard.Cleanup(); err != nil {
				logger.Error("failed to clean up unix socket", "socket", cfg.UnixSocket, "error", err)
			}
		}()
	}

	synth, err := deps.NewEngine(core.Config{
		OnnxRuntimePath: cfg.OnnxRuntimePath,
		OpenJtalkDicDir: cfg.OpenJtalkDicDir,
		CPUNumThreads:   cfg.CPUNumThreads,
	})
	if err != nil {
		logger.Error("failed to initialize voicevox_core synthesizer", "error", err)
		return err
	}
	defer func() {
		if err := synth.Close(); err != nil {
			logger.Error("failed to close synthesizer", "error", err)
		}
	}()

	scanStart := time.Now()
	cat, err := catalog.Build(catalog.BuildOptions{
		ModelsDir: cfg.ModelsDir,
		Tier:      cfg.LazyVVMTier,
		Inspector: deps.Inspector,
		Logger:    logger,
	})
	if err != nil {
		logger.Error("failed to build VVM catalog", "models_dir", cfg.ModelsDir, "tier", cfg.LazyVVMTier, "error", err)
		return err
	}
	reclaimer := deps.Reclaimer
	if reclaimer == nil {
		reclaimer = mem.DefaultReclaimer{}
	}
	logger.Info("catalog scan complete",
		"version", version.Version,
		"core_version", synth.Version(),
		"allocator", reclaimer.Allocator(),
		"models_dir", cfg.ModelsDir,
		"lazy_tier", cfg.LazyVVMTier,
		"vvms", cat.VVMCount(),
		"speakers", cat.SpeakerCount(),
		"scan_ms", time.Since(scanStart).Milliseconds(),
		"cpu_num_threads", cfg.CPUNumThreads,
		"concurrent_sessions", cfg.ConcurrentSessions,
		"max_concurrent_synth", cfg.MaxConcurrentSynth,
		"synth_concurrency_per_vvm", cfg.SynthConcurrencyPerVVM,
	)

	shutdownCtx, shutdownCancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer shutdownCancel()
	// Keep background downloads/loads alive until HTTP drain completes or times out.
	bgCtx, cancelBg := context.WithCancel(context.Background())
	defer cancelBg()

	cacheDir := ""
	if cfg.LazyVVMTier != catalog.TierNone {
		cacheDir = cfg.LazyCacheDir
	}
	store, err := catalog.NewModelStore(catalog.StoreConfig{
		Catalog:       cat,
		CacheDir:      cacheDir,
		MaxCacheBytes: int64(cfg.LazyCacheMaxMB) << 20,
		VerifyMode:    cfg.CacheVerifyMode,
		BaseURL:       cfg.VVMBaseURL,
		WorkerCtx:     bgCtx,
		HTTPClient:    deps.HTTPClient,
		Clock:         deps.Clock,
		Logger:        logger,
	})
	if err != nil {
		logger.Error("failed to initialize VVM model store", "cache_dir", cacheDir, "error", err)
		return err
	}

	purgeOnEvict := cfg.PurgeOnEvict
	freeOSMemOnIdle := cfg.FreeOSMemOnIdle
	vvmPool := pool.New(cat, synth, reclaimer, pool.Config{
		BaseSlots:              cfg.BaseSlots,
		MaxSlots:               cfg.MaxSlots,
		BaseIdleTTL:            cfg.BaseIdleTTL,
		BurstIdleTTL:           cfg.BurstIdleTTL,
		MinDwellTTL:            cfg.MinDwellTTL,
		UnclaimedPrewarmTTL:    cfg.UnclaimedPrewarmTTL,
		MaxRSSMB:               cfg.MaxRSSMB,
		MaxConcurrentSynth:     cfg.MaxConcurrentSynth,
		SynthConcurrencyPerVVM: cfg.SynthConcurrencyPerVVM,
		ConcurrentSessions:     cfg.ConcurrentSessions,
		PurgeOnEvict:           &purgeOnEvict,
		FreeOSMemOnIdle:        &freeOSMemOnIdle,
		AcquireWaitTimeout:     cfg.AcquireWaitTimeout,
		PathResolver:           store,
		BaseContext:            bgCtx,
		Logger:                 logger,
	})
	defer func() {
		if err := vvmPool.Close(); err != nil {
			logger.Error("failed to close VVM pool", "error", err)
		}
	}()
	store.SetActiveChecker(vvmPool.IsModelActive)

	srvHandler := server.New(server.Deps{
		Catalog:            cat,
		Pool:               vvmPool,
		Engine:             synth,
		OpusFactory:        deps.OpusFactory,
		Reclaimer:          reclaimer,
		APIKey:             cfg.APIKey,
		MaxChunkRunes:      cfg.MaxChunkRunes,
		MaxTextRunes:       cfg.MaxTextRunes,
		MaxAudioQueryRunes: cfg.MaxAudioQueryRunes,
		AllowExitOnUnload:  cfg.AllowExitOnUnload,
		OnShutdown:         shutdownCancel,
		Clock:              deps.Clock,
		Logger:             logger,
	})
	defer func() {
		if err := srvHandler.Close(); err != nil {
			logger.Error("failed to close HTTP server resources", "error", err)
		}
	}()

	var ln net.Listener
	var network string
	if sockGuard != nil {
		network = "unix"
		ln, err = sockGuard.Listen(cfg.UnixSocketMode)
		if err != nil {
			logger.Error("failed to listen on unix socket", "socket", cfg.UnixSocket, "error", err)
			return err
		}
	} else {
		network = "tcp"
		addr := net.JoinHostPort(cfg.Host, cfg.Port)
		ln, err = net.Listen("tcp", addr)
		if err != nil {
			logger.Error("failed to listen on tcp address", "addr", addr, "error", err)
			return err
		}
	}

	srv := &http.Server{
		Handler:           srvHandler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	var idleWG sync.WaitGroup
	startIdleAndStdinWatchers(cfg, stdin, srvHandler, shutdownCtx, shutdownCancel, &idleWG, logger)
	defer idleWG.Wait()

	listenAddr := ln.Addr().String()
	if deps.OnReady != nil {
		deps.OnReady(listenAddr)
	}

	errCh := make(chan error, 1)
	go func() {
		logger.Info("listening", "network", network, "addr", listenAddr)
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		shutdownCancel()
		cancelBg()
		if err != nil {
			logger.Error("server exited unexpectedly", "error", err)
			return err
		}
		return nil
	case <-shutdownCtx.Done():
		logger.Info("shutdown triggered; draining active requests")
		srvHandler.BeginDrain()
		drainCtx, cancelDrain := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancelDrain()
		if err := srv.Shutdown(drainCtx); err != nil {
			logger.Error("http server shutdown error", "error", err)
			cancelBg()
			_ = srv.Close()
		} else {
			cancelBg()
		}
		<-errCh
		return nil
	}
}

func dumpSpeakersCatalog(cfg Config, inspector catalog.Inspector, stdout io.Writer, errLogger *slog.Logger) error {
	cat, err := catalog.Build(catalog.BuildOptions{
		ModelsDir: cfg.ModelsDir,
		Tier:      cfg.LazyVVMTier,
		Inspector: inspector,
		Logger:    errLogger,
	})
	if err != nil {
		errLogger.Error("failed to build VVM catalog for --dump-speakers", "models_dir", cfg.ModelsDir, "tier", cfg.LazyVVMTier, "error", err)
		return err
	}
	enc := json.NewEncoder(stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(cat.Speakers()); err != nil {
		errLogger.Error("failed to encode speakers JSON", "error", err)
		return err
	}
	return nil
}

func startIdleAndStdinWatchers(
	cfg Config,
	stdin io.Reader,
	srvHandler *server.Server,
	shutdownCtx context.Context,
	shutdownCancel context.CancelFunc,
	idleWG *sync.WaitGroup,
	logger *slog.Logger,
) {
	if cfg.WatchStdin && stdin != nil {
		go func() {
			var buf [1]byte
			for {
				if _, err := stdin.Read(buf[:]); err != nil {
					logger.Info("stdin closed; beginning graceful drain", "error", err)
					srvHandler.BeginDrain()
					shutdownCancel()
					return
				}
			}
		}()
	}

	if cfg.IdleExitTTL > 0 {
		interval := idleCheckInterval(cfg.IdleExitTTL)
		idleWG.Go(func() {
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			for {
				select {
				case <-shutdownCtx.Done():
					return
				case <-ticker.C:
					if srvHandler.TryDrainIfIdle(cfg.IdleExitTTL) {
						logger.Info("idle exit TTL reached; beginning graceful drain", "idle_exit_ttl", cfg.IdleExitTTL.String())
						return
					}
				}
			}
		})
	}
}

func idleCheckInterval(ttl time.Duration) time.Duration {
	return min(max(ttl/4, 50*time.Millisecond), 5*time.Second)
}
