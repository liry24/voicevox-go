package main

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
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

func main() {
	cfg, err := LoadConfig(os.Getenv)
	if err != nil {
		slog.New(slog.NewJSONHandler(os.Stderr, nil)).Error("configuration error", "error", err)
		os.Exit(1)
	}

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: cfg.LogLevel,
	}))

	synth, err := core.NewSynthesizer(core.Config{
		OnnxRuntimePath: cfg.OnnxRuntimePath,
		OpenJtalkDicDir: cfg.OpenJtalkDicDir,
		CPUNumThreads:   cfg.CPUNumThreads,
	})
	if err != nil {
		logger.Error("failed to initialize voicevox_core synthesizer", "error", err)
		os.Exit(1)
	}
	defer func() {
		if err := synth.Close(); err != nil {
			logger.Error("failed to close synthesizer", "error", err)
		}
	}()

	scanStart := time.Now()
	cat, err := catalog.ScanDir(cfg.ModelsDir, catalog.InspectorFunc(core.InspectVoiceModelFile))
	if err != nil {
		logger.Error("failed to scan VVM catalog", "models_dir", cfg.ModelsDir, "error", err)
		os.Exit(1)
	}
	logger.Info("catalog scan complete",
		"version", version.Version,
		"core_version", synth.Version(),
		"allocator", mem.Allocator(),
		"models_dir", cfg.ModelsDir,
		"vvms", cat.VVMCount(),
		"speakers", cat.SpeakerCount(),
		"scan_ms", time.Since(scanStart).Milliseconds(),
		"cpu_num_threads", cfg.CPUNumThreads,
	)

	vvmPool := pool.New(cat, synth, mem.DefaultReclaimer{}, pool.Config{
		BaseSlots:           cfg.BaseSlots,
		MaxSlots:            cfg.MaxSlots,
		BaseIdleTTL:         cfg.BaseIdleTTL,
		BurstIdleTTL:        cfg.BurstIdleTTL,
		MinDwellTTL:         cfg.MinDwellTTL,
		UnclaimedPrewarmTTL: cfg.UnclaimedPrewarmTTL,
		MaxRSSMB:            cfg.MaxRSSMB,
		Logger:              logger,
	})
	defer func() {
		if err := vvmPool.Close(); err != nil {
			logger.Error("failed to close VVM pool", "error", err)
		}
	}()

	handler := server.NewHandler(server.Deps{
		Catalog:            cat,
		Pool:               vvmPool,
		Engine:             synth,
		OpusFactory:        opus.NewEncoder,
		Reclaimer:          mem.DefaultReclaimer{},
		APIKey:             cfg.APIKey,
		MaxChunkRunes:      cfg.MaxChunkRunes,
		MaxTextRunes:       cfg.MaxTextRunes,
		MaxAudioQueryRunes: cfg.MaxAudioQueryRunes,
		Logger:             logger,
	})

	addr := net.JoinHostPort(cfg.Host, cfg.Port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		logger.Info("listening", "addr", addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		if err != nil {
			logger.Error("server exited unexpectedly", "error", err)
			os.Exit(1)
		}
	case <-ctx.Done():
		logger.Info("shutdown signal received")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			logger.Error("http server shutdown error", "error", err)
		}
	}
}
