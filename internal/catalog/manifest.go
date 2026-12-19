package catalog

import (
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"sync"

	"github.com/liry24/voicevox-go/internal/core"
)

//go:embed manifest_0.17.1.json
var embeddedManifestJSON []byte

const (
	// TierNone disables lazy VVM downloading and uses only local files in VV_MODELS_DIR.
	TierNone = ""
	// TierCommercial enables lazy downloading for the 19 commercial-allowed VVMs (excludes 6,7,15,16,17,18,20).
	TierCommercial = "commercial"
	// TierFull enables lazy downloading for all 26 talk VVMs (0.vvm..25.vvm).
	TierFull = "full"
)

// Manifest describes a versioned catalog of VOICEVOX .vvm voice models.
type Manifest struct {
	Version string          `json:"version"`
	Entries []ManifestEntry `json:"entries"`
}

// ManifestEntry holds pre-extracted immutable metadata for a single .vvm archive.
type ManifestEntry struct {
	FileName          string             `json:"file_name"`
	ModelID           string             `json:"model_id"`
	SHA256            string             `json:"sha256"`
	SizeBytes         int64              `json:"size_bytes"`
	CommercialAllowed bool               `json:"commercial_allowed"`
	Speakers          []RawCharacterMeta `json:"speakers"`
}

// RawStyleMeta represents a style entry in a VVM metas.json payload.
type RawStyleMeta struct {
	ID    uint32  `json:"id"`
	Name  string  `json:"name"`
	Type  string  `json:"type"`
	Order *uint32 `json:"order"`
}

// RawCharacterMeta represents a character entry in a VVM metas.json payload.
type RawCharacterMeta struct {
	Name        string         `json:"name"`
	SpeakerUUID string         `json:"speaker_uuid"`
	Version     string         `json:"version"`
	Order       *uint32        `json:"order"`
	Styles      []RawStyleMeta `json:"styles"`
}

var (
	embeddedOnce     sync.Once
	embeddedManifest *Manifest
	embeddedErr      error
)

// ValidateTier validates and normalizes VV_LAZY_VVM_TIER values.
func ValidateTier(raw string) (string, error) {
	tier := strings.ToLower(strings.TrimSpace(raw))
	switch tier {
	case TierNone, TierCommercial, TierFull:
		return tier, nil
	default:
		return "", fmt.Errorf("invalid VV_LAZY_VVM_TIER %q: must be \"\", %q, or %q", raw, TierCommercial, TierFull)
	}
}

// EmbeddedManifest returns the read-only embedded VOICEVOX 0.17.1 VVM manifest.
func EmbeddedManifest() *Manifest {
	embeddedOnce.Do(func() {
		embeddedManifest, embeddedErr = ParseManifest(embeddedManifestJSON)
	})
	if embeddedErr != nil {
		panic(fmt.Sprintf("invalid embedded VVM manifest: %v", embeddedErr))
	}
	return embeddedManifest
}

// ParseManifest parses and validates a manifest JSON document.
func ParseManifest(data []byte) (*Manifest, error) {
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse VVM manifest: %w", err)
	}
	seenFiles := make(map[string]struct{}, len(m.Entries))
	for i := range m.Entries {
		e := &m.Entries[i]
		if !isSafeFileName(e.FileName) {
			return nil, fmt.Errorf("manifest entry %d has unsafe file_name %q", i, e.FileName)
		}
		if _, dup := seenFiles[e.FileName]; dup {
			return nil, fmt.Errorf("duplicate manifest file_name %q", e.FileName)
		}
		seenFiles[e.FileName] = struct{}{}
		if _, err := core.ParseModelID(e.ModelID); err != nil {
			return nil, fmt.Errorf("manifest entry %s has invalid model_id: %w", e.FileName, err)
		}
		e.SHA256 = strings.ToLower(strings.TrimSpace(e.SHA256))
		if e.SHA256 != "" {
			if len(e.SHA256) != 64 {
				return nil, fmt.Errorf("manifest entry %s has invalid sha256 length %d", e.FileName, len(e.SHA256))
			}
			if _, err := hex.DecodeString(e.SHA256); err != nil {
				return nil, fmt.Errorf("manifest entry %s has invalid sha256 hex: %w", e.FileName, err)
			}
		}
		if e.SizeBytes < 0 {
			return nil, fmt.Errorf("manifest entry %s has negative size_bytes %d", e.FileName, e.SizeBytes)
		}
	}
	return &m, nil
}

func isSafeFileName(name string) bool {
	if name == "" || name == "." || name == ".." {
		return false
	}
	if strings.ContainsAny(name, `/\`) {
		return false
	}
	return filepath.Base(name) == name
}
