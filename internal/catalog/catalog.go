package catalog

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/liry24/voicevox-go/internal/core"
)

// Inspector opens a .vvm archive header to extract its model UUID and metas JSON
// without loading ONNX inference weights into RAM.
type Inspector interface {
	InspectVoiceModelFile(path string) (core.ModelID, string, error)
}

// InspectorFunc adapts a function to the Inspector interface.
type InspectorFunc func(path string) (core.ModelID, string, error)

// InspectVoiceModelFile implements Inspector.
func (f InspectorFunc) InspectVoiceModelFile(path string) (core.ModelID, string, error) {
	return f(path)
}

// Style represents a speaker style in VOICEVOX /speakers JSON responses.
type Style struct {
	Name  string `json:"name"`
	ID    uint32 `json:"id"`
	Type  string `json:"type"`
	order *uint32
}

// SpeakerSupportedFeatures matches VOICEVOX Engine Speaker.supported_features.
type SpeakerSupportedFeatures struct {
	PermittedSynthesisMorphing string `json:"permitted_synthesis_morphing"`
}

// Speaker represents a talk speaker entry in VOICEVOX /speakers JSON responses.
type Speaker struct {
	Name              string                   `json:"name"`
	SpeakerUUID       string                   `json:"speaker_uuid"`
	Styles            []Style                  `json:"styles"`
	Version           string                   `json:"version"`
	SupportedFeatures SpeakerSupportedFeatures `json:"supported_features"`
	order             *uint32
}

// VVMRecord describes a cataloged .vvm archive and the styles it contains.
type VVMRecord struct {
	ModelID           core.ModelID
	FilePath          string
	FileName          string
	StyleIDs          []uint32
	SHA256            string
	SizeBytes         int64
	CommercialAllowed bool
	LocalPinned       bool
}

// BuildOptions configures catalog construction from local files and an optional manifest tier.
type BuildOptions struct {
	ModelsDir string
	Tier      string
	Inspector Inspector
	Manifest  *Manifest
	Logger    *slog.Logger
}

// Catalog holds the immutable startup speaker metadata index and style-to-VVM reverse lookup table.
type Catalog struct {
	speakers     []Speaker
	speakerIndex map[string]Speaker
	vvmByStyle   map[uint32]VVMRecord
	vvmByModel   map[core.ModelID]VVMRecord
	styleTypes   map[uint32]string
	vvms         []VVMRecord
}

type catalogSourceItem struct {
	record   VVMRecord
	speakers []RawCharacterMeta
}

// ScanDir scans all .vvm files in dir using inspector and builds an immutable Catalog.
func ScanDir(dir string, inspector Inspector) (*Catalog, error) {
	fileNames, _, err := listLocalVVMFiles(dir)
	if err != nil {
		return nil, err
	}

	items := make([]catalogSourceItem, 0, len(fileNames))
	for _, name := range fileNames {
		fullPath := filepath.Join(dir, name)
		item, err := inspectLocalVVM(fullPath, name, inspector)
		if err != nil {
			return nil, err
		}
		items = append(items, item)
	}
	return buildCatalog(items), nil
}

// Build constructs an immutable Catalog from ModelsDir and an optional lazy VVM tier.
// Known filenames matching the manifest use pre-extracted metadata without invoking Inspector.
func Build(opts BuildOptions) (*Catalog, error) {
	tier, err := ValidateTier(opts.Tier)
	if err != nil {
		return nil, err
	}

	manifest := opts.Manifest
	if manifest == nil {
		manifest = EmbeddedManifest()
	}
	manifestByName := make(map[string]ManifestEntry, len(manifest.Entries))
	for _, e := range manifest.Entries {
		manifestByName[e.FileName] = e
	}

	var items []catalogSourceItem
	localFiles := make(map[string]struct{})

	if opts.ModelsDir != "" {
		fileNames, entryByName, err := listLocalVVMFiles(opts.ModelsDir)
		if err != nil {
			if !(errors.Is(err, os.ErrNotExist) && tier != TierNone) {
				return nil, err
			}
		} else {
			for _, name := range fileNames {
				fullPath := filepath.Join(opts.ModelsDir, name)
				localFiles[name] = struct{}{}

				if me, ok := manifestByName[name]; ok {
					if me.SizeBytes > 0 && opts.Logger != nil {
						if fi, statErr := entryByName[name].Info(); statErr == nil && fi.Size() != me.SizeBytes {
							opts.Logger.Warn("local VVM file size differs from embedded manifest",
								"file", name,
								"path", fullPath,
								"actual_bytes", fi.Size(),
								"manifest_bytes", me.SizeBytes,
							)
						}
					}
					item, err := manifestSourceItem(me, fullPath, true)
					if err != nil {
						return nil, err
					}
					items = append(items, item)
					continue
				}

				item, err := inspectLocalVVM(fullPath, name, opts.Inspector)
				if err != nil {
					return nil, err
				}
				items = append(items, item)
			}
		}
	}

	if tier != TierNone {
		for _, me := range manifest.Entries {
			if tier == TierCommercial && !me.CommercialAllowed {
				continue
			}
			if _, exists := localFiles[me.FileName]; exists {
				continue
			}
			item, err := manifestSourceItem(me, "", false)
			if err != nil {
				return nil, err
			}
			items = append(items, item)
		}
	}

	slices.SortFunc(items, func(a, b catalogSourceItem) int {
		return cmpVVMName(a.record.FileName, b.record.FileName)
	})
	return buildCatalog(items), nil
}

func listLocalVVMFiles(dir string) ([]string, map[string]os.DirEntry, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("read models directory %q: %w", dir, err)
	}
	var fileNames []string
	entryByName := make(map[string]os.DirEntry, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		if strings.EqualFold(filepath.Ext(entry.Name()), ".vvm") {
			fileNames = append(fileNames, entry.Name())
			entryByName[entry.Name()] = entry
		}
	}
	slices.SortFunc(fileNames, cmpVVMName)
	return fileNames, entryByName, nil
}

func manifestSourceItem(me ManifestEntry, fullPath string, localPinned bool) (catalogSourceItem, error) {
	modelID, err := core.ParseModelID(me.ModelID)
	if err != nil {
		return catalogSourceItem{}, fmt.Errorf("parse manifest model_id for %s: %w", me.FileName, err)
	}
	return catalogSourceItem{
		record: VVMRecord{
			ModelID:           modelID,
			FilePath:          fullPath,
			FileName:          me.FileName,
			SHA256:            strings.ToLower(me.SHA256),
			SizeBytes:         me.SizeBytes,
			CommercialAllowed: me.CommercialAllowed,
			LocalPinned:       localPinned,
		},
		speakers: me.Speakers,
	}, nil
}

func inspectLocalVVM(fullPath, name string, inspector Inspector) (catalogSourceItem, error) {
	if inspector == nil {
		return catalogSourceItem{}, fmt.Errorf("inspect %s: no inspector configured for custom VVM", fullPath)
	}
	modelID, metasJSON, err := inspector.InspectVoiceModelFile(fullPath)
	if err != nil {
		return catalogSourceItem{}, fmt.Errorf("inspect %s: %w", fullPath, err)
	}
	var chars []RawCharacterMeta
	if err := json.Unmarshal([]byte(metasJSON), &chars); err != nil {
		return catalogSourceItem{}, fmt.Errorf("parse metas JSON in %s: %w", fullPath, err)
	}
	return catalogSourceItem{
		record: VVMRecord{
			ModelID:     modelID,
			FilePath:    fullPath,
			FileName:    name,
			LocalPinned: true,
		},
		speakers: chars,
	}, nil
}

func buildCatalog(items []catalogSourceItem) *Catalog {
	cat := &Catalog{
		speakers:     make([]Speaker, 0),
		speakerIndex: make(map[string]Speaker),
		vvmByStyle:   make(map[uint32]VVMRecord),
		vvmByModel:   make(map[core.ModelID]VVMRecord),
		styleTypes:   make(map[uint32]string),
		vvms:         make([]VVMRecord, 0, len(items)),
	}

	mergedSpeakers := make(map[string]*Speaker)
	var speakerOrder []string

	for _, item := range items {
		rec := item.record
		styleIDs := make([]uint32, 0)
		for _, ch := range item.speakers {
			for _, st := range ch.Styles {
				styleIDs = append(styleIDs, st.ID)
			}
		}
		rec.StyleIDs = styleIDs

		cat.vvms = append(cat.vvms, rec)
		cat.vvmByModel[rec.ModelID] = rec

		for _, ch := range item.speakers {
			for _, st := range ch.Styles {
				styleType := st.Type
				if styleType == "" {
					styleType = "talk"
				}
				if _, exists := cat.vvmByStyle[st.ID]; !exists {
					cat.vvmByStyle[st.ID] = rec
					cat.styleTypes[st.ID] = styleType
				}

				if !isTalkStyleType(styleType) {
					continue
				}

				sp, ok := mergedSpeakers[ch.SpeakerUUID]
				if !ok {
					sp = &Speaker{
						Name:        ch.Name,
						SpeakerUUID: ch.SpeakerUUID,
						Version:     ch.Version,
						SupportedFeatures: SpeakerSupportedFeatures{
							PermittedSynthesisMorphing: "NOTHING",
						},
						order: ch.Order,
					}
					mergedSpeakers[ch.SpeakerUUID] = sp
					speakerOrder = append(speakerOrder, ch.SpeakerUUID)
				} else if sp.order == nil && ch.Order != nil {
					sp.order = ch.Order
				}

				sp.Styles = append(sp.Styles, Style{
					Name:  st.Name,
					ID:    st.ID,
					Type:  styleType,
					order: st.Order,
				})
			}
		}
	}

	speakers := make([]Speaker, 0, len(speakerOrder))
	for _, uuid := range speakerOrder {
		sp := mergedSpeakers[uuid]
		slices.SortStableFunc(sp.Styles, func(a, b Style) int {
			return cmpOrder(a.order, b.order)
		})
		speakers = append(speakers, *sp)
	}
	slices.SortStableFunc(speakers, func(a, b Speaker) int {
		return cmpOrder(a.order, b.order)
	})

	cat.speakers = speakers
	for _, sp := range speakers {
		cat.speakerIndex[sp.SpeakerUUID] = sp
	}
	return cat
}

// Speakers returns a copy of the merged talk speaker list sorted by metadata order.
func (c *Catalog) Speakers() []Speaker {
	out := make([]Speaker, len(c.speakers))
	for i, sp := range c.speakers {
		sp.Styles = slices.Clone(sp.Styles)
		out[i] = sp
	}
	return out
}

// SpeakerByUUID returns speaker metadata by UUID.
func (c *Catalog) SpeakerByUUID(uuid string) (Speaker, bool) {
	sp, ok := c.speakerIndex[uuid]
	if !ok {
		return Speaker{}, false
	}
	sp.Styles = slices.Clone(sp.Styles)
	return sp, true
}

// LookupStyle resolves a style ID to the VVMRecord containing it.
func (c *Catalog) LookupStyle(styleID uint32) (VVMRecord, bool) {
	rec, ok := c.vvmByStyle[styleID]
	return rec, ok
}

// StyleType returns the style type (e.g. "streaming_talk" or "talk"), or "" if unknown.
func (c *Catalog) StyleType(styleID uint32) string {
	return c.styleTypes[styleID]
}

// LookupModel resolves a ModelID to its VVMRecord.
func (c *Catalog) LookupModel(id core.ModelID) (VVMRecord, bool) {
	rec, ok := c.vvmByModel[id]
	return rec, ok
}

// VVMs returns all scanned VVM records.
func (c *Catalog) VVMs() []VVMRecord {
	return slices.Clone(c.vvms)
}

// SpeakerCount returns the number of unique talk speakers in the catalog.
func (c *Catalog) SpeakerCount() int {
	return len(c.speakers)
}

// VVMCount returns the number of scanned .vvm files.
func (c *Catalog) VVMCount() int {
	return len(c.vvms)
}

func isTalkStyleType(styleType string) bool {
	return styleType == "talk" || styleType == "streaming_talk"
}

func cmpOrder(a, b *uint32) int {
	if a == nil && b == nil {
		return 0
	}
	if a == nil {
		return 1
	}
	if b == nil {
		return -1
	}
	return cmp.Compare(*a, *b)
}

func cmpVVMName(a, b string) int {
	sa := strings.TrimSuffix(a, filepath.Ext(a))
	sb := strings.TrimSuffix(b, filepath.Ext(b))
	na, erra := strconv.Atoi(sa)
	nb, errb := strconv.Atoi(sb)
	if erra == nil && errb == nil && na != nb {
		return cmp.Compare(na, nb)
	}
	if erra == nil && errb != nil {
		return -1
	}
	if erra != nil && errb == nil {
		return 1
	}
	return cmp.Compare(a, b)
}
