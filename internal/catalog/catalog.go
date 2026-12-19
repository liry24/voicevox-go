package catalog

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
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
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read models directory %q: %w", dir, err)
	}

	var fileNames []string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		if strings.EqualFold(filepath.Ext(entry.Name()), ".vvm") {
			fileNames = append(fileNames, entry.Name())
		}
	}
	sortVVMNames(fileNames)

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
		entries, err := os.ReadDir(opts.ModelsDir)
		if err != nil {
			if !(errors.Is(err, os.ErrNotExist) && tier != TierNone) {
				return nil, fmt.Errorf("read models directory %q: %w", opts.ModelsDir, err)
			}
		} else {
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
			sortVVMNames(fileNames)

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
					modelID, err := core.ParseModelID(me.ModelID)
					if err != nil {
						return nil, fmt.Errorf("parse manifest model_id for %s: %w", name, err)
					}
					items = append(items, catalogSourceItem{
						record: VVMRecord{
							ModelID:           modelID,
							FilePath:          fullPath,
							FileName:          name,
							SHA256:            strings.ToLower(me.SHA256),
							SizeBytes:         me.SizeBytes,
							CommercialAllowed: me.CommercialAllowed,
							LocalPinned:       true,
						},
						speakers: me.Speakers,
					})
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
			modelID, err := core.ParseModelID(me.ModelID)
			if err != nil {
				return nil, fmt.Errorf("parse manifest model_id for %s: %w", me.FileName, err)
			}
			items = append(items, catalogSourceItem{
				record: VVMRecord{
					ModelID:           modelID,
					FilePath:          "",
					FileName:          me.FileName,
					SHA256:            strings.ToLower(me.SHA256),
					SizeBytes:         me.SizeBytes,
					CommercialAllowed: me.CommercialAllowed,
					LocalPinned:       false,
				},
				speakers: me.Speakers,
			})
		}
	}

	sort.Slice(items, func(i, j int) bool {
		return vvmNameLess(items[i].record.FileName, items[j].record.FileName)
	})
	return buildCatalog(items), nil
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
		sort.SliceStable(sp.Styles, func(i, j int) bool {
			return orderLess(sp.Styles[i].order, sp.Styles[j].order)
		})
		speakers = append(speakers, *sp)
	}
	sort.SliceStable(speakers, func(i, j int) bool {
		return orderLess(speakers[i].order, speakers[j].order)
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
		styles := make([]Style, len(sp.Styles))
		copy(styles, sp.Styles)
		sp.Styles = styles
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
	styles := make([]Style, len(sp.Styles))
	copy(styles, sp.Styles)
	sp.Styles = styles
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
	out := make([]VVMRecord, len(c.vvms))
	copy(out, c.vvms)
	return out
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

func orderLess(a, b *uint32) bool {
	if a == nil && b == nil {
		return false
	}
	if a == nil {
		return false
	}
	if b == nil {
		return true
	}
	return *a < *b
}

func sortVVMNames(names []string) {
	sort.Slice(names, func(i, j int) bool {
		return vvmNameLess(names[i], names[j])
	})
}

func vvmNameLess(a, b string) bool {
	sa := strings.TrimSuffix(a, filepath.Ext(a))
	sb := strings.TrimSuffix(b, filepath.Ext(b))
	na, erra := strconv.Atoi(sa)
	nb, errb := strconv.Atoi(sb)
	if erra == nil && errb == nil && na != nb {
		return na < nb
	}
	if erra == nil && errb != nil {
		return true
	}
	if erra != nil && errb == nil {
		return false
	}
	return a < b
}
