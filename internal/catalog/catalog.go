package catalog

import (
	"encoding/json"
	"fmt"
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

// VVMRecord describes a scanned .vvm archive on disk and the styles it contains.
type VVMRecord struct {
	ModelID  core.ModelID
	FilePath string
	FileName string
	StyleIDs []uint32
}

// Catalog holds the zero-RAM startup speaker metadata index and style-to-VVM reverse lookup table.
type Catalog struct {
	speakers     []Speaker
	speakerIndex map[string]Speaker
	vvmByStyle   map[uint32]VVMRecord
	vvmByModel   map[core.ModelID]VVMRecord
	vvms         []VVMRecord
}

type rawStyleMeta struct {
	ID    uint32  `json:"id"`
	Name  string  `json:"name"`
	Type  string  `json:"type"`
	Order *uint32 `json:"order"`
}

type rawCharacterMeta struct {
	Name        string         `json:"name"`
	SpeakerUUID string         `json:"speaker_uuid"`
	Version     string         `json:"version"`
	Order       *uint32        `json:"order"`
	Styles      []rawStyleMeta `json:"styles"`
}

// ScanDir scans all .vvm files in dir using inspector and builds a Catalog.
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

	cat := &Catalog{
		speakers:     make([]Speaker, 0),
		speakerIndex: make(map[string]Speaker),
		vvmByStyle:   make(map[uint32]VVMRecord),
		vvmByModel:   make(map[core.ModelID]VVMRecord),
		vvms:         make([]VVMRecord, 0, len(fileNames)),
	}

	mergedSpeakers := make(map[string]*Speaker)
	var speakerOrder []string

	for _, name := range fileNames {
		fullPath := filepath.Join(dir, name)
		modelID, metasJSON, err := inspector.InspectVoiceModelFile(fullPath)
		if err != nil {
			return nil, fmt.Errorf("inspect %s: %w", fullPath, err)
		}

		var chars []rawCharacterMeta
		if err := json.Unmarshal([]byte(metasJSON), &chars); err != nil {
			return nil, fmt.Errorf("parse metas JSON in %s: %w", fullPath, err)
		}

		rec := VVMRecord{
			ModelID:  modelID,
			FilePath: fullPath,
			FileName: name,
		}
		for _, ch := range chars {
			for _, st := range ch.Styles {
				rec.StyleIDs = append(rec.StyleIDs, st.ID)
			}
		}

		cat.vvms = append(cat.vvms, rec)
		cat.vvmByModel[modelID] = rec

		for _, ch := range chars {
			for _, st := range ch.Styles {
				if _, exists := cat.vvmByStyle[st.ID]; !exists {
					cat.vvmByStyle[st.ID] = rec
				}

				styleType := st.Type
				if styleType == "" {
					styleType = "talk"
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
	return cat, nil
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
		si := strings.TrimSuffix(names[i], filepath.Ext(names[i]))
		sj := strings.TrimSuffix(names[j], filepath.Ext(names[j]))
		ni, erri := strconv.Atoi(si)
		nj, errj := strconv.Atoi(sj)
		if erri == nil && errj == nil && ni != nj {
			return ni < nj
		}
		if erri == nil && errj != nil {
			return true
		}
		if erri != nil && errj == nil {
			return false
		}
		return names[i] < names[j]
	})
}
