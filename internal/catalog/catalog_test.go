package catalog

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/liry24/voicevox-go/internal/core"
)

func TestScanDirEmpty(t *testing.T) {
	dir := t.TempDir()
	cat, err := ScanDir(dir, InspectorFunc(func(string) (core.ModelID, string, error) {
		t.Fatal("inspector should not be called on empty dir")
		return core.ModelID{}, "", nil
	}))
	if err != nil {
		t.Fatalf("ScanDir: %v", err)
	}
	if cat.VVMCount() != 0 || cat.SpeakerCount() != 0 {
		t.Fatalf("expected empty catalog, got vvms=%d speakers=%d", cat.VVMCount(), cat.SpeakerCount())
	}
	b, err := json.Marshal(cat.Speakers())
	if err != nil {
		t.Fatalf("marshal empty speakers: %v", err)
	}
	if string(b) != "[]" {
		t.Fatalf("expected [] JSON, got %s", string(b))
	}
}

func TestScanDirMergesAndSortsSpeakers(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"0.vvm", "5.vvm", "s0.vvm", "ignore.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	id0, _ := core.ParseModelID("00000000-0000-0000-0000-000000000001")
	id5, _ := core.ParseModelID("00000000-0000-0000-0000-000000000005")
	idS0, _ := core.ParseModelID("00000000-0000-0000-0000-000000000099")

	metas := map[string]struct {
		id   core.ModelID
		json string
	}{
		"0.vvm": {
			id: id0,
			json: `[
				{
					"name": "ずんだもん",
					"order": 1,
					"speaker_uuid": "388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
					"version": "0.17.0",
					"styles": [
						{"name": "あまあま", "id": 1, "order": 1, "type": "streaming_talk"},
						{"name": "ノーマル", "id": 3, "order": 0, "type": "streaming_talk"}
					]
				},
				{
					"name": "四国めたん",
					"order": 0,
					"speaker_uuid": "7ffcb7ce-00ec-4bdc-82cd-45a8889e43ff",
					"version": "0.17.0",
					"styles": [
						{"name": "ノーマル", "id": 2, "order": 0}
					]
				}
			]`,
		},
		"5.vvm": {
			id: id5,
			json: `[
				{
					"name": "ずんだもん",
					"order": 1,
					"speaker_uuid": "388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
					"version": "0.17.0",
					"styles": [
						{"name": "ささやき", "id": 22, "type": "talk"}
					]
				}
			]`,
		},
		"s0.vvm": {
			id: idS0,
			json: `[
				{
					"name": "ずんだもん",
					"order": 1,
					"speaker_uuid": "388f246b-8c41-4ac1-8e2d-5d79f3ff56d9",
					"version": "0.17.0",
					"styles": [
						{"name": "ハミング", "id": 3003, "type": "sing"}
					]
				}
			]`,
		},
	}

	cat, err := ScanDir(dir, InspectorFunc(func(path string) (core.ModelID, string, error) {
		m, ok := metas[filepath.Base(path)]
		if !ok {
			t.Fatalf("unexpected file inspected: %s", path)
		}
		return m.id, m.json, nil
	}))
	if err != nil {
		t.Fatalf("ScanDir: %v", err)
	}

	if cat.VVMCount() != 3 {
		t.Fatalf("VVMCount = %d, want 3", cat.VVMCount())
	}

	speakers := cat.Speakers()
	if len(speakers) != 2 {
		t.Fatalf("len(Speakers) = %d, want 2", len(speakers))
	}
	// 四国めたん has order=0, ずんだもん has order=1.
	if speakers[0].Name != "四国めたん" || speakers[1].Name != "ずんだもん" {
		t.Fatalf("unexpected speaker order: %q, %q", speakers[0].Name, speakers[1].Name)
	}
	if speakers[0].Styles[0].Type != "talk" {
		t.Fatalf("expected default style type 'talk', got %q", speakers[0].Styles[0].Type)
	}

	// ずんだもん styles: order=0 (id 3), order=1 (id 1), order=nil (id 22); sing id 3003 excluded.
	zStyles := speakers[1].Styles
	if len(zStyles) != 3 {
		t.Fatalf("expected 3 talk styles for ずんだもん, got %d: %+v", len(zStyles), zStyles)
	}
	if zStyles[0].ID != 3 || zStyles[1].ID != 1 || zStyles[2].ID != 22 {
		t.Fatalf("unexpected merged style order: %+v", zStyles)
	}

	rec, ok := cat.LookupStyle(22)
	if !ok || rec.ModelID != id5 || rec.FileName != "5.vvm" {
		t.Fatalf("LookupStyle(22) = (%+v, %v)", rec, ok)
	}

	if _, ok := cat.SpeakerByUUID("7ffcb7ce-00ec-4bdc-82cd-45a8889e43ff"); !ok {
		t.Fatal("expected SpeakerByUUID to find 四国めたん")
	}
	if got := cat.StyleType(3); got != "streaming_talk" {
		t.Fatalf("StyleType(3) = %q, want streaming_talk", got)
	}
	if got := cat.StyleType(22); got != "talk" {
		t.Fatalf("StyleType(22) = %q, want talk", got)
	}
	if got := cat.StyleType(99999); got != "" {
		t.Fatalf("StyleType(99999) = %q, want empty", got)
	}
}

func TestEmbeddedManifestMatchesChecksums(t *testing.T) {
	m := EmbeddedManifest()
	if m.Version != "0.17.1" {
		t.Fatalf("Version = %q, want 0.17.1", m.Version)
	}
	if len(m.Entries) != 26 {
		t.Fatalf("len(Entries) = %d, want 26", len(m.Entries))
	}

	checksumData, err := os.ReadFile(filepath.Join("..", "..", "checksums", "vvm-0.17.1.sha256"))
	if err != nil {
		t.Fatalf("read checksums file: %v", err)
	}
	wantSHA := make(map[string]string)
	for _, line := range strings.Split(string(checksumData), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 2 {
			wantSHA[fields[1]] = strings.ToLower(fields[0])
		}
	}

	restricted := map[string]bool{
		"6.vvm": true, "7.vvm": true, "15.vvm": true, "16.vvm": true,
		"17.vvm": true, "18.vvm": true, "20.vvm": true,
	}

	commercialCount := 0
	for _, e := range m.Entries {
		if want, ok := wantSHA[e.FileName]; !ok || e.SHA256 != want {
			t.Fatalf("%s sha256 = %q, want %q", e.FileName, e.SHA256, want)
		}
		if e.SizeBytes <= 0 {
			t.Fatalf("%s size_bytes = %d, want > 0", e.FileName, e.SizeBytes)
		}
		if _, err := core.ParseModelID(e.ModelID); err != nil {
			t.Fatalf("%s invalid model_id %q: %v", e.FileName, e.ModelID, err)
		}
		if e.CommercialAllowed == restricted[e.FileName] {
			t.Fatalf("%s commercial_allowed = %v, restricted = %v", e.FileName, e.CommercialAllowed, restricted[e.FileName])
		}
		if e.CommercialAllowed {
			commercialCount++
		}
		if len(e.Speakers) == 0 {
			t.Fatalf("%s has no speakers", e.FileName)
		}
	}
	if commercialCount != 19 {
		t.Fatalf("commercialCount = %d, want 19", commercialCount)
	}
}

func TestBuildUsesManifestAndInspectsOnlyCustom(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "0.vvm"), []byte("dummy"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "custom.vvm"), []byte("custom"), 0o644); err != nil {
		t.Fatal(err)
	}

	var inspected []string
	customID, _ := core.ParseModelID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
	inspector := InspectorFunc(func(path string) (core.ModelID, string, error) {
		inspected = append(inspected, filepath.Base(path))
		return customID, `[{"name":"Custom","speaker_uuid":"custom-uuid","version":"1.0.0","styles":[{"id":999,"name":"Normal","type":"talk"}]}]`, nil
	})

	cat, err := Build(BuildOptions{
		ModelsDir: dir,
		Tier:      TierCommercial,
		Inspector: inspector,
	})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if len(inspected) != 1 || inspected[0] != "custom.vvm" {
		t.Fatalf("inspected = %v, want [custom.vvm]", inspected)
	}
	// 19 commercial manifest VVMs + 1 custom VVM.
	if cat.VVMCount() != 20 {
		t.Fatalf("VVMCount = %d, want 20", cat.VVMCount())
	}

	rec0, ok := cat.LookupStyle(3)
	if !ok || !rec0.LocalPinned || rec0.FileName != "0.vvm" || rec0.FilePath == "" {
		t.Fatalf("expected 0.vvm pinned local, got (%+v, %v)", rec0, ok)
	}
	recCustom, ok := cat.LookupStyle(999)
	if !ok || !recCustom.LocalPinned || recCustom.FileName != "custom.vvm" {
		t.Fatalf("expected custom.vvm pinned local, got (%+v, %v)", recCustom, ok)
	}
	// Ensure a non-local commercial VVM is present and unpinned.
	foundUnpinned := false
	for _, rec := range cat.VVMs() {
		if rec.FileName == "1.vvm" {
			foundUnpinned = !rec.LocalPinned && rec.FilePath == ""
		}
		if rec.FileName == "6.vvm" {
			t.Fatal("restricted 6.vvm must not appear in commercial tier")
		}
	}
	if !foundUnpinned {
		t.Fatal("expected 1.vvm as unpinned manifest entry in commercial tier")
	}

	// Missing ModelsDir succeeds when tier is set and fails when tier is empty.
	missingDir := filepath.Join(t.TempDir(), "does-not-exist")
	catFull, err := Build(BuildOptions{ModelsDir: missingDir, Tier: TierFull})
	if err != nil {
		t.Fatalf("Build(missing, full): %v", err)
	}
	if catFull.VVMCount() != 26 {
		t.Fatalf("full VVMCount = %d, want 26", catFull.VVMCount())
	}
	if _, err := Build(BuildOptions{ModelsDir: missingDir, Tier: TierNone}); err == nil {
		t.Fatal("expected error for missing ModelsDir when Tier is empty")
	}
}

func TestBuildWarnsOnLocalManifestSizeMismatch(t *testing.T) {
	dir := t.TempDir()
	// Write a tiny stub 0.vvm whose size differs from the embedded manifest size_bytes.
	if err := os.WriteFile(filepath.Join(dir, "0.vvm"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	var logBuf bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&logBuf, nil))
	if _, err := Build(BuildOptions{
		ModelsDir: dir,
		Tier:      TierNone,
		Logger:    logger,
	}); err != nil {
		t.Fatalf("Build: %v", err)
	}

	got := logBuf.String()
	if !strings.Contains(got, `"level":"WARN"`) || !strings.Contains(got, `"0.vvm"`) || !strings.Contains(got, "size differs") {
		t.Fatalf("expected size mismatch WARN log for 0.vvm, got %s", got)
	}
}
