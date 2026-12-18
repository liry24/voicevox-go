package catalog

import (
	"encoding/json"
	"os"
	"path/filepath"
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
}
