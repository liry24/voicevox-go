package main

import (
	"strings"
	"testing"
)

func TestParseSemVer(t *testing.T) {
	valid := []struct {
		in   string
		want string
	}{
		{"0.0.0", "0.0.0"},
		{"1.2.3", "1.2.3"},
		{"0.2.0-beta.0", "0.2.0-beta.0"},
		{"2.0.0-rc.12", "2.0.0-rc.12"},
		{"1.0.0-alpha", "1.0.0-alpha.0"},
	}
	for _, tc := range valid {
		v, err := ParseSemVer(tc.in)
		if err != nil {
			t.Fatalf("ParseSemVer(%q) unexpected error: %v", tc.in, err)
		}
		if got := v.String(); got != tc.want {
			t.Fatalf("ParseSemVer(%q).String() = %q, want %q", tc.in, got, tc.want)
		}
	}

	invalid := []string{"", "v1.0.0", "01.0.0", "1.0", "1.0.0-0beta.1", "1.0.0-beta.01"}
	for _, raw := range invalid {
		if _, err := ParseSemVer(raw); err == nil {
			t.Fatalf("ParseSemVer(%q) expected error, got nil", raw)
		}
	}
}

func TestCompareSemVerAndNext(t *testing.T) {
	v000, _ := ParseSemVer("0.0.0")
	if got := v000.Next(BumpMinor, "").String(); got != "0.1.0" {
		t.Fatalf("0.0.0 + minor = %s, want 0.1.0", got)
	}

	v010, _ := ParseSemVer("0.1.0")
	if got := v010.Next(BumpPatch, "").String(); got != "0.1.1" {
		t.Fatalf("0.1.0 + patch = %s, want 0.1.1", got)
	}
	if got := v010.Next(BumpMajor, "").String(); got != "1.0.0" {
		t.Fatalf("0.1.0 + major = %s, want 1.0.0", got)
	}

	beta0 := v010.Next(BumpMinor, "beta")
	if beta0.String() != "0.2.0-beta.0" {
		t.Fatalf("0.1.0 + minor(beta) = %s, want 0.2.0-beta.0", beta0.String())
	}
	beta1 := beta0.Next(BumpPatch, "beta")
	if beta1.String() != "0.2.0-beta.1" {
		t.Fatalf("beta.0 + beta = %s, want 0.2.0-beta.1", beta1.String())
	}
	stable := beta1.Next(BumpPatch, "")
	if stable.String() != "0.2.0" {
		t.Fatalf("beta.1 graduate = %s, want 0.2.0", stable.String())
	}
	if CompareSemVer(beta1, stable) >= 0 {
		t.Fatalf("expected %s < %s", beta1.String(), stable.String())
	}
}

func TestParseCommitAndDetermineBump(t *testing.T) {
	fix := ParseCommit("abcdef1234567", "fix(pool): guard TTL race", "")
	feat := ParseCommit("1234567abcdef", "feat(server): add /v1/tts endpoint", "")
	breakingBang := ParseCommit("9999999abcdef", "feat(api)!: change response format", "")
	breakingBody := ParseCommit("8888888abcdef", "refactor(core): update init", "BREAKING CHANGE: removed legacy option")
	rel := ParseCommit("0000000abcdef", "chore(release): v0.1.0", "")
	nonConv := ParseCommit("7777777abcdef", "random note", "")

	if !fix.IsReleasable() || !feat.IsReleasable() {
		t.Fatal("expected fix and feat to be releasable")
	}
	if rel.IsReleasable() || nonConv.IsReleasable() {
		t.Fatal("expected chore(release) and non-conventional commits to be ignored")
	}
	if got := DetermineBump([]Commit{rel, nonConv}); got != BumpNone {
		t.Fatalf("bump = %v, want BumpNone", got)
	}
	if got := DetermineBump([]Commit{fix}); got != BumpPatch {
		t.Fatalf("bump = %v, want BumpPatch", got)
	}
	if got := DetermineBump([]Commit{fix, feat}); got != BumpMinor {
		t.Fatalf("bump = %v, want BumpMinor", got)
	}
	if got := DetermineBump([]Commit{feat, breakingBang}); got != BumpMajor {
		t.Fatalf("bump = %v, want BumpMajor", got)
	}
	if got := DetermineBump([]Commit{fix, breakingBody}); got != BumpMajor {
		t.Fatalf("bump = %v, want BumpMajor", got)
	}
	if !IsReleaseCommitSubject("chore(release): v0.1.0") || IsReleaseCommitSubject("feat: initial commit") {
		t.Fatal("unexpected IsReleaseCommitSubject result")
	}
}

func TestResolveTargetVersion(t *testing.T) {
	cur, _ := ParseSemVer("0.1.0")
	comp, _ := ParseSemVer("0.1.1")

	if got := ResolveTargetVersion(cur, comp, "0.2.0\n", false).String(); got != "0.2.0" {
		t.Fatalf("expected manual higher bump 0.2.0, got %s", got)
	}
	if got := ResolveTargetVersion(cur, comp, "0.1.0\n", false).String(); got != "0.1.1" {
		t.Fatalf("expected lower manual bump to be ignored, got %s", got)
	}
	if got := ResolveTargetVersion(cur, comp, "not-semver", false).String(); got != "0.1.1" {
		t.Fatalf("expected invalid manual bump to be ignored, got %s", got)
	}
	if got := ResolveTargetVersion(cur, comp, "0.2.0-beta.0", false).String(); got != "0.1.1" {
		t.Fatalf("expected prerelease mismatch to be ignored, got %s", got)
	}
}

func TestFormatFallbackNotes(t *testing.T) {
	commits := []Commit{
		ParseCommit("aaaaaaa111", "feat(server): add opus output", ""),
		ParseCommit("bbbbbbb222", "fix: handle empty text", ""),
		ParseCommit("ccccccc333", "chore(release): v0.1.0", ""),
	}

	native := "## What's Changed\n* feat: something by @liry24 in https://github.com/liry24/voicevox-go/pull/2\n\n**Full Changelog**: https://github.com/liry24/voicevox-go/compare/v0.1.0...v0.2.0"
	if got := FormatFallbackNotes(commits, native); got != native {
		t.Fatalf("expected native generated notes verbatim, got:\n%s", got)
	}

	directOnly := "**Full Changelog**: https://github.com/liry24/voicevox-go/commits/v0.1.0"
	got := FormatFallbackNotes(commits, directOnly)
	for _, want := range []string{"## Changes", "### Features", "- **server:** add opus output (`aaaaaaa`)", "### Fixes", "- handle empty text (`bbbbbbb`)", directOnly} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in fallback notes:\n%s", want, got)
		}
	}
	if strings.Contains(got, "chore(release)") {
		t.Fatalf("release commit should be excluded:\n%s", got)
	}
}
