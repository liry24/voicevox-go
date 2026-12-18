package main

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// Bump identifies a semantic version increment level.
type Bump int

const (
	BumpNone Bump = iota
	BumpPatch
	BumpMinor
	BumpMajor
)

func (b Bump) String() string {
	switch b {
	case BumpMajor:
		return "major"
	case BumpMinor:
		return "minor"
	case BumpPatch:
		return "patch"
	default:
		return "none"
	}
}

// SemVer represents a strict semantic version with an optional prerelease label and counter.
type SemVer struct {
	Major   int
	Minor   int
	Patch   int
	PreName string
	PreNum  int
	HasPre  bool
}

var (
	semVerPattern = regexp.MustCompile(`^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([a-zA-Z][0-9a-zA-Z-]*)(?:\.(0|[1-9][0-9]*))?)?$`)
	commitPattern = regexp.MustCompile(`^([a-zA-Z]+)(?:\(([^)]+)\))?(!)?:\s*(.+)$`)
	breakBodyRE   = regexp.MustCompile(`(?m)^BREAKING[- ]CHANGE:\s`)
)

// ParseSemVer parses a semantic version string without a leading "v".
func ParseSemVer(raw string) (SemVer, error) {
	s := strings.TrimSpace(raw)
	m := semVerPattern.FindStringSubmatch(s)
	if m == nil {
		return SemVer{}, fmt.Errorf("invalid semantic version %q", s)
	}
	major, err := strconv.Atoi(m[1])
	if err != nil {
		return SemVer{}, fmt.Errorf("invalid major version in %q: %w", s, err)
	}
	minor, err := strconv.Atoi(m[2])
	if err != nil {
		return SemVer{}, fmt.Errorf("invalid minor version in %q: %w", s, err)
	}
	patch, err := strconv.Atoi(m[3])
	if err != nil {
		return SemVer{}, fmt.Errorf("invalid patch version in %q: %w", s, err)
	}

	v := SemVer{Major: major, Minor: minor, Patch: patch}
	if m[4] != "" {
		v.HasPre = true
		v.PreName = m[4]
		if m[5] != "" {
			num, err := strconv.Atoi(m[5])
			if err != nil {
				return SemVer{}, fmt.Errorf("invalid prerelease counter in %q: %w", s, err)
			}
			v.PreNum = num
		}
	}
	return v, nil
}

// String formats the semantic version without a leading "v".
func (v SemVer) String() string {
	base := fmt.Sprintf("%d.%d.%d", v.Major, v.Minor, v.Patch)
	if !v.HasPre {
		return base
	}
	return fmt.Sprintf("%s-%s.%d", base, v.PreName, v.PreNum)
}

// CompareSemVer compares two semantic versions using SemVer 2.0.0 precedence.
func CompareSemVer(a, b SemVer) int {
	if a.Major != b.Major {
		return cmpInt(a.Major, b.Major)
	}
	if a.Minor != b.Minor {
		return cmpInt(a.Minor, b.Minor)
	}
	if a.Patch != b.Patch {
		return cmpInt(a.Patch, b.Patch)
	}
	if !a.HasPre && !b.HasPre {
		return 0
	}
	if !a.HasPre {
		return 1
	}
	if !b.HasPre {
		return -1
	}
	if a.PreName != b.PreName {
		if a.PreName < b.PreName {
			return -1
		}
		return 1
	}
	return cmpInt(a.PreNum, b.PreNum)
}

// Next returns the next version after applying bump and optional prerelease identifier.
func (v SemVer) Next(bump Bump, prerelease string) SemVer {
	pre := strings.TrimSpace(prerelease)
	if pre == "" {
		if v.HasPre {
			return SemVer{Major: v.Major, Minor: v.Minor, Patch: v.Patch}
		}
		switch bump {
		case BumpMajor:
			return SemVer{Major: v.Major + 1}
		case BumpMinor:
			return SemVer{Major: v.Major, Minor: v.Minor + 1}
		default:
			return SemVer{Major: v.Major, Minor: v.Minor, Patch: v.Patch + 1}
		}
	}

	if v.HasPre {
		if v.PreName == pre {
			return SemVer{
				Major:   v.Major,
				Minor:   v.Minor,
				Patch:   v.Patch,
				HasPre:  true,
				PreName: pre,
				PreNum:  v.PreNum + 1,
			}
		}
		return SemVer{
			Major:   v.Major,
			Minor:   v.Minor,
			Patch:   v.Patch,
			HasPre:  true,
			PreName: pre,
			PreNum:  0,
		}
	}

	next := v
	switch bump {
	case BumpMajor:
		next = SemVer{Major: v.Major + 1}
	case BumpMinor:
		next = SemVer{Major: v.Major, Minor: v.Minor + 1}
	default:
		next = SemVer{Major: v.Major, Minor: v.Minor, Patch: v.Patch + 1}
	}
	next.HasPre = true
	next.PreName = pre
	next.PreNum = 0
	return next
}

// Commit holds parsed Conventional Commit metadata.
type Commit struct {
	Hash      string
	ShortHash string
	Type      string
	Scope     string
	Subject   string
	Breaking  bool
}

var allowedCommitTypes = map[string]bool{
	"feat":     true,
	"fix":      true,
	"perf":     true,
	"refactor": true,
	"docs":     true,
	"build":    true,
	"ci":       true,
	"test":     true,
	"chore":    true,
	"style":    true,
	"revert":   true,
}

// ParseCommit parses a commit header and body according to Conventional Commits.
func ParseCommit(hash, subject, body string) Commit {
	short := hash
	if len(short) > 7 {
		short = short[:7]
	}
	trimmed := strings.TrimSpace(subject)
	c := Commit{
		Hash:      strings.TrimSpace(hash),
		ShortHash: strings.TrimSpace(short),
		Subject:   trimmed,
		Breaking:  breakBodyRE.MatchString(body),
	}
	if m := commitPattern.FindStringSubmatch(trimmed); m != nil {
		c.Type = strings.ToLower(m[1])
		c.Scope = strings.TrimSpace(m[2])
		if m[3] == "!" {
			c.Breaking = true
		}
		c.Subject = strings.TrimSpace(m[4])
	}
	return c
}

// IsReleasable reports whether the commit should trigger or appear in a release.
func (c Commit) IsReleasable() bool {
	if !allowedCommitTypes[c.Type] {
		return false
	}
	if c.Type == "chore" && c.Scope == "release" {
		return false
	}
	return true
}

// DetermineBump computes the highest bump implied by commits.
func DetermineBump(commits []Commit) Bump {
	bump := BumpNone
	for _, c := range commits {
		if !c.IsReleasable() {
			continue
		}
		if c.Breaking {
			return BumpMajor
		}
		if c.Type == "feat" {
			bump = BumpMinor
		} else if bump == BumpNone {
			bump = BumpPatch
		}
	}
	return bump
}

// ResolveTargetVersion honors a maintainer-edited VERSION on the release branch
// when it is valid SemVer on the same release track and strictly higher than both
// current and computed versions.
func ResolveTargetVersion(current, computed SemVer, branchVersionRaw string, wantPrerelease bool) SemVer {
	raw := strings.TrimSpace(branchVersionRaw)
	if raw == "" {
		return computed
	}
	bv, err := ParseSemVer(raw)
	if err != nil {
		return computed
	}
	if bv.HasPre != wantPrerelease {
		return computed
	}
	if CompareSemVer(bv, current) <= 0 || CompareSemVer(bv, computed) <= 0 {
		return computed
	}
	return bv
}

// FormatFallbackNotes returns GitHub's generated notes when they contain merged PR entries,
// or prepends a plain-Markdown commit summary when commits were pushed directly without PRs.
func FormatFallbackNotes(commits []Commit, generatedBody string) string {
	gen := strings.TrimSpace(generatedBody)
	if strings.Contains(gen, "## What's Changed") {
		return gen
	}

	var breaking, features, fixes, other []string
	for _, c := range commits {
		if !c.IsReleasable() {
			continue
		}
		line := formatCommitLine(c)
		switch {
		case c.Breaking:
			breaking = append(breaking, line)
		case c.Type == "feat":
			features = append(features, line)
		case c.Type == "fix":
			fixes = append(fixes, line)
		default:
			other = append(other, line)
		}
	}

	var b strings.Builder
	b.WriteString("## Changes\n")
	writeSection(&b, "Breaking Changes", breaking)
	writeSection(&b, "Features", features)
	writeSection(&b, "Fixes", fixes)
	writeSection(&b, "Other", other)

	if gen != "" {
		b.WriteString("\n")
		b.WriteString(gen)
		b.WriteString("\n")
	}
	return strings.TrimSpace(b.String())
}

// IsReleaseCommitSubject reports whether a commit subject matches this tool's release PR title format.
func IsReleaseCommitSubject(subject string) bool {
	return strings.HasPrefix(strings.TrimSpace(subject), "chore(release): v")
}

func formatCommitLine(c Commit) string {
	if c.Scope != "" {
		return fmt.Sprintf("- **%s:** %s (`%s`)", c.Scope, c.Subject, c.ShortHash)
	}
	return fmt.Sprintf("- %s (`%s`)", c.Subject, c.ShortHash)
}

func writeSection(b *strings.Builder, title string, items []string) {
	if len(items) == 0 {
		return
	}
	b.WriteString("\n### ")
	b.WriteString(title)
	b.WriteString("\n\n")
	for _, item := range items {
		b.WriteString(item)
		b.WriteString("\n")
	}
}

func cmpInt(a, b int) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	default:
		return 0
	}
}
