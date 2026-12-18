package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	releaseBranchStable     = "release/next"
	releaseBranchPrerelease = "release/prerelease"
	defaultVersionFile      = "VERSION"
	defaultPublishWorkflow  = "release.yml"
)

var errNotFound = errors.New("not found")

type ghClient struct {
	token string
	repo  string
	http  *http.Client
}

func newGHClient(token, repo string) *ghClient {
	return &ghClient{
		token: token,
		repo:  repo,
		http:  &http.Client{Timeout: 30 * time.Second},
	}
}

func (c *ghClient) do(method, path string, body any, out any) error {
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(data)
	}

	req, err := http.NewRequest(method, "https://api.github.com"+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")
	req.Header.Set("User-Agent", "voicevox-go-release-tool")
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("%s %s: %w", method, path, errNotFound)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("GitHub API %s %s -> %d: %s", method, path, resp.StatusCode, strings.TrimSpace(string(respBytes)))
	}
	if out != nil && len(bytes.TrimSpace(respBytes)) > 0 {
		if err := json.Unmarshal(respBytes, out); err != nil {
			return fmt.Errorf("decode response from %s %s: %w", method, path, err)
		}
	}
	return nil
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: release <pr|tag> [flags]")
		os.Exit(1)
	}
	var err error
	switch os.Args[1] {
	case "pr":
		err = runPR(os.Args[2:])
	case "tag":
		err = runTag(os.Args[2:])
	default:
		err = fmt.Errorf("unknown subcommand %q (expected pr or tag)", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func runPR(args []string) error {
	fs := flag.NewFlagSet("pr", flag.ContinueOnError)
	prerelease := fs.String("prerelease", "", "Optional prerelease identifier (e.g. beta, rc)")
	dryRun := fs.Bool("dry-run", false, "Print release plan without mutating GitHub state")
	if err := fs.Parse(args); err != nil {
		return err
	}

	pre := strings.TrimSpace(*prerelease)
	token := strings.TrimSpace(os.Getenv("GITHUB_TOKEN"))
	repo, err := resolveRepo(*dryRun)
	if err != nil {
		return err
	}
	if !*dryRun && token == "" {
		return errors.New("GITHUB_TOKEN is required")
	}

	baseBranch, err := gitOutput("rev-parse", "--abbrev-ref", "HEAD")
	if err != nil {
		return err
	}
	headSHA, err := gitOutput("rev-parse", "HEAD")
	if err != nil {
		return err
	}
	headSubject, err := gitOutput("log", "-1", "--format=%s", "HEAD")
	if err != nil {
		return err
	}

	gh := newGHClient(token, repo)
	if IsReleaseCommitSubject(headSubject) {
		fmt.Printf("HEAD (%s) is a release commit; skipping.\n", shortSHA(headSHA))
		return nil
	}
	if !*dryRun {
		mergedRelease, err := isMergedReleasePRCommit(gh, headSHA)
		if err == nil && mergedRelease {
			fmt.Printf("HEAD (%s) is a merged release PR; skipping.\n", shortSHA(headSHA))
			return nil
		}
	}

	latestTag, err := latestSemVerTag()
	if err != nil {
		return err
	}
	commits, err := commitsSince(latestTag)
	if err != nil {
		return err
	}
	bump := DetermineBump(commits)
	if bump == BumpNone {
		if latestTag == "" {
			fmt.Println("No releasable commits since repository root.")
		} else {
			fmt.Printf("No releasable commits since %s.\n", latestTag)
		}
		return nil
	}

	versionBytes, err := os.ReadFile(defaultVersionFile)
	if err != nil {
		return fmt.Errorf("read %s: %w", defaultVersionFile, err)
	}
	current, err := ParseSemVer(string(versionBytes))
	if err != nil {
		return fmt.Errorf("parse %s: %w", defaultVersionFile, err)
	}
	computed := current.Next(bump, pre)
	target := computed

	branch := releaseBranchStable
	if pre != "" {
		branch = releaseBranchPrerelease
	}

	var existingPR *openPR
	if !*dryRun {
		owner := strings.SplitN(repo, "/", 2)[0]
		existingPR, err = findOpenPR(gh, owner, branch, baseBranch)
		if err != nil {
			return err
		}
		if existingPR != nil {
			branchVerRaw, _ := fetchFileContent(gh, defaultVersionFile, branch)
			target = ResolveTargetVersion(current, computed, branchVerRaw, pre != "")
		}
		title := fmt.Sprintf("chore(release): v%s", target.String())
		if err := syncReleaseBranch(gh, baseBranch, branch, title, target.String()+"\n"); err != nil {
			return err
		}
	}

	var generatedBody string
	if token != "" {
		generatedBody, err = generateReleaseNotes(gh, "v"+target.String(), baseBranch, latestTag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "warning: generate-notes API failed (%v); using commit summary\n", err)
		}
	}

	notes := FormatFallbackNotes(commits, generatedBody)
	title := fmt.Sprintf("chore(release): v%s", target.String())

	if *dryRun {
		fmt.Printf("Current: %s -> Target: %s (%s)\n", current.String(), target.String(), bump.String())
		fmt.Printf("Branch: %s (base: %s)\n", branch, baseBranch)
		fmt.Printf("Title: %s\n\n%s\n", title, notes)
		return nil
	}

	if existingPR != nil {
		err = gh.do(http.MethodPatch, fmt.Sprintf("/repos/%s/pulls/%d", repo, existingPR.Number), map[string]any{
			"title": title,
			"body":  notes,
		}, nil)
		if err != nil {
			return err
		}
		fmt.Printf("Updated release PR #%d (%s)\n", existingPR.Number, title)
		return nil
	}

	var created struct {
		Number  int    `json:"number"`
		HTMLURL string `json:"html_url"`
	}
	err = gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/pulls", repo), map[string]any{
		"title": title,
		"head":  branch,
		"base":  baseBranch,
		"body":  notes,
		"draft": true,
	}, &created)
	if err != nil {
		return err
	}
	fmt.Printf("Created draft release PR #%d: %s\n", created.Number, created.HTMLURL)
	return nil
}

func runTag(args []string) error {
	fs := flag.NewFlagSet("tag", flag.ContinueOnError)
	if err := fs.Parse(args); err != nil {
		return err
	}

	token := strings.TrimSpace(os.Getenv("GITHUB_TOKEN"))
	if token == "" {
		return errors.New("GITHUB_TOKEN is required")
	}
	repo := strings.TrimSpace(os.Getenv("GITHUB_REPOSITORY"))
	if !strings.Contains(repo, "/") {
		return errors.New("GITHUB_REPOSITORY (owner/repo) is required")
	}

	versionBytes, err := os.ReadFile(defaultVersionFile)
	if err != nil {
		return fmt.Errorf("read %s: %w", defaultVersionFile, err)
	}
	ver, err := ParseSemVer(string(versionBytes))
	if err != nil {
		return fmt.Errorf("refusing to tag invalid %s: %w", defaultVersionFile, err)
	}
	tag := "v" + ver.String()

	gh := newGHClient(token, repo)
	if err := gh.do(http.MethodGet, fmt.Sprintf("/repos/%s/git/ref/tags/%s", repo, url.PathEscape(tag)), nil, nil); err == nil {
		return fmt.Errorf("refusing to tag: %s already exists on %s", tag, repo)
	} else if !errors.Is(err, errNotFound) {
		return err
	}

	sha, err := gitOutput("rev-parse", "HEAD")
	if err != nil {
		return err
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/git/refs", repo), map[string]string{
		"ref": "refs/tags/" + tag,
		"sha": sha,
	}, nil); err != nil {
		return err
	}

	notes := strings.TrimSpace(os.Getenv("PR_BODY"))
	if notes == "" {
		notes = fmt.Sprintf("Release %s", tag)
	}
	makeLatest := "true"
	if ver.HasPre {
		makeLatest = "false"
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/releases", repo), map[string]any{
		"tag_name":    tag,
		"name":        tag,
		"body":        notes,
		"prerelease":  ver.HasPre,
		"make_latest": makeLatest,
	}, nil); err != nil {
		return err
	}

	workflow := strings.TrimSpace(os.Getenv("PUBLISH_WORKFLOW"))
	if workflow == "" {
		workflow = defaultPublishWorkflow
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/actions/workflows/%s/dispatches", repo, url.PathEscape(workflow)), map[string]string{
		"ref": tag,
	}, nil); err != nil {
		return err
	}

	fmt.Printf("Tagged %s (%s), created release, and dispatched %s.\n", tag, shortSHA(sha), workflow)
	return nil
}

type openPR struct {
	Number int    `json:"number"`
	Title  string `json:"title"`
	Body   string `json:"body"`
}

func findOpenPR(gh *ghClient, owner, headBranch, baseBranch string) (*openPR, error) {
	q := url.Values{
		"state": {"open"},
		"head":  {owner + ":" + headBranch},
		"base":  {baseBranch},
	}
	var prs []openPR
	if err := gh.do(http.MethodGet, fmt.Sprintf("/repos/%s/pulls?%s", gh.repo, q.Encode()), nil, &prs); err != nil {
		return nil, err
	}
	if len(prs) == 0 {
		return nil, nil
	}
	return &prs[0], nil
}

func isMergedReleasePRCommit(gh *ghClient, sha string) (bool, error) {
	var prs []struct {
		MergedAt string `json:"merged_at"`
		Head     struct {
			Ref string `json:"ref"`
		} `json:"head"`
	}
	if err := gh.do(http.MethodGet, fmt.Sprintf("/repos/%s/commits/%s/pulls", gh.repo, sha), nil, &prs); err != nil {
		return false, err
	}
	for _, pr := range prs {
		if pr.MergedAt != "" && (pr.Head.Ref == releaseBranchStable || pr.Head.Ref == releaseBranchPrerelease) {
			return true, nil
		}
	}
	return false, nil
}

func fetchFileContent(gh *ghClient, path, ref string) (string, error) {
	var data struct {
		Encoding string `json:"encoding"`
		Content  string `json:"content"`
	}
	p := fmt.Sprintf("/repos/%s/contents/%s?ref=%s", gh.repo, url.PathEscape(path), url.QueryEscape(ref))
	if err := gh.do(http.MethodGet, p, nil, &data); err != nil {
		return "", err
	}
	if data.Encoding != "base64" {
		return "", fmt.Errorf("unexpected encoding %q for %s@%s", data.Encoding, path, ref)
	}
	cleaned := strings.ReplaceAll(data.Content, "\n", "")
	decoded, err := base64.StdEncoding.DecodeString(cleaned)
	if err != nil {
		return "", err
	}
	return string(decoded), nil
}

func syncReleaseBranch(gh *ghClient, base, branch, message, versionContent string) error {
	branchExists := true
	var cmp struct {
		BehindBy        int `json:"behind_by"`
		MergeBaseCommit struct {
			SHA string `json:"sha"`
		} `json:"merge_base_commit"`
		Files []struct {
			Filename string `json:"filename"`
		} `json:"files"`
	}
	cmpPath := fmt.Sprintf("/repos/%s/compare/%s...%s", gh.repo, url.PathEscape(base), url.PathEscape(branch))
	if err := gh.do(http.MethodGet, cmpPath, nil, &cmp); err != nil {
		if !errors.Is(err, errNotFound) {
			return err
		}
		branchExists = false
	}

	if branchExists {
		currentBranchVer, err := fetchFileContent(gh, defaultVersionFile, branch)
		if err != nil && !errors.Is(err, errNotFound) {
			return err
		}
		baseTouchedVersion := false
		if cmp.BehindBy > 0 && cmp.MergeBaseCommit.SHA != "" {
			var baseCmp struct {
				Files []struct {
					Filename string `json:"filename"`
				} `json:"files"`
			}
			basePath := fmt.Sprintf("/repos/%s/compare/%s...%s", gh.repo, cmp.MergeBaseCommit.SHA, url.PathEscape(base))
			if err := gh.do(http.MethodGet, basePath, nil, &baseCmp); err == nil {
				for _, f := range baseCmp.Files {
					if f.Filename == defaultVersionFile {
						baseTouchedVersion = true
						break
					}
				}
			}
		}
		onlyVersionChanged := len(cmp.Files) == 1 && cmp.Files[0].Filename == defaultVersionFile
		if onlyVersionChanged && strings.TrimSpace(currentBranchVer) == strings.TrimSpace(versionContent) && !baseTouchedVersion {
			fmt.Printf("Branch %s is already up to date.\n", branch)
			return nil
		}
	}

	var baseInfo struct {
		Commit struct {
			SHA string `json:"sha"`
		} `json:"commit"`
	}
	if err := gh.do(http.MethodGet, fmt.Sprintf("/repos/%s/branches/%s", gh.repo, url.PathEscape(base)), nil, &baseInfo); err != nil {
		return err
	}
	var baseCommit struct {
		Tree struct {
			SHA string `json:"sha"`
		} `json:"tree"`
	}
	if err := gh.do(http.MethodGet, fmt.Sprintf("/repos/%s/git/commits/%s", gh.repo, baseInfo.Commit.SHA), nil, &baseCommit); err != nil {
		return err
	}

	var blob struct {
		SHA string `json:"sha"`
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/git/blobs", gh.repo), map[string]string{
		"content":  base64.StdEncoding.EncodeToString([]byte(versionContent)),
		"encoding": "base64",
	}, &blob); err != nil {
		return err
	}

	var tree struct {
		SHA string `json:"sha"`
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/git/trees", gh.repo), map[string]any{
		"base_tree": baseCommit.Tree.SHA,
		"tree": []map[string]string{
			{"path": defaultVersionFile, "mode": "100644", "type": "blob", "sha": blob.SHA},
		},
	}, &tree); err != nil {
		return err
	}

	var commit struct {
		SHA string `json:"sha"`
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/git/commits", gh.repo), map[string]any{
		"message": message,
		"tree":    tree.SHA,
		"parents": []string{baseInfo.Commit.SHA},
	}, &commit); err != nil {
		return err
	}

	if branchExists {
		return gh.do(http.MethodPatch, fmt.Sprintf("/repos/%s/git/refs/heads/%s", gh.repo, url.PathEscape(branch)), map[string]any{
			"sha":   commit.SHA,
			"force": true,
		}, nil)
	}
	return gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/git/refs", gh.repo), map[string]string{
		"ref": "refs/heads/" + branch,
		"sha": commit.SHA,
	}, nil)
}

func generateReleaseNotes(gh *ghClient, tagName, targetCommitish, previousTag string) (string, error) {
	payload := map[string]string{
		"tag_name":         tagName,
		"target_commitish": targetCommitish,
	}
	if previousTag != "" {
		payload["previous_tag_name"] = previousTag
	}
	var resp struct {
		Body string `json:"body"`
	}
	if err := gh.do(http.MethodPost, fmt.Sprintf("/repos/%s/releases/generate-notes", gh.repo), payload, &resp); err != nil {
		return "", err
	}
	return resp.Body, nil
}

func latestSemVerTag() (string, error) {
	out, err := gitOutput("tag", "-l", "v*")
	if err != nil {
		return "", err
	}
	if out == "" {
		return "", nil
	}
	type tagged struct {
		name string
		ver  SemVer
	}
	var list []tagged
	for _, line := range strings.Split(out, "\n") {
		name := strings.TrimSpace(line)
		if !strings.HasPrefix(name, "v") {
			continue
		}
		v, err := ParseSemVer(name[1:])
		if err != nil {
			continue
		}
		list = append(list, tagged{name: name, ver: v})
	}
	if len(list) == 0 {
		return "", nil
	}
	sort.Slice(list, func(i, j int) bool {
		return CompareSemVer(list[i].ver, list[j].ver) > 0
	})
	return list[0].name, nil
}

func commitsSince(tag string) ([]Commit, error) {
	rng := "HEAD"
	if tag != "" {
		rng = tag + "..HEAD"
	}
	out, err := gitOutput("log", rng, "--format=%H%x1f%s%x1f%b%x1e")
	if err != nil {
		return nil, err
	}
	if out == "" {
		return nil, nil
	}
	var commits []Commit
	for _, rec := range strings.Split(out, "\x1e") {
		rec = strings.TrimSpace(rec)
		if rec == "" {
			continue
		}
		parts := strings.SplitN(rec, "\x1f", 3)
		hash, subject, body := parts[0], "", ""
		if len(parts) > 1 {
			subject = parts[1]
		}
		if len(parts) > 2 {
			body = parts[2]
		}
		commits = append(commits, ParseCommit(hash, subject, body))
	}
	return commits, nil
}

func resolveRepo(dryRun bool) (string, error) {
	repo := strings.TrimSpace(os.Getenv("GITHUB_REPOSITORY"))
	if strings.Contains(repo, "/") {
		return repo, nil
	}
	if !dryRun {
		return "", errors.New("GITHUB_REPOSITORY (owner/repo) is required")
	}
	remote, err := gitOutput("remote", "get-url", "origin")
	if err != nil {
		return "", errors.New("GITHUB_REPOSITORY is unset and origin remote could not be read")
	}
	if parsed, ok := parseGitHubRepoURL(remote); ok {
		return parsed, nil
	}
	return "", fmt.Errorf("cannot parse owner/repo from origin URL %q", remote)
}

func parseGitHubRepoURL(remote string) (string, bool) {
	r := strings.TrimSpace(remote)
	r = strings.TrimSuffix(r, ".git")
	if strings.HasPrefix(r, "git@github.com:") {
		slug := strings.TrimPrefix(r, "git@github.com:")
		if strings.Count(slug, "/") == 1 {
			return slug, true
		}
	}
	u, err := url.Parse(r)
	if err == nil && strings.EqualFold(u.Host, "github.com") {
		slug := strings.Trim(filepath.ToSlash(u.Path), "/")
		if strings.Count(slug, "/") == 1 {
			return slug, true
		}
	}
	return "", false
}

func gitOutput(args ...string) (string, error) {
	cmd := exec.Command("git", args...)
	out, err := cmd.Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return "", fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(exitErr.Stderr)))
		}
		return "", fmt.Errorf("git %s: %w", strings.Join(args, " "), err)
	}
	return strings.TrimSpace(string(out)), nil
}

func shortSHA(sha string) string {
	if len(sha) > 7 {
		return sha[:7]
	}
	return sha
}
