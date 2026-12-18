// Opens or updates a draft `release/vX.Y.Z` pull request from Conventional Commits
// since the latest `v*` tag, bumping the root `VERSION` file (uppt-style workflow).

import process from 'node:process'
import { execFileSync } from 'node:child_process'
import { Buffer } from 'node:buffer'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import {
  TIMETABLE_PLACEHOLDER,
  bumpBetween,
  compareSemver,
  determineBump,
  extractPreamble,
  formatChangelog,
  formatContributorsSection,
  incVersion,
  isPrerelease,
  isReleaseWorthy,
  isSemver,
  isSupersededReleaseBranch,
  parseCommit,
  prereleaseIdentifier,
  releaseBranchDrift,
  resolvePinnedVersion,
  setPrNotes,
  truncateBody,
} from './release-lib.mjs'

const MAX_BUFFER = 64 * 1024 * 1024

function git(...args) {
  return execFileSync('git', args, { encoding: 'utf8', maxBuffer: MAX_BUFFER }).trim()
}

function getAllTags() {
  const out = git('tag', '--list', 'v*', '--sort=-creatordate')
  return out ? out.split(/\r?\n/).map((s) => s.trim()).filter(Boolean) : []
}

function getLatestVersionTag() {
  const tags = getAllTags().filter((t) => isSemver(t.slice(1)))
  tags.sort((a, b) => compareSemver(b.slice(1), a.slice(1)))
  return tags[0] ?? null
}

function getCommitsSince(tag) {
  const range = tag ? `${tag}..HEAD` : 'HEAD'
  const raw = git('log', range, '--format=%H%x1f%s%x1f%b%x1f%an%x1f%ae%x1e')
  if (!raw) return []
  return raw
    .split('\x1e')
    .map((entry) => entry.trim())
    .filter(Boolean)
    .map((entry) => {
      const [hash = '', message = '', body = '', authorName = '', authorEmail = ''] = entry.split('\x1f')
      return parseCommit({ hash, message, body, authorName, authorEmail })
    })
}

async function gh(path, rest = {}) {
  const token = process.env.GITHUB_TOKEN
  const res = await fetch(`https://api.github.com${path}`, {
    ...rest,
    headers: {
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      'User-Agent': 'voicevox-go-release-pr',
      ...(rest.body ? { 'Content-Type': 'application/json' } : {}),
      ...(rest.headers ?? {}),
    },
  })
  if (!res.ok) {
    throw new Error(`GitHub ${rest.method || 'GET'} ${path} -> ${res.status} ${res.statusText}: ${await res.text()}`)
  }
  const text = await res.text()
  return text ? JSON.parse(text) : undefined
}

function getRepo() {
  const full = process.env.GITHUB_REPOSITORY
  if (!full || !full.includes('/')) {
    throw new Error('GITHUB_REPOSITORY ("owner/repo") is required')
  }
  const [owner, repo] = full.split('/')
  return { owner, repo }
}

async function isReleaseMergeCommit(repo, sha) {
  try {
    const prs = await gh(`/repos/${repo.owner}/${repo.repo}/commits/${sha}/pulls`)
    return prs.some((pr) => pr.merged_at && pr.head?.ref?.startsWith('release/v'))
  } catch {
    return false
  }
}

async function getFileContent(repo, path, ref) {
  try {
    const data = await gh(`/repos/${repo.owner}/${repo.repo}/contents/${encodeURIComponent(path)}?ref=${encodeURIComponent(ref)}`)
    if (data.encoding !== 'base64' || typeof data.content !== 'string') return null
    return Buffer.from(data.content, 'base64').toString('utf8')
  } catch (err) {
    if (err instanceof Error && /-> 404\b/.test(err.message)) return null
    throw err
  }
}

async function listOpenPRs(repo, baseBranch) {
  const prs = []
  for (let page = 1; ; page++) {
    const batch = await gh(
      `/repos/${repo.owner}/${repo.repo}/pulls?state=open&sort=created&direction=desc&per_page=100&page=${page}&base=${encodeURIComponent(baseBranch)}`,
    )
    prs.push(...batch)
    if (batch.length < 100) return prs
  }
}

async function findTrackReleasePR(repo, { baseBranch, prerelease }) {
  const prs = await listOpenPRs(repo, baseBranch)
  const sameRepo = `${repo.owner}/${repo.repo}`
  const pr = prs
    .filter((item) =>
      item.head?.repo?.full_name === sameRepo &&
      item.base?.ref === baseBranch &&
      item.head.ref.startsWith('release/v') &&
      item.head.ref.slice('release/v'.length).includes('-') === Boolean(prerelease),
    )
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0]
  return pr ? { number: pr.number, head: pr.head.ref } : undefined
}

async function closeSupersededPRs(repo, baseBranch, opts) {
  let seedPreamble = null
  const openPRs = await listOpenPRs(repo, baseBranch)
  const sameRepo = `${repo.owner}/${repo.repo}`
  const stale = openPRs
    .filter((pr) =>
      pr.head?.repo?.full_name === sameRepo &&
      pr.base?.ref === baseBranch &&
      isSupersededReleaseBranch(pr.head.ref, opts),
    )
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at))

  for (const pr of stale) {
    console.log(`Closing superseded release PR #${pr.number} (${pr.head.ref})`)
    const preamble = extractPreamble(pr.body)
    if (preamble && !seedPreamble) seedPreamble = preamble
    await gh(`/repos/${repo.owner}/${repo.repo}/pulls/${pr.number}`, {
      method: 'PATCH',
      body: JSON.stringify({ state: 'closed' }),
    })
    try {
      await gh(`/repos/${repo.owner}/${repo.repo}/git/refs/heads/${pr.head.ref}`, { method: 'DELETE' })
    } catch (err) {
      console.warn(`Could not delete branch ${pr.head.ref}:`, err)
    }
  }
  return seedPreamble
}

async function syncReleaseBranch(repo, { base, branch, message, versionContent }) {
  let divergence = null
  try {
    const cmp = await gh(`/repos/${repo.owner}/${repo.repo}/compare/${encodeURIComponent(base)}...${encodeURIComponent(branch)}`)
    divergence = {
      changed: new Set((cmp.files ?? []).map((f) => f.filename)),
      mergeBase: cmp.merge_base_commit.sha,
      behindBy: cmp.behind_by,
      commitMessages: cmp.commits?.map((c) => c.commit.message),
    }
  } catch (err) {
    if (!(err instanceof Error) || !/-> 404\b/.test(err.message)) throw err
  }

  let branchContent = null
  let baseTouched = false
  if (divergence) {
    branchContent = await getFileContent(repo, 'VERSION', branch)
    if (divergence.behindBy > 0) {
      const baseCmp = await gh(`/repos/${repo.owner}/${repo.repo}/compare/${divergence.mergeBase}...${encodeURIComponent(base)}`)
      baseTouched = (baseCmp.files ?? []).some((f) => f.filename === 'VERSION')
    }
  }

  const drift = releaseBranchDrift({
    divergence,
    desiredContent: versionContent,
    branchContent,
    baseTouched,
    commitMessages: divergence?.commitMessages,
    expectedMessage: message,
  })
  if (!drift) {
    console.log(`Branch ${branch} already carries the release plan; leaving it untouched.`)
    return true
  }

  const others = [...(divergence?.changed ?? [])].filter((f) => f !== 'VERSION')
  if (others.length) {
    console.log(`::warning::Cannot rebuild ${branch} (${drift}) without discarding extra changes to ${others.join(', ')}.`)
    return false
  }

  console.log(`Rebuilding ${branch} on ${base}: ${drift}`)
  const baseInfo = await gh(`/repos/${repo.owner}/${repo.repo}/branches/${encodeURIComponent(base)}`)
  const baseSha = baseInfo.commit.sha
  const baseCommit = await gh(`/repos/${repo.owner}/${repo.repo}/git/commits/${baseSha}`)

  const blob = await gh(`/repos/${repo.owner}/${repo.repo}/git/blobs`, {
    method: 'POST',
    body: JSON.stringify({
      content: Buffer.from(versionContent, 'utf8').toString('base64'),
      encoding: 'base64',
    }),
  })
  const tree = await gh(`/repos/${repo.owner}/${repo.repo}/git/trees`, {
    method: 'POST',
    body: JSON.stringify({
      base_tree: baseCommit.tree.sha,
      tree: [{ path: 'VERSION', mode: '100644', type: 'blob', sha: blob.sha }],
    }),
  })
  const commit = await gh(`/repos/${repo.owner}/${repo.repo}/git/commits`, {
    method: 'POST',
    body: JSON.stringify({ message, tree: tree.sha, parents: [baseSha] }),
  })

  if (divergence) {
    await gh(`/repos/${repo.owner}/${repo.repo}/git/refs/heads/${branch}`, {
      method: 'PATCH',
      body: JSON.stringify({ sha: commit.sha, force: true }),
    })
  } else {
    await gh(`/repos/${repo.owner}/${repo.repo}/git/refs`, {
      method: 'POST',
      body: JSON.stringify({ ref: `refs/heads/${branch}`, sha: commit.sha }),
    })
  }
  return true
}

async function getContributors(commits, repo, cutoff) {
  const out = []
  const seenEmails = new Set()
  const seenUsers = new Set()

  for (const commit of commits) {
    if (commit.author.name === 'renovate[bot]' || commit.author.name.endsWith('[bot]')) continue
    if (seenEmails.has(commit.author.email)) continue
    seenEmails.add(commit.author.email)

    let login
    try {
      const data = await gh(`/repos/${repo.owner}/${repo.repo}/commits/${commit.shortHash}`)
      login = data.author?.login
    } catch {
      continue
    }
    if (!login || seenUsers.has(login)) continue
    seenUsers.add(login)

    let isFirstTime = true
    if (cutoff) {
      try {
        const prior = await gh(
          `/repos/${repo.owner}/${repo.repo}/commits?author=${encodeURIComponent(login)}&until=${encodeURIComponent(cutoff)}&per_page=1`,
        )
        isFirstTime = prior.length === 0
      } catch {
        isFirstTime = false
      }
    }
    out.push({ name: commit.author.name, username: login, isFirstTime })
  }
  return out
}

async function findOpenPR(repo, branch) {
  const existing = await gh(`/repos/${repo.owner}/${repo.repo}/pulls?head=${encodeURIComponent(`${repo.owner}:${branch}`)}&state=open`)
  return existing[0]
}

async function upsertReleasePR(repo, { currentPR, title, head, base, body }) {
  const truncated = truncateBody(body)
  if (currentPR) {
    await gh(`/repos/${repo.owner}/${repo.repo}/pulls/${currentPR.number}`, {
      method: 'PATCH',
      body: JSON.stringify({ title, body: truncated }),
    })
    console.log(`Updated release PR #${currentPR.number} (${title})`)
  } else {
    const created = await gh(`/repos/${repo.owner}/${repo.repo}/pulls`, {
      method: 'POST',
      body: JSON.stringify({ title, head, base, body: truncated, draft: true }),
    })
    console.log(`Created draft release PR #${created.number}: ${created.html_url}`)
  }
}

export async function main() {
  const dryRun = Boolean(process.env.DRY_RUN)
  const repo = getRepo()
  const baseBranch = git('rev-parse', '--abbrev-ref', 'HEAD')

  const headSha = git('rev-parse', 'HEAD')
  if (!dryRun && await isReleaseMergeCommit(repo, headSha)) {
    console.log(`HEAD (${headSha.slice(0, 7)}) is a merged release PR; skipping.`)
    return
  }

  const latestTag = getLatestVersionTag()
  const commits = getCommitsSince(latestTag).filter(isReleaseWorthy)
  if (!commits.length) {
    console.log('No release-worthy commits since', latestTag ?? 'repo root')
    return
  }

  const versionPath = resolve(process.cwd(), 'VERSION')
  const currentVersion = readFileSync(versionPath, 'utf8').trim()
  if (!isSemver(currentVersion)) {
    throw new Error(`VERSION file must contain valid semver, got "${currentVersion}"`)
  }

  const prerelease = process.env.PRERELEASE?.trim() || undefined
  const computedVersion = incVersion(currentVersion, determineBump(commits), prerelease)

  let pinned = null
  if (process.env.GITHUB_TOKEN || !dryRun) {
    const trackPR = await findTrackReleasePR(repo, { baseBranch, prerelease: Boolean(prerelease) })
    if (trackPR) {
      const branchVersion = await getFileContent(repo, 'VERSION', trackPR.head)
      const version = resolvePinnedVersion({
        headRef: trackPR.head,
        branchVersion,
        currentVersion,
        prerelease: Boolean(prerelease),
        identifier: prerelease ?? '',
      })
      if (version) pinned = { version, pr: trackPR }
    }
  }

  const newVersion = pinned?.version ?? computedVersion
  const title = `v${newVersion}`
  const bump = pinned ? bumpBetween(currentVersion, newVersion) : determineBump(commits)
  const releaseBranch = pinned?.pr.head ?? `release/v${newVersion}`

  console.log(`Current: ${currentVersion} -> ${newVersion} (${bump}${pinned ? `, pinned on #${pinned.pr.number}` : ''})`)
  console.log(`Base branch: ${baseBranch}, Release branch: ${releaseBranch}, Commits: ${commits.length}`)

  let seedPreamble = null
  if (!dryRun) {
    if (!process.env.GITHUB_TOKEN) throw new Error('GITHUB_TOKEN is required')
    seedPreamble = await closeSupersededPRs(repo, baseBranch, {
      releaseBranch,
      prerelease: Boolean(prerelease),
    })
    const synced = await syncReleaseBranch(repo, {
      base: baseBranch,
      branch: releaseBranch,
      message: title,
      versionContent: `${newVersion}\n`,
    })
    if (!synced) {
      console.log(`::warning::Leaving ${releaseBranch} unchanged until extra branch commits are reconciled.`)
      return
    }
  }

  const cutoff = latestTag ? git('log', '-1', '--format=%aI', `refs/tags/${latestTag}`) : null
  const contributors = await getContributors(commits, repo, cutoff)
  const changelog = formatChangelog(commits, {
    owner: repo.owner,
    repo: repo.repo,
    fromRef: latestTag,
    toRef: `v${newVersion}`,
  })

  const currentPR = dryRun ? undefined : await findOpenPR(repo, releaseBranch)
  const intro = `> v${newVersion} is the next ${bump} release.`
  const currentPreamble = extractPreamble(currentPR?.body)
  const existingPreamble = (currentPreamble || seedPreamble)?.replace(
    /^> v\S+ is the next (?:major|minor|patch) release\.$/m,
    intro,
  )
  const preamble = setPrNotes(
    existingPreamble || `${intro}\n>\n${TIMETABLE_PLACEHOLDER}`,
    '',
    false,
  )

  const body = [
    preamble,
    '',
    '## 👉 Changelog',
    '',
    changelog,
    '',
    ...formatContributorsSection(contributors),
  ].join('\n').trimEnd()

  if (dryRun) {
    console.log('\n--- DRY RUN: PR body ---\n')
    console.log(body)
    return
  }

  await upsertReleasePR(repo, { currentPR, title, head: releaseBranch, base: baseBranch, body })
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
