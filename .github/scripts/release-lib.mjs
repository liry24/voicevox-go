// Pure Conventional Commits, SemVer bump, changelog rendering, and release-PR helpers
// modeled directly on danielroe/uppt for Go/VERSION repositories.

export const TYPE_TITLES = {
  feat: '🚀 Enhancements',
  perf: '🔥 Performance',
  fix: '🩹 Fixes',
  refactor: '💅 Refactors',
  docs: '📖 Documentation',
  build: '📦 Build',
  chore: '🏡 Chore',
  test: '✅ Tests',
  style: '🎨 Styles',
  ci: '🤖 CI',
  revert: '⏪ Reverts',
}

export const KNOWN_TYPES = new Set(Object.keys(TYPE_TITLES))

export const TIMETABLE_PLACEHOLDER = '> **Timetable**: to be announced.'

const PR_NOTES_START = '<!-- uppt:pr-notes:start -->'
const PR_NOTES_END = '<!-- uppt:pr-notes:end -->'
const PR_NOTES_RE = /\n*<!-- uppt:pr-notes:start -->[\s\S]*?<!-- uppt:pr-notes:end -->\n*/

const SEMVER_RE = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*)?$/

export function isSemver(version) {
  return SEMVER_RE.test(version.trim())
}

export function isPrerelease(version) {
  const m = version.trim().match(SEMVER_RE)
  return Boolean(m?.[4])
}

export function prereleaseIdentifier(version) {
  const m = version.trim().match(SEMVER_RE)
  if (!m?.[4]) return ''
  const dot = m[4].indexOf('.')
  return dot === -1 ? m[4] : m[4].slice(0, dot)
}

export function compareSemver(a, b) {
  const parse = (v) => {
    const m = v.trim().match(SEMVER_RE)
    if (!m) throw new Error(`Invalid semver: "${v}"`)
    return {
      major: Number(m[1]),
      minor: Number(m[2]),
      patch: Number(m[3]),
      pre: m[4] ? m[4].split('.') : [],
    }
  }
  const pa = parse(a)
  const pb = parse(b)
  for (const k of ['major', 'minor', 'patch']) {
    if (pa[k] !== pb[k]) return pa[k] - pb[k]
  }
  if (pa.pre.length === 0 && pb.pre.length === 0) return 0
  if (pa.pre.length === 0) return 1
  if (pb.pre.length === 0) return -1
  const len = Math.max(pa.pre.length, pb.pre.length)
  for (let i = 0; i < len; i++) {
    const ia = pa.pre[i]
    const ib = pb.pre[i]
    if (ia === undefined) return -1
    if (ib === undefined) return 1
    const na = /^\d+$/.test(ia)
    const nb = /^\d+$/.test(ib)
    if (na && nb) {
      const diff = Number(ia) - Number(ib)
      if (diff !== 0) return diff
    } else if (na !== nb) {
      return na ? -1 : 1
    } else if (ia !== ib) {
      return ia < ib ? -1 : 1
    }
  }
  return 0
}

export function incVersion(current, bump, prerelease) {
  const m = current.trim().match(SEMVER_RE)
  if (!m) throw new Error(`Invalid current semver: "${current}"`)
  let major = Number(m[1])
  let minor = Number(m[2])
  let patch = Number(m[3])
  const currentPre = m[4]

  if (!prerelease) {
    // Graduate a prerelease directly to its stable version when prerelease is unset.
    if (currentPre) return `${major}.${minor}.${patch}`
    if (bump === 'major') return `${major + 1}.0.0`
    if (bump === 'minor') return `${major}.${minor + 1}.0`
    return `${major}.${minor}.${patch + 1}`
  }

  if (currentPre) {
    const dot = currentPre.indexOf('.')
    const head = dot === -1 ? currentPre : currentPre.slice(0, dot)
    const tail = dot === -1 ? '' : currentPre.slice(dot + 1)
    if (head === prerelease && /^\d+$/.test(tail)) {
      return `${major}.${minor}.${patch}-${prerelease}.${Number(tail) + 1}`
    }
    return `${major}.${minor}.${patch}-${prerelease}.0`
  }

  if (bump === 'major') major += 1
  else if (bump === 'minor') minor += 1
  else patch += 1

  if (bump === 'major') {
    minor = 0
    patch = 0
  } else if (bump === 'minor') {
    patch = 0
  }
  return `${major}.${minor}.${patch}-${prerelease}.0`
}

export function bumpBetween(from, to) {
  const core = (v) => v.split(/[-+]/)[0].split('.').map(Number)
  const [a, b] = [core(from), core(to)]
  if (a[0] !== b[0]) return 'major'
  if (a[1] !== b[1]) return 'minor'
  return 'patch'
}

/**
 * Parse a git commit record (`hash`, `message`, `body`, `authorName`, `authorEmail`).
 */
export function parseCommit({ hash, message, body = '', authorName = '', authorEmail = '' }) {
  const shortHash = hash.slice(0, 7)
  const match = message.match(/^([a-zA-Z]+)(?:\(([^)]*)\))?(!)?:\s*(.+)$/)
  const type = match ? match[1].toLowerCase() : ''
  const scope = match?.[2]?.trim() ?? ''
  const bang = Boolean(match?.[3])
  const description = match ? match[4].trim() : message.trim()

  const isBreaking = bang || /(?:^|\n)BREAKING[- ]CHANGE:\s/i.test(body)
  const refs = new Set()
  for (const m of `${message}\n${body}`.matchAll(/(?:^|[\s(])(#\d+)\b/g)) {
    refs.add(m[1])
  }

  return {
    hash,
    shortHash,
    message,
    type,
    scope,
    description,
    isBreaking,
    author: { name: authorName, email: authorEmail },
    references: [...refs],
  }
}

export function isReleaseWorthy(commit) {
  if (!commit.type || !KNOWN_TYPES.has(commit.type)) return false
  if (commit.type === 'chore' && commit.scope === 'release') return false
  return true
}

export function determineBump(commits) {
  let bump = 'patch'
  for (const c of commits) {
    if (c.isBreaking) return 'major'
    if (c.type === 'feat') bump = 'minor'
  }
  return bump
}

export function resolvePinnedVersion({ headRef, branchVersion, currentVersion, prerelease, identifier }) {
  if (!headRef.startsWith('release/v')) return null
  const nameVersion = headRef.slice('release/v'.length)
  if (identifier !== undefined && identifier !== '' && prereleaseIdentifier(nameVersion) !== identifier) {
    return null
  }
  const trimmed = branchVersion?.trim()
  if (!trimmed || trimmed === nameVersion) return null
  if (!isSemver(trimmed)) return null
  if (compareSemver(trimmed, currentVersion) <= 0) return null
  if (isPrerelease(trimmed) !== Boolean(prerelease)) return null
  return trimmed
}

export function isSupersededReleaseBranch(headRef, { releaseBranch, prerelease }) {
  if (headRef === releaseBranch) return false
  if (!headRef.startsWith('release/v')) return false
  const isPrereleaseBranch = headRef.slice('release/v'.length).includes('-')
  return isPrereleaseBranch === Boolean(prerelease)
}

export function extractPreamble(body) {
  if (!body) return null
  const match = body.match(/^## 👉 .*$/m)
  const preamble = (match ? body.slice(0, match.index) : body).trim()
  return preamble || null
}

export function stripPlaceholderTimetable(body) {
  return body
    .replaceAll(`\n>\n${TIMETABLE_PLACEHOLDER}`, '')
    .replaceAll(`\n${TIMETABLE_PLACEHOLDER}`, '')
}

export function setPrNotes(body, notes, append = false) {
  const block = notes && `${PR_NOTES_START}\n${notes}\n${PR_NOTES_END}`
  if (!PR_NOTES_RE.test(body)) return append && block ? `${body}\n\n${block}` : body
  return body.replace(PR_NOTES_RE, (match, offset) => {
    const before = offset > 0 ? '\n\n' : ''
    const after = offset + match.length < body.length ? '\n\n' : ''
    if (block) return before + block + after
    return before && after ? '\n\n' : ''
  })
}

export function stripPrNotes(body) {
  return setPrNotes(body, '')
}

export function truncateBody(body, limit = 65536) {
  if (body.length <= limit) return body
  const notice = "\n\n_Changelog truncated: it exceeded GitHub's 65536 character limit._"
  const budget = limit - notice.length
  const cut = body.slice(0, budget)
  const lastBreak = cut.lastIndexOf('\n')
  return (lastBreak > 0 ? cut.slice(0, lastBreak) : cut).trimEnd() + notice
}

export function formatChangelog(commits, { owner, repo, fromRef, toRef }) {
  const grouped = new Map()
  for (const c of commits) {
    if (!isReleaseWorthy(c)) continue
    const list = grouped.get(c.type) ?? []
    list.push(c)
    grouped.set(c.type, list)
  }

  const lines = []
  if (fromRef) {
    lines.push(`[compare changes](https://github.com/${owner}/${repo}/compare/${fromRef}...${toRef})`, '')
  }

  const commitUrl = (sha) => `https://github.com/${owner}/${repo}/commit/${sha}`

  for (const type of KNOWN_TYPES) {
    const items = grouped.get(type)
    if (!items?.length) continue
    lines.push(`### ${TYPE_TITLES[type]}`, '')
    for (const c of items) {
      const scope = c.scope ? `**${c.scope}:** ` : ''
      const breaking = c.isBreaking ? '⚠️  ' : ''
      const trailer = c.references.length
        ? ` (${c.references.join(', ')})`
        : ` ([\`${c.shortHash}\`](${commitUrl(c.shortHash)}))`
      lines.push(`- ${breaking}${scope}${c.description}${trailer}`)
    }
    lines.push('')
  }
  return lines.join('\n').trim()
}

export function formatContributorsSection(contributors) {
  if (!contributors.length) return []
  const newContributors = contributors.filter((c) => c.isFirstTime)
  const lines = []
  if (newContributors.length) {
    lines.push('### 🎉 New Contributors', '')
    for (const c of newContributors) {
      lines.push(`- ${c.name} (@${c.username})`)
    }
    lines.push('')
  }
  lines.push('### ❤️ Contributors', '')
  for (const c of contributors) {
    lines.push(`- ${c.name} (@${c.username})`)
  }
  return lines
}

export function releaseBranchDrift({ divergence, desiredContent, branchContent, baseTouched, commitMessages, expectedMessage }) {
  if (!divergence) return 'branch does not exist'
  if (!divergence.changed.has('VERSION') || divergence.changed.size !== 1) {
    return `branch changes ${[...divergence.changed].join(', ') || 'nothing'}, expected only VERSION`
  }
  if ((branchContent ?? '').trim() !== desiredContent.trim()) {
    return 'VERSION differs from the plan'
  }
  if (baseTouched) {
    return 'base has since changed VERSION'
  }
  if (expectedMessage && commitMessages?.length === 1 && commitMessages[0] !== expectedMessage) {
    return 'commit message differs from the plan'
  }
  return null
}
