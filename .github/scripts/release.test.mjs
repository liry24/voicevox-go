import test from 'node:test'
import assert from 'node:assert/strict'
import {
  TIMETABLE_PLACEHOLDER,
  bumpBetween,
  compareSemver,
  determineBump,
  extractPreamble,
  formatChangelog,
  incVersion,
  isPrerelease,
  isReleaseWorthy,
  isSemver,
  isSupersededReleaseBranch,
  parseCommit,
  releaseBranchDrift,
  resolvePinnedVersion,
  stripPlaceholderTimetable,
  truncateBody,
} from './release-lib.mjs'

test('semver parsing and increment from 0.0.0 baseline', () => {
  assert.equal(isSemver('0.1.0'), true)
  assert.equal(isSemver('1.2.3-beta.0'), true)
  assert.equal(isSemver('v1.2.3'), false)

  assert.equal(incVersion('0.0.0', 'minor'), '0.1.0')
  assert.equal(incVersion('0.1.0', 'patch'), '0.1.1')
  assert.equal(incVersion('0.1.0', 'major'), '1.0.0')
  assert.equal(incVersion('0.1.0', 'minor', 'beta'), '0.2.0-beta.0')
  assert.equal(incVersion('0.2.0-beta.0', 'patch', 'beta'), '0.2.0-beta.1')
  assert.equal(incVersion('0.2.0-beta.1', 'patch'), '0.2.0')
  assert.equal(isPrerelease('0.2.0-beta.1'), true)
  assert.equal(compareSemver('0.2.0-beta.1', '0.2.0') < 0, true)
  assert.equal(bumpBetween('0.1.0', '0.2.0'), 'minor')
})

test('conventional commit parsing and bump determination', () => {
  const fix = parseCommit({ hash: 'abcdef1234567', message: 'fix(pool): guard TTL race (#12)' })
  const feat = parseCommit({ hash: '1234567abcdef', message: 'feat(server): add /v1/tts endpoint' })
  const breaking = parseCommit({
    hash: '9999999abcdef',
    message: 'refactor(core)!: change API',
    body: 'BREAKING CHANGE: drop old flag',
  })
  const releaseChore = parseCommit({ hash: '0000000abcdef', message: 'chore(release): v0.1.0' })

  assert.equal(isReleaseWorthy(fix), true)
  assert.equal(isReleaseWorthy(releaseChore), false)
  assert.deepEqual(fix.references, ['#12'])
  assert.equal(determineBump([fix]), 'patch')
  assert.equal(determineBump([fix, feat]), 'minor')
  assert.equal(determineBump([feat, breaking]), 'major')
})

test('pinned hand-edited version and superseded branch detection', () => {
  assert.equal(
    resolvePinnedVersion({
      headRef: 'release/v0.1.0',
      branchVersion: '0.2.0\n',
      currentVersion: '0.0.0',
      prerelease: false,
    }),
    '0.2.0',
  )
  assert.equal(
    resolvePinnedVersion({
      headRef: 'release/v0.1.0',
      branchVersion: '0.1.0\n',
      currentVersion: '0.0.0',
      prerelease: false,
    }),
    null,
  )
  assert.equal(
    isSupersededReleaseBranch('release/v0.1.1', { releaseBranch: 'release/v0.2.0', prerelease: false }),
    true,
  )
  // Prerelease branch is a separate track and must survive stable bumps.
  assert.equal(
    isSupersededReleaseBranch('release/v0.2.0-beta.0', { releaseBranch: 'release/v0.1.1', prerelease: false }),
    false,
  )
})

test('changelog formatting, preamble preservation, and drift detection', () => {
  const commits = [
    parseCommit({ hash: 'aaaaaaa111', message: 'feat(server): support opus output' }),
    parseCommit({ hash: 'bbbbbbb222', message: 'fix: handle empty text (#4)' }),
  ]
  const md = formatChangelog(commits, {
    owner: 'liry24',
    repo: 'voicevox-go',
    fromRef: 'v0.1.0',
    toRef: 'v0.2.0',
  })
  assert.match(md, /\[compare changes\]\(https:\/\/github\.com\/liry24\/voicevox-go\/compare\/v0\.1\.0\.\.\.v0\.2\.0\)/)
  assert.match(md, /### 🚀 Enhancements/)
  assert.match(md, /- \*\*server:\*\* support opus output/)
  assert.match(md, /### 🩹 Fixes/)
  assert.match(md, /- handle empty text \(#4\)/)

  const body = `> v0.2.0 is the next minor release.\n>\n${TIMETABLE_PLACEHOLDER}\n\n## 👉 Changelog\n\n${md}`
  assert.match(extractPreamble(body), /v0\.2\.0 is the next minor release/)
  assert.equal(stripPlaceholderTimetable(body).includes(TIMETABLE_PLACEHOLDER), false)
  assert.equal(truncateBody('a\nb\nc', 100), 'a\nb\nc')
  assert.match(truncateBody('a\n'.repeat(100), 120), /Changelog truncated/)

  assert.equal(
    releaseBranchDrift({
      divergence: { changed: new Set(['VERSION']), mergeBase: 'abc', behindBy: 0, commitMessages: ['v0.2.0'] },
      desiredContent: '0.2.0\n',
      branchContent: '0.2.0\n',
      baseTouched: false,
      commitMessages: ['v0.2.0'],
      expectedMessage: 'v0.2.0',
    }),
    null,
  )
})
