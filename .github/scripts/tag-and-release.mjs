// Tags the merged release PR commit, creates a GitHub Release from the PR body,
// and dispatches the publish workflow on the new tag (uppt-style workflow).

import process from 'node:process'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { isPrerelease, isSemver, stripPlaceholderTimetable, stripPrNotes } from './release-lib.mjs'

function run(cmd, args, env = {}) {
  execFileSync(cmd, args, { stdio: 'inherit', env: { ...process.env, ...env } })
}

function capture(cmd, args, env = {}) {
  return execFileSync(cmd, args, { encoding: 'utf8', env: { ...process.env, ...env } }).trim()
}

function tagExists(repo, tag, env) {
  try {
    const out = execFileSync(
      'gh',
      ['api', '-H', 'Accept: application/vnd.github+json', `/repos/${repo}/git/ref/tags/${tag}`],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, ...env } },
    )
    return Boolean(out.trim())
  } catch {
    return false
  }
}

export function main() {
  const token = process.env.GITHUB_TOKEN
  if (!token) throw new Error('GITHUB_TOKEN is required')
  const repo = process.env.GITHUB_REPOSITORY
  if (!repo || !repo.includes('/')) throw new Error('GITHUB_REPOSITORY is required')

  const version = readFileSync(resolve(process.cwd(), 'VERSION'), 'utf8').trim()
  if (!isSemver(version)) {
    throw new Error(`Refusing to tag: VERSION "${version}" is not strict semver`)
  }
  const tag = `v${version}`
  const ghEnv = { GH_TOKEN: token }

  if (tagExists(repo, tag, ghEnv)) {
    throw new Error(`Refusing to tag: ${tag} already exists on ${repo}.`)
  }

  const sha = capture('git', ['rev-parse', 'HEAD'])
  run('gh', [
    'api', '-X', 'POST',
    '-H', 'Accept: application/vnd.github+json',
    `/repos/${repo}/git/refs`,
    '-f', `ref=refs/tags/${tag}`,
    '-f', `sha=${sha}`,
  ], ghEnv)

  const notes = stripPrNotes(stripPlaceholderTimetable(process.env.PR_BODY ?? '')).trim()
  const releaseFlags = isPrerelease(version) ? ['--prerelease'] : ['--latest']
  run('gh', ['release', 'create', tag, '--title', tag, '--notes', notes || `Release ${tag}`, ...releaseFlags], ghEnv)

  const workflow = process.env.PUBLISH_WORKFLOW || 'release.yml'
  run('gh', ['workflow', 'run', workflow, '--ref', tag], ghEnv)

  console.log(`Tagged ${tag} (${sha}), created GitHub release, and dispatched ${workflow}.`)
}

main()
