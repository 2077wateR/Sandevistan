import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, globSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

const windows = process.platform === 'win32'
const root = resolve(import.meta.dirname, '..')
const venv = resolve(root, windows ? '.venv/Scripts/python.exe' : '.venv/bin/python')
const python = process.env.SDV_PYTHON || (existsSync(venv) ? venv : windows ? 'python' : 'python3')

export function launch(name, args = []) {
  const api = spawn(python, ['-m', name, ...args], { cwd: root, stdio: 'inherit' })
  process.on('exit', () => api.kill())
  api.on('exit', (code) => process.exit(code ?? 0))
  for (const signal of ['SIGTERM', 'SIGINT']) process.on(signal, () => process.exit())
}

function npm(...args) {
  const cli = process.env.npm_execpath
  const result = cli
    ? spawnSync(process.execPath, [cli, ...args], { stdio: 'inherit' })
    : spawnSync('npm', args, { stdio: 'inherit' })
  if (result.status !== 0) process.exit(result.status ?? 1)
}

// A source-only timestamp misses deletions, restored files and incomplete builds.
function fingerprint() {
  const hash = createHash('sha256').update(process.version)
  const files = globSync([
    'src/**/*',
    'public/**/*',
    'tests/*.ts',
    'dist/**/*',
    'package.json',
    'package-lock.json',
    'tsconfig*.json',
    '*.config.ts',
    'index.html',
    'launch.mjs',
    'node_modules/.package-lock.json',
    '.env',
    '.env.local',
    '.env.production',
    '.env.production.local',
  ])
  for (const file of files.sort()) {
    const stat = statSync(file)
    if (stat.isFile()) hash.update(JSON.stringify([file, stat.size])).update(readFileSync(file))
  }
  return hash.digest('hex')
}

if (process.argv[1] === import.meta.filename) {
  if (process.argv[2] === '--test-server') {
    launch('studio.tests.serve')
  } else {
    const lock = 'node_modules/.package-lock.json'
    const stamp = 'node_modules/.studio-build'
    const [previousLock, previousBuild] = existsSync(stamp) ? readFileSync(stamp, 'utf8').split('\n') : []
    const lockHash = createHash('sha256').update(readFileSync('package-lock.json')).digest('hex')
    const missingTool = ['vite', 'tsc'].some(
      (name) => !existsSync(`node_modules/.bin/${name}${windows ? '.cmd' : ''}`),
    )
    const install =
      !existsSync(lock) ||
      !existsSync('node_modules/vite') ||
      missingTool ||
      (previousBuild
        ? previousLock !== lockHash
        : statSync('package-lock.json').mtimeMs > statSync(lock).mtimeMs)
    if (install) {
      npm('ci', '--include=dev', '--no-audit', '--no-fund')
    }
    if (install || !existsSync('dist/index.html') || previousBuild !== fingerprint()) {
      npm('run', 'build')
      writeFileSync(stamp, lockHash + '\n' + fingerprint())
    }
    if (process.argv[2] !== '--build-only') launch('studio', process.argv.slice(2))
  }
}
