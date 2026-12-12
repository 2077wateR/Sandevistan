import { spawn, spawnSync } from 'node:child_process'
import { existsSync, statSync } from 'node:fs'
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
  const result = spawnSync(process.execPath, [process.env.npm_execpath, ...args], { stdio: 'inherit' })
  if (result.status !== 0) process.exit(result.status ?? 1)
}

if (process.argv[1] === import.meta.filename) {
  if (process.argv[2] === '--test-server') {
    launch('studio.tests.serve')
  } else {
    const lock = 'node_modules/.package-lock.json'
    if (!existsSync(lock) || statSync('package-lock.json').mtimeMs > statSync(lock).mtimeMs) {
      npm('ci', '--include=dev', '--no-audit', '--no-fund')
    }
    npm('run', 'build')
    launch('studio', process.argv.slice(2))
  }
}
