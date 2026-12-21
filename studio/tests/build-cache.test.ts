import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'

test('startup reuses complete builds and detects edits, removals and missing assets', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'sdv-build-'))
  const file = (name: string) => join(cwd, name)
  try {
    copyFileSync(new URL('../launch.mjs', import.meta.url), file('launch.mjs'))
    mkdirSync(file('node_modules/vite'), { recursive: true })
    mkdirSync(file('node_modules/.bin'))
    const suffix = process.platform === 'win32' ? '.cmd' : ''
    for (const name of ['vite', 'tsc']) writeFileSync(file('node_modules/.bin/' + name + suffix), '')
    mkdirSync(file('src'))
    mkdirSync(file('dist'))
    writeFileSync(file('package-lock.json'), '{}')
    writeFileSync(file('node_modules/.package-lock.json'), '{}')
    writeFileSync(file('src/app.ts'), 'one')
    writeFileSync(
      file('mock-npm.mjs'),
      `import { appendFileSync, writeFileSync } from 'node:fs'
      if (process.argv[2] === 'ci') {
        appendFileSync('installs', 'i')
        writeFileSync('node_modules/.bin/vite${suffix}', '')
        process.exit(0)
      }
      if (process.argv.slice(2).join(' ') !== 'run build') process.exit(1)
      appendFileSync('calls', 'x')
      writeFileSync('dist/index.html', 'html')
      writeFileSync('dist/app.js', 'js')`,
    )
    const build = () => {
      execFileSync(process.execPath, ['launch.mjs', '--build-only'], {
        cwd,
        env: { ...process.env, npm_execpath: file('mock-npm.mjs') },
      })
      return readFileSync(file('calls'), 'utf8').length
    }
    assert.equal(build(), 1)
    assert.equal(build(), 1)
    writeFileSync(file('src/app.ts'), 'two')
    assert.equal(build(), 2)
    rmSync(file('src/app.ts'))
    assert.equal(build(), 3)
    rmSync(file('dist/app.js'))
    assert.equal(build(), 4)
    assert.equal(build(), 4)
    const future = new Date(Date.now() + 30000)
    utimesSync(file('package-lock.json'), future, future)
    assert.equal(build(), 4)
    writeFileSync(file('package-lock.json'), '{"updated":true}')
    utimesSync(file('package-lock.json'), 1, 1)
    assert.equal(build(), 5)
    assert.equal(readFileSync(file('installs'), 'utf8'), 'i')
    rmSync(file('node_modules/.bin/vite' + suffix))
    assert.equal(build(), 6)
    assert.equal(readFileSync(file('installs'), 'utf8'), 'ii')
    assert.equal(build(), 6)
    writeFileSync(file('assistant-api.json'), '{}')
    assert.equal(build(), 6)
    writeFileSync(file('tsconfig.json'), '{}')
    assert.equal(build(), 7)
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})
