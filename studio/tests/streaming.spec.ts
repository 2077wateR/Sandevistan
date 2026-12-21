import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { metric, type Bootstrap, type Devices, type Job, type RunView, type Row } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
async function open(p: Page, width: number) {
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const template = info.templates[0]
  const axes = template.axes.map((a) =>
    a.name === 'weight'
      ? { name: a.name, values: Array.from({ length: width }, (_, i) => (i + 1) / 1024) }
      : a,
  )
  const defaults = {
    ...info.defaults,
    code: template.code,
    axes,
    name: '流式网格',
    dataset: 'demo',
    start: '2024-01-02',
    end: '2025-12-31',
  }
  await p.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, defaults, history: [] } }), {
    times: 1,
  })
  await p.goto('/')
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
}

test('截图中的网格只校验计数，不提交计算', async ({ page: p }) => {
  const jobs: string[] = []
  p.on('request', (r) => {
    if (r.url().endsWith('/api/jobs')) jobs.push(r.url())
  })
  await open(p, 2)
  await button(p, '编辑网格').click()
  for (const [i, values] of [
    ['1', '100', '1'],
    ['1', '100', '1'],
    ['0.1', '0.9', '0.01'],
  ].entries()) {
    const field = p.locator('fieldset.axis-edit').nth(i)
    await field.getByRole('radio', { name: '范围', exact: true }).check()
    for (const [j, v] of values.entries()) await field.getByRole('spinbutton').nth(j).fill(v)
  }
  await expect(p.getByRole('dialog')).toContainText('100 × 100 × 81 = 810,000 组组合')
  await expect(p.getByRole('dialog')).toContainText('本机磁盘空间')
  const validated = p.waitForResponse(
    (r) => r.url().endsWith('/api/validate') && r.request().postDataJSON().axes[0].values.length === 100,
  )
  await button(p, '应用网格').click()
  expect((await (await validated).json()).count).toBe(810000)
  expect(jobs).toEqual([])
})

test('单卡分批回测，实时排名、暂停、刷新后续算、编号查曲线和完整导出', async ({ page: p }) => {
  const hardware: Devices = await (await p.request.get('/api/devices')).json()
  test.skip(!hardware.cards.some((c) => c.available), '需要兼容的 CUDA GPU')
  const fatal: string[] = []
  p.on('pageerror', (e) => fatal.push(e.message))
  await open(p, 512)
  const started = p.waitForResponse((r) => r.url().endsWith('/api/jobs'))
  const first = p.waitForResponse((r) => r.url().endsWith('/api/runs/page') && r.ok(), { timeout: 60000 })
  await button(p, '运行回测').click()
  const job: Job = await (await started).json()
  expect(job.stream).toBe(true)
  expect(job.total).toBe(3072)
  const page = await (await first).json()
  expect(page.count).toBeGreaterThan(0)
  expect(page.count).toBeLessThan(job.total)
  expect(page.rows).toHaveLength(10)
  expect(page.rows[0]).not.toHaveProperty('curves')
  await expect(p.locator('.grid-table tbody tr')).toHaveCount(10)
  await button(p, '暂停回测').click()
  await expect(button(p, '继续回测')).toBeEnabled({ timeout: 30000 })
  const before: RunView = await (await p.request.get('/api/runs/' + job.id)).json()
  expect(before.state).toBe('paused')
  expect(before.done!).toBeGreaterThanOrEqual(page.count)
  expect(before.done!).toBeLessThan(job.total)
  expect(before.rows).toEqual([])
  await p.reload()
  await expect(button(p, '继续回测')).toBeEnabled()
  await p.setViewportSize({ width: 360, height: 780 })
  await expect(p.locator('.metrics')).toBeVisible()
  expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBe(360)
  await p.setViewportSize({ width: 1440, height: 940 })
  const resumed = p.waitForResponse((r) => r.url().endsWith('/api/jobs'))
  await button(p, '继续回测').click()
  const after: Job = await (await resumed).json()
  expect(after.id).toBe(job.id)
  expect(after.restored).toBe(before.done)
  await expect(p.locator('.reports .count')).toHaveText('3072', { timeout: 90000 })
  await expect(button(p, '导出 CSV')).toBeEnabled()
  const detail = p.waitForResponse(
    (r) => r.url().endsWith('/api/runs/row') && r.request().postDataJSON().index === 3071,
  )
  const number = p.getByRole('spinbutton', { name: '组合编号' })
  await number.fill('3072')
  await number.press('Enter')
  const selected: Row = await (await detail).json()
  expect(selected.id).toBe(3071)
  expect(selected.curves.gain.length).toBeGreaterThan(500)
  await expect(p.locator('.metrics dd').first()).toHaveText(metric('total', selected.metrics.total))
  await button(p, '下一页').click()
  await expect(button(p, '第 2 页')).toHaveAttribute('aria-current', 'page')
  const sorted = p.waitForResponse(
    (r) => r.url().endsWith('/api/runs/page') && r.request().postDataJSON().field === 'id',
  )
  await p.locator('.grid-table thead').getByRole('button', { name: '组合', exact: true }).click()
  expect((await (await sorted).json()).rows[0].id).toBe(0)
  await button(p, '筛选').click()
  const filtered = p.waitForResponse(
    (r) => r.url().endsWith('/api/runs/page') && r.request().postDataJSON().profit,
  )
  await p.getByRole('checkbox', { name: '仅正收益' }).check()
  const found = await (await filtered).json()
  expect(found.rows.every((r: Row) => r.metrics.total! > 0)).toBe(true)
  const csv = p.waitForEvent('download')
  await button(p, '导出 CSV').click()
  const file = await readFile(await (await csv).path(), 'utf8')
  expect(file.charCodeAt(0)).toBe(0xfeff)
  const lines = file.trimEnd().split('\r\n')
  expect(lines).toHaveLength(3073)
  expect(lines.at(-1)).toContain(String(selected.metrics.total))
  await p.getByRole('tab', { name: '参数热图' }).click()
  await expect(p.locator('.sensitivity button[aria-pressed=true]')).toContainText('#3072')
  expect(fatal).toEqual([])
  // A fresh browser loads the last report. Restore the shared test server's previous history.
  const removed = await p.request.post('/api/runs/remove', {
    headers: { 'X-Studio': '1' },
    data: { id: job.id },
  })
  expect(removed.ok()).toBe(true)
  expect((await removed.json()).some((r: RunView) => r.id === job.id)).toBe(false)
})
