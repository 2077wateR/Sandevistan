import { expect, test, type Page } from '@playwright/test'
import type { Bootstrap, Dataset, Saved } from '../src/model.ts'

const btn = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const bootstrap = async (p: Page): Promise<Bootstrap> => (await p.request.get('/api/bootstrap')).json()
const drafts = (p: Page): Promise<Saved[]> =>
  p.evaluate(() => JSON.parse(localStorage.getItem('sdv-studio-1')!).list)
const dialog = (p: Page) => p.locator('dialog.confirm-delete')
const checks = (p: Page) => p.locator('.history-table tbody').getByRole('checkbox')

async function openHistory(p: Page) {
  const info = await bootstrap(p)
  const history = Array.from({ length: 6 }, (_, i) => ({
    id: String(i).repeat(32),
    config: { ...info.defaults, name: i === 0 ? '长期保留' : '短线策略 ' + i },
    source: info.datasets[0],
    time: new Date(2026, 1, i + 1).toISOString(),
    seconds: 2,
    node: null,
    device: 'GPU',
    count: 1,
    params: { window: 20 },
    best: { total: 0.11, sharpe: 1.15, max_drawdown: -0.07 },
  }))
  const list = [undefined, history[0].id, history[2].id, history[2].id].map((runId, i) => ({
    id: 'draft' + i,
    config: info.defaults,
    updated: Date.now(),
    runId,
  }))
  await p.addInitScript((data) => localStorage.setItem('sdv-studio-1', JSON.stringify(data)), {
    id: list[0].id,
    list,
  })
  await p.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, history, job: null } }))
  await p.goto('/#history')
  await expect(checks(p)).toHaveCount(6)
  return history
}

test('全选仅针对当前搜索结果，批量删除不限四条，保留筛选外的记录和所有草稿', async ({ page: p }) => {
  const history = await openHistory(p)
  const requests: unknown[] = []
  let release!: () => void
  const pending = new Promise<void>((done) => {
    release = done
  })
  await p.route('**/api/runs/remove', async (r) => {
    requests.push(r.request().postDataJSON())
    if (requests.length === 1) return r.fulfill({ status: 500, json: { error: '写入失败' } })
    await pending
    return r.fulfill({ json: [history[0]] })
  })
  const selectAll = p.getByRole('checkbox', { name: '全选当前结果' })
  await expect(btn(p, '批量删除')).toBeDisabled()
  await checks(p).first().press('Space')
  await expect(selectAll).toHaveAttribute('aria-checked', 'mixed')
  await checks(p).nth(1).check()
  await btn(p, '对比回测（2/4）').click()
  await expect(p.locator('.comparison')).toContainText('长期保留')
  await btn(p, '返回记录').click()
  const search = p.getByRole('searchbox', { name: '搜索策略' })
  await search.fill('短线')
  await selectAll.click()
  await expect(btn(p, '对比限 2–4 条')).toBeDisabled()
  await expect(p.locator('.history-hidden')).toContainText('另有 1 条')
  await selectAll.click()
  await expect(btn(p, '批量删除')).toBeDisabled()
  await selectAll.press('Space')
  const batch = btn(p, '批量删除（5）')
  await batch.click()
  await expect(dialog(p).getByRole('listitem')).toHaveCount(5)
  await expect(dialog(p)).not.toContainText('长期保留')
  await expect(btn(p, '取消')).toBeFocused()
  await btn(p, '关闭').click()
  await expect(batch).toBeFocused()
  expect(requests).toEqual([])
  await batch.click()
  await btn(p, '确认删除').click()
  await expect(dialog(p).getByRole('alert')).toContainText('写入失败')
  await expect(selectAll).toBeChecked()
  await btn(p, '确认删除').click()
  await expect(dialog(p).locator('.destructive')).toBeDisabled()
  await p.keyboard.press('Escape')
  await expect(dialog(p)).toBeVisible()
  release()
  await expect(dialog(p)).toHaveCount(0)
  const expected = { ids: history.slice(1).map((r) => r.id) }
  expect(requests).toEqual([expected, expected])
  await expect(search).toBeFocused()
  await expect(p.getByText('没有匹配的记录')).toBeVisible()
  await search.fill('')
  await expect(checks(p)).toHaveCount(1)
  await expect(checks(p).first()).toBeChecked()
  expect((await drafts(p)).map((d) => d.runId)).toEqual([undefined, history[0].id, undefined, undefined])
  await btn(p, '清空选择').click()
  await expect(selectAll).not.toBeChecked()
})

test('窄屏仍可单条删除，确认只提交该行', async ({ page: p }) => {
  await p.setViewportSize({ width: 360, height: 760 })
  const history = await openHistory(p)
  await checks(p).first().check()
  await p.route('**/api/runs/remove', (r) => r.fulfill({ json: history.filter((_, i) => i !== 1) }))
  await btn(p, '删除记录').nth(1).click()
  await expect(dialog(p)).toContainText('短线策略 1')
  const req = p.waitForRequest('**/api/runs/remove')
  await btn(p, '确认删除').click()
  expect((await req).postDataJSON()).toEqual({ id: history[1].id })
  await expect(checks(p)).toHaveCount(5)
  await expect(checks(p).first()).toBeChecked()
  expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360)
})

test('数据库精确删除同名同区间的一个版本，保护内置数据及当前策略', async ({ page: p }) => {
  const info = await bootstrap(p)
  await p.goto('/#database')
  await expect(p.locator('.db-source').filter({ hasText: '模拟市场' })).toHaveCount(0)
  await p.getByRole('radio', { name: 'A 股' }).check()
  await expect(btn(p, '删除数据集')).toHaveCount(0)
  const added = new Set<string>()
  async function upload(price: number) {
    const response = p.waitForResponse('**/api/datasets')
    await btn(p, '添加 CSV').click()
    await p.getByLabel('选择本机 CSV').setInputFiles({
      name: '同名行情.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(
        'date,code,close\n2025-01-02,A,' +
          price +
          '\n2025-01-02,B,2\n2025-01-03,A,3\n2025-01-03,B,2\n2025-01-06,A,1\n2025-01-06,B,3\n',
      ),
    })
    await btn(p, '提交导入').click()
    const data: Dataset = await (await response).json()
    expect(info.datasets.some((d) => d.id === data.id)).toBe(false)
    added.add(data.id)
    await expect(p.locator('.db-instruments tbody tr')).toHaveCount(2)
    return data
  }
  try {
    const first = await upload(12.3),
      second = await upload(12.4)
    await expect(p.locator('.db-source .db-version')).toHaveCount(2)
    await expect(p.locator('.db-main-head')).toContainText(second.id.slice(-8))
    await btn(p, '用于回测').click()
    await expect(p.locator('.market-btn')).toContainText(second.id.slice(-8))
    await p.getByRole('link', { name: '数据库' }).click()
    const remove = btn(p, '删除数据集')
    await remove.click()
    await expect(dialog(p)).toContainText('1 份策略草稿')
    await expect(dialog(p)).toContainText('2025-01-02 至 2025-01-06')
    await expect(dialog(p)).toContainText(second.id)
    await expect(btn(p, '取消')).toBeFocused()
    await btn(p, '关闭').click()
    await expect(remove).toBeFocused()
    await p.route(
      '**/api/datasets/remove',
      (r) => r.fulfill({ status: 400, json: { error: '任务正在使用这份行情，请在任务结束后删除' } }),
      { times: 1 },
    )
    await p.setViewportSize({ width: 360, height: 760 })
    await remove.click()
    await btn(p, '确认删除').click()
    await expect(dialog(p).getByRole('alert')).toContainText('任务正在使用')
    const mobile = p.locator('.db-quick-switch [role=combobox]')
    await expect(mobile).toContainText(second.id.slice(-8))
    await btn(p, '取消').click()
    await mobile.click()
    await expect(p.getByRole('option', { name: /同名行情/ })).toHaveCount(2)
    await p.keyboard.press('Escape')
    await remove.click()
    const response = p.waitForResponse('**/api/datasets/remove')
    await btn(p, '确认删除').click()
    const result = await response
    expect(result.request().postDataJSON()).toEqual({ id: second.id })
    expect(result.ok()).toBe(true)
    added.delete(second.id)
    await expect(dialog(p)).toHaveCount(0)
    await expect(mobile).toBeFocused()
    await mobile.click()
    await expect(p.getByRole('option', { name: /同名行情/ })).toHaveCount(1)
    await p.keyboard.press('Escape')
    const after = await bootstrap(p)
    expect(after.datasets.map((d) => d.id).sort()).toEqual(
      [...info.datasets.map((d) => d.id), first.id].sort(),
    )
    expect(after.history).toEqual(info.history)
    expect((await drafts(p))[0].config.dataset).toBe(second.id)
    await p.setViewportSize({ width: 1440, height: 940 })
    await p.getByRole('link', { name: '工作台' }).click()
    await expect(p.getByText('当前策略引用的数据集不可用，请重新导入或选择其他行情。')).toBeVisible()
    await expect(btn(p, '运行回测')).toBeDisabled()
    const pool = p.getByRole('combobox', { name: '选择股票池' })
    await expect(pool).toHaveAttribute('data-placeholder', '')
    await pool.click()
    await expect(p.getByRole('listbox').getByRole('option', { name: /同名行情/ })).toHaveCount(1)
    await expect(dialog(p)).toHaveCount(0)
    await p.keyboard.press('Escape')
    await expect(pool).toBeFocused()
    await p.getByRole('link', { name: '数据库' }).click()
    await p.locator('.db-source').filter({ hasText: '同名行情' }).click()
    await btn(p, '用于回测').click()
    await expect(p.locator('.market-btn')).toContainText(first.name)
    expect((await drafts(p))[0].config.dataset).toBe(first.id)
  } finally {
    for (const id of added)
      await p.request.post('/api/datasets/remove', { data: { id }, headers: { 'X-Studio': '1' } })
  }
})

test('刷新时清理别处已删除的报告链接，保留草稿与未删除报告的链接', async ({ page: p }) => {
  const info = await bootstrap(p)
  const config = { ...info.defaults, name: '保留原草稿' }
  const list = ['a', 'b'].map((id) => ({ id, config, updated: 100, runId: id.repeat(32) }))
  await p.addInitScript((saved) => localStorage.setItem('sdv-studio-1', JSON.stringify(saved)), {
    id: 'a',
    list,
  })
  await p.route('**/api/bootstrap', (r) =>
    r.fulfill({
      json: { ...info, history: [{ id: list[1].runId, config }], job: null },
    }),
  )
  const requests: string[] = []
  p.on('request', (r) => {
    if (r.url().includes('/api/runs/')) requests.push(r.url())
  })
  await p.goto('/')
  await expect(p.locator('.work-name h1')).toContainText(config.name)
  await expect.poll(() => drafts(p)).toEqual([{ id: 'a', config, updated: 100 }, list[1]])
  expect(requests).toEqual([])
})

test('浏览器存储写入失败时，平板工作台与回测记录都有可见的备份提醒', async ({ page: p }) => {
  await p.setViewportSize({ width: 768, height: 850 })
  await p.addInitScript(() => {
    const write = Storage.prototype.setItem
    Storage.prototype.setItem = function (key, value) {
      if (key === 'sdv-studio-1') throw new DOMException('Quota', 'QuotaExceededError')
      return write.call(this, key, value)
    }
  })
  await p.goto('/')
  const warning = p.getByRole('alert').filter({ hasText: '请导出策略 JSON 备份' })
  await expect(warning).toBeInViewport()
  await p.goto('/#history')
  await expect(p.locator('.history-section')).toBeVisible()
  await expect(warning).toBeInViewport()
})

test('英文窄屏的清空、对比和批量删除不相互遮挡', async ({ page: p }) => {
  await p.setViewportSize({ width: 320, height: 760 })
  await p.emulateMedia({ reducedMotion: 'reduce' })
  await p.addInitScript(() => localStorage.setItem('sdv-language', 'en-US'))
  await openHistory(p)
  await checks(p).first().check()
  await checks(p).nth(1).check()
  const controls = p.locator('.history-section .panel-head button')
  await expect(controls).toHaveCount(3)
  await expect(btn(p, 'Delete selected (2)')).toBeInViewport()
  expect(
    await controls.evaluateAll((buttons) => buttons.every((b) => b.scrollWidth <= b.clientWidth + 1)),
  ).toBe(true)
})
