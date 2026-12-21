import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { readFile } from 'node:fs/promises'
import { choose } from './controls.ts'
import type { Bootstrap, Devices, RunView } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })

async function open(p: Page) {
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const defaults = { ...info.defaults, dataset: 'demo', start: '2024-01-02', end: '2025-12-31' }
  await p.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, defaults, history: [] } }), {
    times: 1,
  })
  await p.goto('/')
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
}

test('条件交易设置保留编辑器草稿，切换模板自动切换输出模式', async ({ page: p }) => {
  await open(p)
  const before = await p.locator('.cm-content').innerText()
  await button(p, '回测配置').click()
  await choose(p, '组合构建', '条件交易')
  await expect(p.getByRole('spinbutton', { name: '调仓周期（交易日）' })).toHaveCount(0)
  await expect(p.getByRole('spinbutton', { name: '做多比例（%）' })).toHaveCount(0)
  await expect(p.getByRole('dialog')).toContainText('每日检查 buy 和 sell')
  await button(p, '应用配置').click()
  await expect(p.getByText(/条件交易请分别输出 buy 和 sell/)).toBeVisible()
  expect(await p.locator('.cm-content').innerText()).toEqual(before)
  await button(p, '策略模板').click()
  await p.getByRole('button', { name: /MACD 金叉死叉/ }).click()
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
  await expect(p.locator('.cm-content')).toContainText('buy = cross_up(hist, 0)')
  await button(p, '回测配置').click()
  await expect(p.getByRole('combobox', { name: '组合构建' })).toContainText('条件交易')
  await button(p, '取消').click()
  await button(p, '策略模板').click()
  await p.getByRole('button', { name: /双均线动量/ }).click()
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
  await expect(p.locator('.cm-content')).toContainText('score = cs_rank')
})

test('CUDA 金叉死叉网格、逐笔核对、键盘筛选和 CSV 导出', async ({ page: p }) => {
  const devices: Devices = await (await p.request.get('/api/devices')).json()
  test.skip(!devices.cards.some((c) => c.available), '需要兼容的 CUDA GPU')
  const fatal: string[] = []
  p.on('pageerror', (e) => fatal.push(e.message))
  await open(p)
  await button(p, '策略模板').click()
  await p.getByRole('button', { name: /双均线金叉死叉/ }).click()
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
  const response = p.waitForResponse(
    (r) => r.url().endsWith('/api/jobs') && r.request().method() === 'POST' && r.ok(),
  )
  await button(p, '运行回测').click()
  const { id } = await (await response).json()
  try {
    await expect(p.locator('.grid-table tbody tr')).toHaveCount(8, { timeout: 90000 })
    const run: RunView = await (await p.request.get('/api/runs/' + id)).json()
    expect(run.config).toMatchObject({ mode: 'signals', lag: 1, rebalance: 1 })
    await expect(p.getByRole('tab', { name: '因子分析' })).toHaveCount(0)
    await expect(p.locator('.grid-table thead')).toContainText('平仓笔数')
    await button(p, '详情').first().click()
    await expect(p.getByRole('dialog')).toContainText('交易胜率')
    await expect(p.getByRole('dialog')).toContainText('日胜率')
    await expect(p.getByRole('dialog')).not.toContainText('ICIR')
    await button(p, '关闭').click()
    const tab = (name: string) => p.getByRole('tab', { name, exact: true })
    await tab('逐日明细').click()
    await expect(p.locator('.report-body table thead')).not.toContainText('IC')
    await p.getByRole('tab', { name: /网格结果/ }).click()
    const csv = p.waitForEvent('download')
    await button(p, '导出 CSV').click()
    const header = (await readFile(await (await csv).path(), 'utf8')).split('\n')[0]
    expect(header).toContain('trade_count')
    expect(header).not.toContain('ic_mean')
    if (process.env.SDV_SHOTS)
      await p.screenshot({ path: process.env.SDV_SHOTS + '/grid.png', fullPage: true })
    const trades = p.waitForResponse((r) => r.url().endsWith('/api/runs/trades'), { timeout: 60000 })
    await tab('成交明细').click()
    const res = await trades
    const data = await res.json()
    expect(res.ok(), JSON.stringify(data).slice(0, 100)).toBeTruthy()
    const index = res.request().postDataJSON().index
    const row = run.rows.find((r) => r.id === index)!
    expect(data.count).toBe(row.metrics.trade_count! + row.metrics.open_positions!)
    const table = p.locator('.report-body table')
    await expect(table.locator('tbody tr')).toHaveCount(10)
    await expect(table).toContainText('DEMO-')
    const a11y = await new AxeBuilder({ page: p })
      .include('.reports')
      .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
      .analyze()
    expect(a11y.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
    await button(p, '下一页').click()
    await expect(p.locator('.pages [aria-current="page"]')).toHaveText('2')
    const filters = p.locator('.trade-filters')
    await filters.getByRole('radio', { name: '已平仓', exact: true }).check({ timeout: 5000 })
    await expect(p.locator('.pages')).toContainText(
      '共 ' + row.metrics.trade_count!.toLocaleString('zh-CN') + ' 笔',
    )
    await p.keyboard.press('ArrowRight')
    await expect(p.locator('.pages')).toContainText(
      '共 ' + row.metrics.open_positions!.toLocaleString('zh-CN') + ' 笔',
    )
    await expect(table.locator('tbody tr').first()).toContainText('未平仓')
    const query = filters.getByPlaceholder('搜索标的代码')
    await query.fill('nothing-matches')
    await expect(p.getByText('没有符合条件的成交')).toBeVisible()
    await query.fill('')
    await filters.getByRole('radio', { name: '全部', exact: true }).check({ timeout: 5000 })
    await expect(table.locator('tbody tr')).toHaveCount(10)
    const result = p.waitForEvent('download')
    await button(p, '导出全部成交').click()
    const lines = (await readFile(await (await result).path(), 'utf8')).trim().split('\n')
    expect(lines.length).toBe(1 + data.count)
    expect(lines[1]).toContain(data.rows[0].code)
    expect(lines[1]).toContain(data.rows[0].entryDate)
    await filters.getByRole('radio', { name: '已平仓', exact: true }).check()
    await expect(p.locator('.pages')).toContainText(
      '共 ' + row.metrics.trade_count!.toLocaleString('zh-CN') + ' 笔',
    )
    await tab('成交明细').scrollIntoViewIfNeeded()
    if (process.env.SDV_SHOTS)
      await p.screenshot({ path: process.env.SDV_SHOTS + '/trades.png', fullPage: true })
    await filters.getByRole('radio', { name: '全部', exact: true }).check()
    await p.setViewportSize({ width: 375, height: 760 })
    const filtered = p.waitForResponse(
      (r) => r.url().endsWith('/api/runs/trades') && r.request().postDataJSON().search === data.rows[0].code,
    )
    await query.fill(data.rows[0].code)
    const match = await (await filtered).json()
    expect(match.rows.every((t: { code: string }) => t.code === data.rows[0].code)).toBeTruthy()
    await expect(p.locator('.pages')).toContainText('共 ' + match.count + ' 笔')
    await expect(table.locator('tbody tr').first()).toContainText(data.rows[0].code)
    const firstMetric = p.locator('.trade-metrics > div')
    expect((await firstMetric.nth(3).boundingBox())!.y).toBeGreaterThan(
      (await firstMetric.first().boundingBox())!.y,
    )
    await expect
      .poll(() => p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
      .toBeLessThanOrEqual(1)
    if (process.env.SDV_SHOTS)
      await p.screenshot({ path: process.env.SDV_SHOTS + '/trades-mobile.png', fullPage: true })
    await p.route(
      '**/api/runs/trades',
      (r) => r.fulfill({ status: 400, json: { error: '原行情已变化或不可用，无法生成这组成交明细' } }),
      { times: 1 },
    )
    await query.fill('DEMO-')
    await expect(p.getByRole('alert').filter({ hasText: '原行情已变化' })).toBeVisible()
    await button(p, '重试').click()
    await expect(table.locator('tbody tr')).toHaveCount(10)
    expect(fatal).toEqual([])
  } finally {
    const deleted = await p.request.post('/api/runs/remove', { headers: { 'X-Studio': '1' }, data: { id } })
    expect(deleted.ok()).toBeTruthy()
  }
})

test('单股 CSV 的条件交易入口保留原策略，价格单调时显示无成交', async ({ page: p }) => {
  const prices = Array.from(
    { length: 85 },
    (_, i) => new Date(Date.UTC(2025, 0, i + 1)).toISOString().slice(0, 10) + ',ONE,' + (100 + i),
  )
  const posted = await p.request.post('/api/datasets', {
    data: Buffer.from(['date,code,close', ...prices].join('\n')),
    headers: { 'X-Studio': '1', 'X-Filename': 'SingleDemo' },
  })
  expect(posted.ok()).toBeTruthy()
  const ds = await posted.json()
  let id: string | undefined
  try {
    await open(p)
    await p.getByRole('link', { name: '数据库' }).click()
    await p.locator('.db-source').filter({ hasText: 'SingleDemo' }).click({ timeout: 5000 })
    await button(p, '用于条件交易').click({ timeout: 5000 })
    await expect(p.locator('.market-btn')).toContainText(ds.name)
    await expect(p.locator('.cm-content')).toContainText('cross_up')
    await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
    await p.reload()
    await expect(p.locator('.market-btn')).toContainText(ds.name)
    const devices: Devices = await (await p.request.get('/api/devices')).json()
    if (devices.cards.some((c) => c.available)) {
      const response = p.waitForResponse((r) => r.url().endsWith('/api/jobs') && r.ok(), { timeout: 15000 })
      await button(p, '运行回测').click()
      id = (await (await response).json()).id
      await expect(p.locator('.grid-table tbody tr')).toHaveCount(8, { timeout: 60000 })
      await p.getByRole('tab', { name: '成交明细' }).click()
      await expect(p.getByText('此组合在本时段没有成交')).toBeVisible({ timeout: 30000 })
    }
  } finally {
    if (id)
      expect(
        (await p.request.post('/api/runs/remove', { data: { id }, headers: { 'X-Studio': '1' } })).ok(),
      ).toBe(true)
    expect(
      (
        await p.request.post('/api/datasets/remove', { data: { id: ds.id }, headers: { 'X-Studio': '1' } })
      ).ok(),
    ).toBe(true)
  }
})
