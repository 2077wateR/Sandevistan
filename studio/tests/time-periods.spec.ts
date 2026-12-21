import { choose } from './controls.ts'
import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { readFile } from 'node:fs/promises'
import { metric, type Bootstrap, type Devices, type Run } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const tab = (p: Page, name: string) => p.getByRole('tab', { name, exact: true })

// Start from the same single-period strategy regardless of other test reports or installed datasets.
async function open(p: Page, fixed = false) {
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const defaults = {
    ...info.defaults,
    name: '跨时段测试',
    dataset: 'demo',
    start: '2024-01-02',
    end: '2025-12-31',
    ...(fixed ? { code: 'score = close', axes: [] } : {}),
  }
  await p.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, history: [], defaults } }), {
    times: 1,
  })
  await p.goto('/')
  await expect(p.getByText('语法通过', { exact: true })).toBeVisible()
  await button(p, '设置时段').click()
  return info.datasets.find((d) => d.id === defaults.dataset)!
}

async function download(p: Page) {
  const file = p.waitForEvent('download')
  await button(p, '导出 CSV').click()
  const doc = await file
  return { name: doc.suggestedFilename(), lines: (await readFile(await doc.path(), 'utf8')).split('\r\n') }
}

async function formPosition(p: Page) {
  await p.locator('dialog[open]').evaluate(async (el) => {
    await Promise.allSettled(el.getAnimations().map((a) => a.finished))
  })
  return p.locator('.modal-body.settings').evaluate((body) => {
    const dialog = body.closest('dialog')!.getBoundingClientRect()
    const row = body.querySelector('.period-row') ?? body.querySelector('.period-main')!
    return {
      top: dialog.top,
      height: dialog.height,
      rowHeight: row.getBoundingClientRect().height,
      tools: body.querySelector('.period-tools')!.getBoundingClientRect().top,
      summary: body.querySelector('.period-summary')?.getBoundingClientRect().top,
      contentWidth: body.scrollWidth,
      scroll: body.scrollTop,
      contentHeight: body.scrollHeight,
    }
  })
}

test('两个入口共用主时段浮层，选择日期后可放弃或提交，支持键盘手输和快捷区间', async ({ page: p }) => {
  await open(p)
  const trigger = p.locator('.period-main .period-picker > button')
  const calendar = p.getByRole('dialog', { name: '主时段日期范围' })
  await expect(trigger).toBeEnabled()
  await expect(trigger).toContainText('2024-01-02')
  const before = await formPosition(p)
  await trigger.press('Enter')
  await expect(calendar.locator('[data-date="2025-12-31"]')).toBeFocused()
  // A short settings dialog used to scroll the month heading and first week out of view.
  await expect(calendar.locator('[data-side="prev"]')).toBeInViewport({ ratio: 1 })
  await expect(calendar.locator('[data-current] [data-date="2025-12-01"]')).toBeInViewport({ ratio: 1 })
  await expect(calendar.getByRole('button', { name: '应用', exact: true })).toBeInViewport({ ratio: 1 })
  expect(await formPosition(p)).toEqual(before)
  await p.keyboard.press('Escape')
  await expect(trigger).toBeFocused()
  expect(await formPosition(p)).toEqual(before)
  await trigger.click()
  await calendar.getByRole('button', { name: '2025 年' }).click()
  await calendar.getByRole('button', { name: '应用', exact: true }).click()
  await expect(trigger).toContainText('2025-01-01')
  await expect(calendar).toBeHidden()
  await button(p, '取消').click()
  await button(p, '回测配置').click()
  await expect(trigger).toContainText('2024-01-02')
  await button(p, '近 1 年').click()
  await button(p, '手动输入主时段').click()
  const start = p.getByLabel('开始日期', { exact: true })
  const end = p.getByLabel('结束日期', { exact: true })
  await expect(start).toBeFocused()
  await expect(start).toHaveValue('2025-04-17')
  await expect(end).toHaveValue('2026-04-17')
  await start.fill('2024-02-29')
  await end.fill('2024-03-08')
  await button(p, '日历选择主时段').click()
  await expect(trigger).toBeFocused()
  await expect(trigger).toContainText('2024-02-29')
  await trigger.click()
  await calendar.locator('[data-date="2024-03-01"]').click()
  await calendar.locator('[data-date="2024-03-07"]').click()
  await calendar.getByRole('button', { name: '应用', exact: true }).click()
  await button(p, '应用配置').click()
  await expect(p.locator('.date-btn')).toContainText('2024-03-01')
  await expect(p.locator('.date-btn')).toContainText('2024-03-07')
})

test('回测配置选好起点后可连续跳年、翻月，再点结束日保存跨年区间', async ({ page: p }) => {
  await open(p)
  await button(p, '取消').click()
  await button(p, '回测配置').click()
  const trigger = p.locator('.period-main .period-picker > button')
  await trigger.click()
  const calendar = p.getByRole('dialog', { name: '主时段日期范围' })
  const day = (date: string) => calendar.locator(`[data-current] [data-date="${date}"]`)
  const apply = calendar.getByRole('button', { name: '应用', exact: true })
  await button(p, '2023 年').click()
  await day('2023-12-01').click()
  for (const year of [2024, 2026]) {
    await button(p, year + ' 年').click()
    await expect(apply).toBeDisabled()
    await expect(calendar.locator('[aria-live]')).toContainText('2023年12月1日')
  }
  await expect(day('2026-04-18')).toBeDisabled()
  await calendar.locator('[data-side=prev]').click()
  await day('2026-03-16').click()
  await apply.click()
  await expect(trigger).toContainText('2023-12-01')
  await expect(trigger).toContainText('2026-03-16')
  await button(p, '应用配置').click()
  await p.reload()
  await expect(p.locator('.date-btn')).toContainText('2023-12-01')
  await expect(p.locator('.date-btn')).toContainText('2026-03-16')
})

test('回测配置中打开日期浮层不改变下方表单、弹窗高度或滚动位置', async ({ page: p }) => {
  await p.setViewportSize({ width: 1440, height: 1280 })
  await open(p)
  await button(p, '取消').click()
  await button(p, '回测配置').click()
  await button(p, '添加时段').click()
  const trigger = p.locator('.period-row .period-picker > button')
  const panel = p.locator('.period-row .period-picker [role="dialog"]')
  await expect(trigger).toBeEnabled()
  const before = await formPosition(p)
  await trigger.click()
  await expect(panel.getByRole('button', { name: '应用', exact: true })).toBeInViewport({ ratio: 1 })
  expect(await formPosition(p)).toEqual(before)
  await p.keyboard.press('Escape')
  await expect(trigger).toBeFocused()
  expect(await formPosition(p)).toEqual(before)
  await trigger.click()
  await panel.getByRole('button', { name: '2025 年' }).click()
  await panel.getByRole('button', { name: '应用', exact: true }).click()
  await expect(trigger).toContainText('2025')
  expect(await formPosition(p)).toEqual(before)
})

test('按季与手动区间可增删、去重和撤销，运行前检查每段可结算天数', async ({ page: p }) => {
  await open(p)
  await button(p, '按季添加').click()
  const list = p.locator('.period-row')
  await expect(list).toHaveCount(8)
  await expect(p.locator('.period-summary')).toContainText('12 组参数 × 9 个时段，共 108 次回测')
  await button(p, '按季添加').click()
  await expect(p.getByRole('alert')).toContainText('没有新的可添加时段')
  await button(p, '移除时段 3').click()
  await expect(list).toHaveCount(7)
  await button(p, '清空对比时段').click()
  await button(p, '添加时段').click()
  await button(p, '应用区间').click()
  await expect(p.getByRole('alert')).toContainText('补全时段 2')
  await button(p, '手动输入时段 2').click()
  const start = p.getByLabel('时段 2 开始日期')
  const end = p.getByLabel('时段 2 结束日期')
  await start.fill('2024-01-02')
  await end.fill('2025-12-31')
  await button(p, '应用区间').click()
  await expect(p.getByRole('alert')).toContainText('与主时段重复')
  await start.fill('2025-03-01')
  await end.fill('2025-03-03')
  await button(p, '应用区间').click()
  await expect(p.getByRole('alert')).toContainText(/时段 2.*不足两个交易日/)
  await expect(button(p, '运行回测')).toBeDisabled()
  await button(p, '撤销修改').click()
  await expect(p.locator('.date-btn')).toContainText('2024-01-02')
  await expect(p.locator('.period-entry')).toContainText('1 段')
  await expect(p.getByRole('alert')).toHaveCount(0)
})

test.describe('小屏日历', () => {
  test.use({
    viewport: { width: 360, height: 780 },
    timezoneId: 'America/Los_Angeles',
    hasTouch: true,
    reducedMotion: 'reduce',
  })
  test('窄屏触摸主时段日历不会撑开弹窗，点外部只收起日历', async ({ page: p }) => {
    await p.setViewportSize({ width: 320, height: 568 })
    const source = await open(p)
    const trigger = p.locator('.period-main .period-picker > button')
    await expect(trigger).toBeEnabled()
    await trigger.scrollIntoViewIfNeeded()
    const before = await formPosition(p)
    await trigger.tap()
    const calendar = p.getByRole('dialog', { name: '主时段日期范围' })
    await expect(calendar.getByRole('button', { name: '应用', exact: true })).toBeInViewport({ ratio: 1 })
    await expect(calendar.locator('[data-date="2025-12-31"]')).toBeFocused()
    await expect(calendar.locator('[data-side="next"]')).toBeInViewport({ ratio: 1 })
    await expect(calendar.locator('[data-current] [data-date="2025-12-01"]')).toBeInViewport({ ratio: 1 })
    expect(
      await calendar.evaluate((el) =>
        [el, el.firstElementChild!, el.querySelector('[role=group]')!].every(
          (node) => node.scrollWidth <= node.clientWidth + 1,
        ),
      ),
    ).toBe(true)
    expect(await formPosition(p)).toEqual(before)
    await p.locator('.modal-title h2').tap()
    await expect(calendar).toBeHidden()
    await expect(trigger).toBeVisible()
    expect(await formPosition(p)).toEqual(before)
    await button(p, '全部区间').tap()
    for (const day of [source.start, source.end]) {
      await expect(trigger).toContainText(day)
    }
    expect(await p.locator('.modal-body').evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  })
  test('直接修改结束日期保留原起点，触摸跳年和键盘选择可取消或应用', async ({ page: p }) => {
    await open(p)
    const trigger = p.locator('.period-main .period-picker > button')
    const panel = p.getByRole('dialog', { name: '主时段日期范围' })
    const editEnd = panel.getByRole('button', { name: /修改结束日期/ })
    const day = (date: string) => panel.locator(`[data-current] [data-date="${date}"]`)
    const monthTop = () => panel.locator('[data-side=prev]').evaluate((el) => el.getBoundingClientRect().top)
    await trigger.tap()
    await expect(editEnd).toBeInViewport()
    const top = await monthTop()
    await editEnd.tap()
    await expect(day('2025-12-31')).toBeFocused()
    await expect(button(p, '2023 年')).toBeDisabled()
    await button(p, '2026 年').tap()
    await expect(day('2026-04-17')).toBeFocused()
    expect(await monthTop()).toBeCloseTo(top, 0)
    await expect(day('2026-04-18')).toBeDisabled()
    await p.keyboard.press('Escape')
    await expect(trigger).toContainText('2025-12-31')
    await trigger.press('Enter')
    await editEnd.press('Enter')
    await button(p, '2026 年').press('Enter')
    await expect(day('2026-04-17')).toBeFocused()
    await button(p, '2026 年').press('Enter')
    await p.keyboard.press('ArrowLeft')
    await expect(day('2026-04-16')).toBeFocused()
    await p.keyboard.press('Enter')
    await panel.getByRole('button', { name: '应用', exact: true }).tap()
    await button(p, '手动输入主时段').tap()
    await expect(p.getByLabel('开始日期', { exact: true })).toHaveValue('2024-01-02')
    await expect(p.getByLabel('结束日期', { exact: true })).toHaveValue('2026-04-16')
  })

  test('附加时段可反向跨年，随后只改开始日期到闰日', async ({ page: p }) => {
    await open(p)
    await button(p, '添加时段').click()
    const trigger = p.locator('.period-row .period-picker > button')
    const panel = p.getByRole('dialog', { name: '时段 2日期范围' })
    const day = (date: string) => panel.locator(`[data-current] [data-date="${date}"]`)
    await trigger.tap()
    await day('2026-04-17').tap()
    await button(p, '2022 年').tap()
    await expect(day('2022-01-02')).toBeDisabled()
    await day('2022-01-03').tap()
    await expect(panel.getByRole('button', { name: /修改结束日期/ })).toContainText('2026-04-17')
    await panel.getByRole('button', { name: /修改开始日期/ }).tap()
    await button(p, '2024 年').tap()
    await expect(day('2024-01-01')).toBeFocused()
    await panel.locator('[data-side=next]').tap()
    await day('2024-02-29').tap()
    await panel.getByRole('button', { name: '应用', exact: true }).tap()
    await expect(trigger).toContainText('2024-02-29')
    await expect(trigger).toContainText('2026-04-17')
  })

  test('键盘焦点、取消和应用遵守数据边界，西半球没有日期偏移', async ({ page: p }) => {
    await open(p)
    await button(p, '添加时段').click()
    const pick = p.locator('.period-row .period-picker > button')
    await expect(pick).toBeEnabled()
    await pick.scrollIntoViewIfNeeded()
    const before = await formPosition(p)
    await pick.click()
    const calendar = p.getByRole('dialog', { name: '时段 2日期范围' })
    const apply = calendar.getByRole('button', { name: '应用', exact: true })
    await expect(apply).toBeInViewport({ ratio: 1 })
    expect(await formPosition(p)).toEqual(before)
    await expect(calendar.locator('[data-date="2026-04-17"]')).toBeFocused()
    await expect(calendar.locator('[data-date="2026-04-18"]')).toBeDisabled()
    await p.keyboard.press('Escape')
    await expect(pick).toBeFocused()
    expect(await formPosition(p)).toEqual(before)
    await expect(pick).toContainText('选择起止日期')
    await pick.click()
    await calendar.locator('[data-date="2026-04-03"]').click()
    await expect(apply).toBeDisabled()
    await calendar.locator('[data-date="2026-04-10"]').click()
    await expect(apply).toBeEnabled()
    const scan = await new AxeBuilder({ page: p })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
      .analyze()
    expect(scan.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
    await apply.click()
    await button(p, '手动输入时段 2').click()
    await expect(p.getByLabel('时段 2 开始日期')).toHaveValue('2026-04-03')
    await expect(p.getByLabel('时段 2 结束日期')).toHaveValue('2026-04-10')
    await button(p, '应用区间').click()
    await expect(button(p, '2 个回测时段')).toHaveAttribute('title', /2026-04-03 至 2026-04-10 · 5 个结算日/)
    await p.reload()
    await button(p, '2 个回测时段').click()
    await expect(pick).toContainText('2026-04-03')
    expect(await p.locator('.modal-body').evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  })
})

test('多时段 CUDA 回测按同一组合联动曲线、热图、月度、明细和历史，导出区分当前与全部时段', async ({
  page: p,
}) => {
  const devices: Devices = await (await p.request.get('/api/devices')).json()
  test.skip(!devices.cards.some((d) => d.available), '需要兼容的 CUDA GPU')
  const errors: string[] = []
  p.on('pageerror', (e) => errors.push(e.message))
  await open(p)
  await button(p, '按年添加').click()
  await button(p, '应用区间').click()
  const created = p.waitForResponse((r) => r.url().endsWith('/api/jobs') && r.ok())
  const fetched = p.waitForResponse((r) => r.url().includes('/api/runs/') && r.ok(), { timeout: 90000 })
  await button(p, '运行回测').click()
  const job = await (await created).json()
  expect(job.total).toBe(36)
  const report: Run = await (await fetched).json()
  const years = report.extraResults!
  expect(years[0].rows[3]).not.toHaveProperty('curves')
  expect(years[0].rows[3]).not.toHaveProperty('periods')
  expect(years.map((y) => [y.start, y.end])).toEqual([
    ['2024-01-02', '2024-12-31'],
    ['2025-01-01', '2025-12-31'],
  ])
  await expect(tab(p, '时段对比')).toHaveAttribute('aria-selected', 'true')
  const rows = p.locator('.period-table tbody tr')
  const combo = p.getByLabel('查看参数组合', { exact: true })
  await expect(rows).toHaveCount(3)
  await choose(p, '查看参数组合', /^#03/)
  await button(p, '查看时段 2').click()
  await expect(combo).toContainText('组合 #03')
  await expect(p.locator('.metrics dd').first()).toHaveText(metric('total', years[0].rows[2].metrics.total))
  await expect(rows.last()).toContainText(metric('total', years[1].rows[2].metrics.total))
  await expect(p.getByRole('slider')).toHaveAttribute('aria-valuemax', String(years[0].dates.length))
  await p.getByRole('radio', { name: '全部组合' }).check()
  await choose(p, '对比指标', '夏普比率')
  await choose(p, '查看参数组合', /^#12/)
  await expect(rows).toHaveCount(2)
  await expect(rows.last()).toHaveAttribute('data-selected', 'true')
  await choose(p, '查看参数组合', /^#03/)
  await expect(rows).toHaveCount(10)
  expect(await p.locator('.period-table').evaluate((el) => el.scrollHeight <= el.clientHeight)).toBe(true)
  const target = p.getByRole('button', { name: /组合 #04，时段 3，夏普比率/ })
  await expect(target).toHaveText(metric('sharpe', years[1].rows[3].metrics.sharpe))
  await target.click()
  await expect(combo).toContainText('组合 #04')
  await expect(p.getByRole('radio', { name: /^时段 3，/ })).toBeChecked()
  await expect(p.locator('.metrics dd').first()).toHaveText(metric('total', years[1].rows[3].metrics.total))
  const full = await download(p)
  expect(full.lines).toHaveLength(37)
  expect(full.lines[36]).toContain(String(years[1].rows[11].metrics.total))
  expect(full.lines[13]).toContain('"时段 2","2024-01-02","2024-12-31"')
  await tab(p, '参数热图').click()
  await expect(p.locator('.sensitivity button[aria-pressed=true]')).toContainText('#04')
  await tab(p, '月度收益').click()
  await expect(p.locator('.heatmap tbody tr')).toHaveCount(1)
  await expect(p.locator('.heatmap tbody tr')).toContainText('2025')
  await tab(p, '逐日明细').click()
  await expect(p.locator('.reports tbody tr').first()).toContainText(years[1].dates.at(-1)!)
  const requested = p.waitForResponse(
    (r) =>
      r.url().endsWith('/api/runs/row') &&
      r.request().postDataJSON().window === 1 &&
      r.request().postDataJSON().index === 3 &&
      r.ok(),
  )
  await choose(p, '报表时段', /^时段 2 /)
  const detail = await (await requested).json()
  const fullReport: Run = await (await p.request.get('/api/runs/' + job.id)).json()
  expect(detail).toEqual(fullReport.extraResults![0].rows[3])
  const daily = await download(p)
  expect(daily.name).toContain('2024-01-02_2024-12-31')
  expect(daily.lines).toHaveLength(1 + years[0].dates.length)
  expect(daily.lines[1]).toContain(years[0].dates[0])
  expect(daily.lines[1]).toContain(String(fullReport.extraResults![0].rows[3].curves.gain[0]))
  await button(p, '设置时段').click()
  await button(p, '清空对比时段').click()
  await button(p, '应用区间').click()
  await button(p, '上次结果 · 恢复').click()
  await expect(button(p, '3 个回测时段')).toBeVisible()
  await p.reload()
  await expect(rows).toHaveCount(3)
  await p.getByRole('link', { name: '回测记录', exact: true }).click()
  const saved = p.getByRole('row').filter({ hasText: '跨时段测试' }).first()
  await expect(saved).toContainText('12 组 × 3 段')
  await saved.getByRole('button', { name: '打开' }).click()
  await expect(rows).toHaveCount(3)
  await p.setViewportSize({ width: 320, height: 780 })
  const focus = await new AxeBuilder({ page: p }).withRules(['scrollable-region-focusable']).analyze()
  expect(focus.violations.map((v) => v.nodes.map((n) => n.target))).toEqual([])
  expect(errors).toEqual([])
})

test('固定因子也能按季回测，较多时段用下拉切换', async ({ page: p }) => {
  const devices: Devices = await (await p.request.get('/api/devices')).json()
  test.skip(!devices.cards.some((d) => d.available), '需要兼容的 CUDA GPU')
  await open(p, true)
  await button(p, '按季添加').click()
  await button(p, '应用区间').click()
  const done = p.waitForResponse((r) => r.url().includes('/api/runs/') && r.ok(), { timeout: 90000 })
  await button(p, '运行回测').click()
  const report: Run = await (await done).json()
  expect(report.rows).toHaveLength(1)
  expect(report.extraResults).toHaveLength(8)
  await expect(p.locator('.period-table tbody tr')).toHaveCount(9)
  await expect(p.getByRole('radio', { name: '全部组合' })).toHaveCount(0)
  await p.setViewportSize({ width: 320, height: 720 })
  const menu = p.getByLabel('查看回测时段')
  await choose(p, '查看回测时段', /^时段 9 /)
  await expect(button(p, '查看时段 9')).toHaveAttribute('aria-pressed', 'true')
  await expect(p.locator('.metrics dd').first()).toHaveText(
    metric('total', report.extraResults![7].rows[0].metrics.total),
  )
  await expect(p.getByRole('slider')).toHaveAttribute(
    'aria-valuemax',
    String(report.extraResults![7].dates.length),
  )
  expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
  await button(p, '查看主时段').click()
  await expect(menu).toContainText('主时段')
  expect((await download(p)).lines).toHaveLength(10)
})
