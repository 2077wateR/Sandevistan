import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import type { Bootstrap } from '../src/model.ts'
import { choose } from './controls.ts'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })

test.beforeEach(async ({ page }) => {
  const info = await (await page.request.get('/api/bootstrap')).json()
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({
      json: {
        ...info,
        history: [],
        job: null,
        nodes: [],
      },
    }),
  )
})

test('策略库直接展示 World Alpha，因子编辑器从库中选择策略', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  const heading = page.locator('.work-name h1')
  const originalName = await heading.innerText()
  const savedId = () => page.evaluate(() => JSON.parse(localStorage.getItem('sdv-studio-1') ?? '{}').id)
  const originalId = await savedId()
  expect(originalId).toBeTruthy()
  await button(page, '导航菜单').click()
  await page.getByRole('link', { name: '策略库', exact: true }).click()
  const librarySearch = page.getByRole('searchbox', { name: '搜索策略' })
  const catalog = page.getByRole('region', { name: 'World Alpha' })
  await librarySearch.fill('World Alpha')
  await expect(catalog.getByRole('article')).toHaveCount(82)

  await button(page, '策略模板').click()
  const templates = page.getByRole('dialog', { name: '策略模板' })
  await templates.getByRole('searchbox', { name: '搜索策略' }).fill('World Alpha')
  await expect(templates.getByText('没有匹配的策略')).toBeVisible()
  await templates.getByRole('button', { name: '关闭', exact: true }).click()
  await librarySearch.fill('Alpha031')
  await expect(catalog.getByRole('article')).toHaveCount(1)

  const checked = page.waitForResponse(
    (response) =>
      response.url().endsWith('/api/validate') &&
      response.request().postDataJSON()?.strategyId === 'alpha031',
  )
  await catalog.getByRole('button', { name: '打开工作台 · Alpha031' }).press('Enter')
  const reply = await checked
  expect(reply.ok()).toBeTruthy()
  expect((await reply.json()).count).toBe(2000)
  expect(reply.request().postDataJSON().runtimePeriods).toBe(true)
  await expect(heading).toHaveText('Alpha031')
  const alphaId = await savedId()
  expect(alphaId).not.toBe(originalId)

  await button(page, '选择策略').click()
  const picker = page.getByRole('dialog', { name: '切换策略' })
  const pickerSearch = picker.getByRole('searchbox', { name: '搜索策略' })
  await expect(pickerSearch).toBeFocused()
  await pickerSearch.fill('World Alpha')
  await expect(picker.locator('.operator-list button')).toHaveCount(82)
  await pickerSearch.fill(originalName)
  await picker.locator('.operator-list button').filter({ hasText: originalName }).press('Enter')
  await expect(heading).toHaveText(originalName)
  expect(await savedId()).toBe(originalId)

  await button(page, '选择策略').click()
  await pickerSearch.fill('Alpha031')
  await picker.locator('.operator-list button').filter({ hasText: 'World Alpha' }).press('Enter')
  await expect(heading).toHaveText('Alpha031')
  expect(await savedId()).toBe(alphaId)
})

test('模板弹窗点击遮罩或按 Esc 保持打开，点击关闭后加载完成也不会再次打开', async ({ page }) => {
  let resume!: () => void
  const paused = new Promise<void>((resolve) => {
    resume = resolve
  })
  const forms = /\/(?:assets\/Forms-[^/]+\.js|src\/Forms\.tsx)(?:\?.*)?$/
  await page.route(forms, async (r) => {
    await paused
    await r.continue()
  })
  await page.goto('/')
  await page.getByRole('link', { name: '策略库', exact: true }).click()
  const trigger = button(page, '策略模板')
  const modal = page.getByRole('dialog', { name: '策略模板' })
  const request = page.waitForRequest(forms)
  await trigger.click()
  await request
  try {
    await expect(modal).toBeVisible()
    await page.mouse.click(10, 10)
    await expect(modal).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(modal).toBeVisible()
    await modal.getByRole('button', { name: '关闭', exact: true }).click()
    await expect(modal).toBeHidden()
    await expect(trigger).toBeFocused()
  } finally {
    resume()
  }
  await trigger.click()
  await expect(modal.locator('.operator-list button').first()).toBeVisible()
  await modal.evaluate((el) => el.removeAttribute('closedby'))
  await page.mouse.click(10, 10)
  for (let press = 0; press < 4; press++) await page.keyboard.press('Escape')
  await expect(modal).toBeVisible()
  await modal.getByRole('button', { name: '关闭', exact: true }).press('Enter')
  await expect(modal).toBeHidden()
  await expect(trigger).toBeFocused()
})

test('隐藏页面和弹窗滚动条后仍能用滚轮浏览内容', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 540 })
  await page.goto('/')
  await expect(page.locator('.cm-scroller')).toHaveCSS('scrollbar-width', 'none')
  await expect(page.locator('html')).toHaveCSS('scrollbar-width', 'none')
  await page.mouse.move(4, 240)
  await page.mouse.wheel(0, 300)
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(0)

  await button(page, '回测配置').click()
  const body = page.locator('.modal-body.settings')
  await expect(body).toHaveCSS('scrollbar-width', 'none')
  await body.hover()
  const before = await body.evaluate((el) => el.scrollTop)
  await page.mouse.wheel(0, 240)
  await expect.poll(() => body.evaluate((el) => el.scrollTop)).toBeGreaterThan(before)
})

test('1024 像素宽度可完整显示三参数网格和因子分析，再缩窄时固定列保持分隔', async ({ page }) => {
  const info = await (await page.request.get('/api/bootstrap')).json()
  const params = { window: 16, period: 10, weight: 0.75 }
  const axes = Object.entries(params).map(([name, value]) => ({ name, values: [value] }))
  const metrics = {
    total: 0.121,
    annual_return: 0.1241,
    sharpe: 1.11,
    max_drawdown: -0.158,
    win_rate: 0.512,
    ic_mean: -0.01231,
    icir: -0.134,
    ic_std: 0.0004,
    ic_win_rate: 0.566,
    rank_ic_mean: 0.0324,
    rank_icir: 0.012,
    rank_ic_win_rate: 0.58,
    valid_days: 371,
  }
  const report = {
    id: 'three-params',
    config: { ...info.defaults, axes },
    source: info.datasets[0],
    device: 'GPU',
    seconds: 1,
    dates: ['2025-01-02', '2025-01-03'],
    benchmark: { gain: [0, 0] },
    rows: [{ id: 0, params, metrics, curves: { gain: [0, 0.121] } }],
  }
  await page.route('**/api/bootstrap', (r) =>
    r.fulfill({ json: { ...info, job: null, nodes: [], history: [report] } }),
  )
  await page.route('**/api/runs/' + report.id, (r) => r.fulfill({ json: report }))
  await page.setViewportSize({ width: 1024, height: 768 })
  await page.goto('/')
  const grid = page.locator('.reports .table-scroll')
  await expect(grid).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  for (const tab of ['网格结果', '因子分析']) {
    await page.getByRole('tab', { name: new RegExp(tab) }).click()
    await expect(grid).toContainText('weight')
    expect(await grid.evaluate((el) => el.scrollWidth - el.clientWidth), tab).toBe(0)
  }
  await page.setViewportSize({ width: 768, height: 768 })
  await expect(button(page, '向右滚动表格')).toBeEnabled()
  await grid.hover()
  await expect(grid).toHaveCSS('scrollbar-width', 'none')
  await expect(page.locator('.reports .table-frame > [data-axis]')).toBeHidden()
  await grid.press('ArrowRight')
  await expect.poll(() => grid.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0)
  const first = grid.locator('thead th').first()
  await expect(first).not.toHaveCSS('box-shadow', 'none')
  await button(page, '向右滚动表格').click()
  await expect(button(page, '详情')).toBeInViewport()
  await expect(first).toBeInViewport()
})

test('复制策略保留收藏过滤和活动策略，只有点打开才切换工作台', async ({ page }) => {
  await page.goto('/#library')
  const cards = page.locator('.library-cards .strategy')
  await expect(cards).toHaveCount(1)
  const name = await cards.locator('h3').innerText()
  await button(page, '收藏策略').click()
  await button(page, '只看收藏').click()
  await page.getByRole('searchbox').fill(name)
  const active = () => page.evaluate(() => JSON.parse(localStorage.getItem('sdv-studio-1')!).id)
  const original = await active()
  for (const [n, suffix] of [' · 副本', ' · 副本 2'].entries()) {
    await cards
      .filter({ has: page.getByRole('heading', { name, exact: true }) })
      .getByRole('button', { name: '复制策略' })
      .click()
    await expect(cards).toHaveCount(n + 2)
    await expect(cards.first().locator('h3')).toHaveText(name + suffix)
    await expect(page).toHaveURL(/#library$/)
    expect(await active()).toBe(original)
  }
  await button(page, '打开工作台').click()
  await expect(page.locator('.work-name h1')).toHaveText(name + ' · 副本 2')
  expect(await active()).not.toBe(original)
  await page.reload()
  await expect(page.locator('.work-name h1')).toHaveText(name + ' · 副本 2')
})

test('应用网格会聚焦并解释空字段及重复取值，改正后可继续', async ({ page }) => {
  await page.goto('/')
  await button(page, '编辑网格').click()
  await button(page, '添加参数').click()
  const fields = page.locator('.axis-edit').last().locator('input[required]')
  const name = fields.first(),
    values = fields.last()
  await button(page, '应用网格').click()
  await expect(name).toBeFocused()
  await expect(name).toHaveAccessibleDescription('请填写参数名')
  await expect(values).toHaveAccessibleDescription('请填写候选值')
  await name.fill('volatility')
  await values.fill('2,2')
  await button(page, '应用网格').click()
  await expect(values).toBeFocused()
  await expect(values).toHaveAccessibleDescription('请移除重复的参数值')
  await values.fill('2,3')
  await expect(page.locator('.axis-edit input[aria-invalid="true"]')).toHaveCount(0)
  await button(page, '应用网格').click()
  await expect(page.getByRole('dialog')).toBeHidden()
})

test('回测配置可用复选框启用或关闭基准，导入入口在数据库', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  const open = button(page, '回测配置')
  const settings = page.getByRole('dialog', { name: '回测配置' })
  const benchmark = settings.getByRole('checkbox', { name: '对照基准' })
  await open.click()
  await expect(benchmark).toBeChecked()
  await expect(benchmark).toHaveAccessibleDescription('可交易标的等权')
  await expect(settings.getByRole('button', { name: /添加 CSV|添加 Parquet/ })).toHaveCount(0)
  await benchmark.press('Space')
  await expect(benchmark).not.toBeChecked()
  await button(page, '应用配置').click()
  await page.reload()
  await open.click()
  await expect(benchmark).not.toBeChecked()
  await benchmark.check()
  await expect(benchmark).toBeChecked()
  await button(page, '应用配置').click()
  await page.reload()
  await open.click()
  await expect(benchmark).toBeChecked()
  await settings.getByRole('button', { name: '关闭' }).click()
  await page.goto('/#database')
  await expect(button(page, '添加 CSV')).toBeVisible()
  await expect(button(page, '添加 Parquet')).toBeVisible()
})

test('年化无风险利率默认是 0%，支持手动选择并恢复默认', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  const open = button(page, '回测配置')
  const rate = page.getByRole('combobox', { name: '年化无风险利率' })
  const option = (name: string, selected?: boolean) =>
    page.getByRole('option', { name, exact: true, selected })
  await open.click()
  await rate.press('Space')
  await expect(option('0%（默认）', true)).toBeVisible()
  await expect(option('按市场自动匹配')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await expect(rate).toBeFocused()
  await choose(page, '年化无风险利率', '美国国债')
  await button(page, '应用配置').click()
  await page.reload()
  await open.click()
  await rate.click()
  await expect(option('美国国债', true)).toBeVisible()
  await option('0%（默认）').click()
  await button(page, '应用配置').click()
  await page.reload()
  await open.click()
  await rate.click()
  await expect(option('0%（默认）', true)).toBeVisible()
})

test('旧自动匹配配置打开时选中 0%', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({
      json: {
        ...info,
        defaults: { ...info.defaults, riskFreeCurve: 'auto' },
        history: [],
        job: null,
        nodes: [],
      },
    }),
  )
  await page.goto('/')
  await button(page, '回测配置').click()
  await page.getByRole('combobox', { name: '年化无风险利率' }).press('Space')
  await expect(page.getByRole('option', { name: '0%（默认）', selected: true })).toBeVisible()
  await expect(page.getByRole('option', { name: '按市场自动匹配' })).toHaveCount(0)
})

test('关闭基准的报表只导出策略收益，IC 图仍可查看 Rank IC', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const defaults = { ...info.defaults, useBenchmark: false, axes: [] }
  const returns = [0.01, 0.02]
  const report = {
    id: 'no-benchmark',
    config: defaults,
    source: info.datasets[0],
    seconds: 1,
    device: 'GPU',
    baseDate: '2024-02-01',
    dates: ['2024-02-02', '2024-02-03'],
    benchmark: null,
    rows: [
      {
        id: 0,
        params: {},
        metrics: { total: 0.02, sharpe: 1 },
        curves: {
          gain: returns,
          daily: returns,
          draw: [0, 0],
          turnover: [0, 0],
          ic: returns,
          rankIc: returns,
        },
      },
    ],
  }
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({ json: { ...info, defaults, nodes: [], job: null, history: [report] } }),
  )
  await page.route('**/api/runs/' + report.id, (route) => route.fulfill({ json: report }))
  await page.goto('/')
  const plot = page.locator('.plot-shell')
  await expect(plot.getByRole('slider')).toBeVisible()
  await expect(plot.getByRole('button', { name: '等权基准' })).toHaveCount(0)
  await plot.getByRole('radio', { name: 'IC', exact: true }).check()
  await expect(plot.getByRole('button', { name: 'Rank IC' })).toBeVisible()
  await page.getByRole('tab', { name: '逐日明细' }).click()
  await expect(page.getByRole('columnheader', { name: /基准/ })).toHaveCount(0)
  const download = page.waitForEvent('download')
  await button(page, '导出 CSV').click()
  const csv = await readFile(await (await download).path(), 'utf8')
  expect(csv).toContain('累计收益')
  expect(csv).not.toContain('基准')
})

test('顶部行情只选股票池，取消或重选不改草稿，日期和完整配置各自打开', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const demo = info.datasets.find((d) => d.id === 'demo')!
  const other = { ...demo, id: 'csv-' + 'a'.repeat(20), name: '自选池' }
  const small = { ...other, id: 'csv-' + 'b'.repeat(20), count: 3, start: '2025-01-02' }
  const defaults = {
    ...info.defaults,
    dataset: demo.id,
    topK: 20,
    start: '2024-01-02',
    end: '2025-12-31',
    extraRanges: [{ start: '2024-02-01', end: '2024-03-01' }],
  }
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({ json: { ...info, defaults, datasets: [demo, other, small], history: [], job: null } }),
  )
  await page.goto('/')
  const saved = () => page.evaluate(() => JSON.parse(localStorage.getItem('sdv-studio-1')!).list[0].config)
  const market = page.getByRole('combobox', { name: '选择股票池' })
  const list = page.getByRole('listbox')
  await page.locator('.market-btn').click()
  await expect(list.getByRole('option')).toHaveCount(3)
  await expect(page.locator('dialog[open]')).toHaveCount(0)
  await expect(list.getByRole('option', { name: /^模拟市场/ })).toBeFocused()
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Escape')
  await expect(market).toBeFocused()
  expect(await saved()).toEqual(defaults)
  await market.press('Enter')
  await list.getByRole('option', { name: /^模拟市场/ }).click()
  await expect(list).toBeHidden()
  await expect(button(page, '撤销修改')).toHaveCount(0)
  await market.click()
  await list.getByRole('option', { name: /自选池.*160 个标的/ }).click()
  await expect(market).toContainText('自选池')
  expect(await saved()).toEqual({ ...defaults, dataset: other.id })
  await market.click()
  await list.getByRole('option', { name: /自选池.*3 个标的/ }).click()
  await expect(page.locator('.date-btn')).toContainText(small.start)
  await expect(page.getByText('已选用自选池，回测区间已切换为全部交易日')).toBeVisible()
  expect(await saved()).toEqual({
    ...defaults,
    dataset: small.id,
    topK: small.count,
    start: small.start,
    end: small.end,
    extraRanges: undefined,
  })
  await button(page, '撤销修改').click()
  expect(await saved()).toEqual({ ...defaults, dataset: other.id })
  await page.locator('.date-btn').click()
  const periods = page.getByRole('dialog', { name: '回测区间' })
  await expect(periods.getByText('主时段', { exact: true })).toBeVisible()
  await expect(periods.getByRole('heading', { name: '对比时段' })).toBeVisible()
  await expect(button(page, '应用区间')).toBeVisible()
  await expect(periods.getByRole('combobox')).toHaveCount(0)
  await expect(periods.getByRole('spinbutton')).toHaveCount(0)
  await periods.getByRole('button', { name: '关闭', exact: true }).click()
  await button(page, '回测配置').click()
  const settings = page.getByRole('dialog', { name: '回测配置' })
  await expect(settings.getByRole('combobox', { name: '行情数据 · 日线' })).toBeVisible()
  await expect(settings.getByRole('combobox', { name: '信号成交时间' })).toBeVisible()
  await expect(settings.getByRole('combobox', { name: '组合构建' })).toHaveCount(0)
  await expect(page.getByLabel('因子策略代码')).toContainText('portfolio =')
})

test('手机显示当前 GPU 状态和行情，节点表单聚焦错误并阻止无效请求', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 })
  await page.route('**/api/devices', (r) =>
    r.fulfill({
      json: {
        cuda: '12.8',
        error: null,
        cards: [{ index: 0, available: true, capability: '8.6', name: '测试 GPU' }],
      },
    }),
  )
  const submitted: string[] = []
  await page.route('**/api/nodes**', (r) => {
    submitted.push(r.request().url())
    return r.abort()
  })
  await page.goto('/')
  const gpu = button(page, '选择计算设备')
  await expect(gpu).toBeVisible()
  const target = (await gpu.boundingBox())!
  expect(Math.min(target.width, target.height)).toBeGreaterThanOrEqual(44)
  await page.locator('.market-btn').click()
  await expect(page.getByRole('listbox')).toBeInViewport({ ratio: 1 })
  await expect(page.locator('dialog[open]')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await page.goto('/#devices')
  const status = page.locator('.gpu-head .status').first()
  await expect(status).toHaveText('可用')
  expect(await status.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThan(10)
  await button(page, '添加远程 GPU').click()
  await button(page, '保存节点').click()
  const name = page.getByLabel('节点名称')
  const host = page.getByLabel('SSH 主机')
  await expect(name).toBeFocused()
  await expect(name).toHaveAccessibleDescription('请填写节点名称')
  await expect(host).toHaveAttribute('aria-invalid', 'true')
  await expect(host).toHaveAccessibleDescription('请填写 SSH 主机')
  const other = await page.context().newPage()
  await other.goto('/')
  await other.evaluate(() => localStorage.setItem('sdv-language', 'en-US'))
  await expect(page.getByLabel('SSH host')).toHaveAccessibleDescription('Enter a value for SSH host')
  await other.evaluate(() => localStorage.removeItem('sdv-language'))
  await expect(host).toHaveAccessibleDescription('请填写 SSH 主机')
  await other.close()
  await name.fill('测试')
  await host.fill('invalid.example')
  const port = page.getByLabel('端口')
  await port.fill('65536')
  await button(page, '保存节点').click()
  await expect(port).toBeFocused()
  await expect(port).toHaveAccessibleDescription(/1.*65535/)
  expect(submitted).toEqual([])
})
