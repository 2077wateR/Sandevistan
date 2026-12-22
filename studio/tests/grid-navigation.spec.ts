import { expect, test, type Page, type Route } from '@playwright/test'
import { type Bootstrap, type RunView } from '../src/model.ts'

const runId = 'grid-navigation'
const gridRows = (count: number) =>
  Array.from({ length: count }, (_, id) => {
    const total = (id + 1) / 100
    const gain = [0, total / 2, total]
    return {
      id,
      params: { window: id + 3 },
      metrics: { total, sharpe: count - id },
      preview: gain,
      curves: { gain, draw: [], daily: [], ic: [], rankIc: [], turnover: [] },
      periods: { '2025': total, '2025-01': total },
    }
  })

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

async function openGrid(
  page: Page,
  {
    rowGate,
    pageGate,
    icGate,
    initialRowGate,
    count = 21,
    state = 'done',
  }: {
    rowGate?: Promise<void>
    pageGate?: Promise<void>
    icGate?: Promise<void>
    initialRowGate?: Promise<void>
    count?: number
    state?: RunView['state']
  },
) {
  const rows = gridRows(count)
  const briefs = rows.map(({ id, params, metrics, preview }) => ({ id, params, metrics, preview }))
  const boot: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const config = {
    ...boot.defaults,
    name: '分页回归',
    code: 'score = pct_change(close, window)',
    axes: [{ name: 'window', values: rows.map((row) => row.params.window) }],
  }
  const run: RunView = {
    id: runId,
    config,
    source: boot.datasets[0],
    state,
    stream: true,
    paged: true,
    count: state === 'done' ? rows.length : rows.length + 1,
    counts: [rows.length],
    bestId: 0,
    rows: [],
    time: '2025-01-07',
    seconds: 1,
    node: null,
    device: 'GPU',
    ordinal: 1,
    dates: ['2025-01-02', '2025-01-03', '2025-01-06'],
    baseDate: '2024-12-31',
    benchmark: null,
  }
  const history = [{ ...run, best: rows[0].metrics, params: rows[0].params }]
  await page.route('**/api/bootstrap', (route) => route.fulfill({ json: { ...boot, history, job: null } }))
  await page.route('**/api/runs/' + runId, (route) => route.fulfill({ json: run }))
  await page.route('**/api/runs/row', async (route) => {
    const { index } = route.request().postDataJSON()
    if (index === 0) await initialRowGate
    if (index === 1) await rowGate
    await route.fulfill({ json: rows[index] })
  })
  await page.route('**/api/runs/page', async (route: Route) => {
    const { offset, limit, field } = route.request().postDataJSON()
    if (offset > 0) await pageGate
    if (field === 'ic_mean') await icGate
    await route.fulfill({ json: { rows: briefs.slice(offset, offset + limit), count: rows.length, offset } })
  })
  await page.route('**/api/runs/selection', (route) =>
    route.fulfill({
      json: [
        route
          .request()
          .postDataJSON()
          .ids.map((id: number) => briefs[id]),
      ],
    }),
  )
  await page.goto('/')
  await expect(page.getByRole('button', { name: '查看组合 01', exact: true })).toBeVisible()
}

test('暂停的网格可以直接下载所有已保存组合', async ({ page }) => {
  const detail = deferred()
  try {
    await openGrid(page, { initialRowGate: detail.promise, state: 'paused' })
    await page.evaluate(() => {
      // Chromium sends anchor downloads outside Playwright's page request routing.
      const click = HTMLAnchorElement.prototype.click
      HTMLAnchorElement.prototype.click = function () {
        if (this.download && this.href.includes('/export?')) {
          document.body.dataset.downloadUrl = this.href
          document.body.dataset.downloadName = this.download
        } else click.call(this)
      }
    })
    await page.getByRole('button', { name: '导出已完成 CSV', exact: true }).press('Enter', { timeout: 5000 })
    const body = page.locator('body')
    await expect(body).toHaveAttribute('data-download-url', /grid-navigation\/export\?window=0&view=grid/)
    await expect(body).toHaveAttribute('data-download-name', /_已完成网格\.csv$/)
  } finally {
    detail.resolve()
  }
})

test('换组合等待曲线时，图表的位置和尺寸保持稳定', async ({ page }) => {
  const gate = deferred()
  await openGrid(page, { rowGate: gate.promise })
  const plot = page.locator('.performance .plot')
  await expect(plot).toHaveAttribute('aria-valuetext', /\+1\.00%/)
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
  const geometry = () =>
    plot.evaluate((el) => ({ top: el.getBoundingClientRect().top + scrollY, height: el.clientHeight }))
  const original = await geometry()
  await page.getByRole('button', { name: '查看组合 02', exact: true }).click()
  try {
    await expect(page.locator('.performance').getByRole('status')).toHaveText('正在加载曲线')
    await expect(plot).toHaveAttribute('aria-valuetext', /\+1\.00%/)
    expect(await geometry()).toEqual(original)
  } finally {
    gate.resolve()
  }
  await expect(plot).toHaveAttribute('aria-valuetext', /\+2\.00%/)
  expect(await geometry()).toEqual(original)
})

test('热图、因子分析和月度收益切换时保留页面滚动位置', async ({ page }) => {
  await page.setViewportSize({ width: page.viewportSize()!.width, height: 1050 })
  const gate = deferred()
  await openGrid(page, { icGate: gate.promise })
  await expect(page.locator('.metrics')).toBeVisible()
  await page.waitForLoadState('networkidle')
  const grid = page.getByRole('tab', { name: /网格结果/ })
  const scroll = () => page.evaluate(() => window.scrollY)
  const goToBottom = async () => {
    await page.evaluate(() => window.scrollTo(0, document.scrollingElement!.scrollHeight))
    const y = await scroll()
    expect(y).toBeGreaterThan(200)
    return y
  }
  const heat = page.getByRole('tab', { name: '参数热图', exact: true })
  const ic = page.getByRole('tab', { name: '因子分析', exact: true })
  const monthly = page.getByRole('tab', { name: '月度收益', exact: true })
  let original = await goToBottom()
  await heat.click()
  await expect(page.locator('.sensitivity button').first()).toBeVisible()
  expect(await scroll()).toBe(original)
  await grid.click()
  await expect(page.locator('.grid-table tbody tr')).toHaveCount(10)
  original = await goToBottom()
  await ic.click()
  try {
    await expect(page.locator('.reports').getByText('正在加载', { exact: true })).toBeVisible()
    expect(await scroll()).toBe(original)
  } finally {
    gate.resolve()
  }
  await expect(page.locator('.grid-table tbody tr')).toHaveCount(10)
  expect(await scroll()).toBe(original)
  await expect(ic).toBeFocused()
  await ic.press('ArrowRight')
  await expect(monthly).toBeFocused()
  await expect(page.locator('.heatmap tbody tr')).toHaveCount(1)
  expect(await scroll()).toBe(original)
  await page.evaluate(() => window.scrollTo(0, 0))
  await expect.poll(() => page.locator('.reports > div').evaluate((el) => el.style.minHeight)).toBe('')
})

test('网格翻页保留滚动位置和分页焦点，包括只有一行的末页', async ({ page }) => {
  const gate = deferred()
  await openGrid(page, { pageGate: gate.promise })
  const next = page.getByRole('button', { name: '下一页', exact: true })
  await next.scrollIntoViewIfNeeded()
  const scroll = () => page.evaluate(() => window.scrollY)
  const original = await scroll()
  expect(original).toBeGreaterThan(0)
  await next.focus()
  await next.press('Enter')
  try {
    await expect(page.locator('.reports').getByText('正在加载', { exact: true })).toBeVisible()
    await expect(next).toBeFocused()
    await expect(page.getByRole('button', { name: '查看组合 01', exact: true })).toBeVisible()
    expect(await scroll()).toBe(original)
  } finally {
    gate.resolve()
  }
  await expect(page.getByRole('button', { name: '第 2 页', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
  await expect(page.getByRole('button', { name: '查看组合 11', exact: true })).toBeVisible()
  await expect(next).toBeFocused()
  expect(await scroll()).toBe(original)
  await page.getByRole('button', { name: '第 3 页', exact: true }).click()
  await expect(page.getByRole('button', { name: '第 3 页', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
  await expect(page.locator('.grid-table tbody tr.selectable')).toHaveCount(1)
  expect(await scroll()).toBe(original)
})

test('翻页期间保留总数，选中框始终居中且页码原位更新', async ({ page }) => {
  const gate = deferred()
  await openGrid(page, { pageGate: gate.promise, count: 101 })
  const pager = page.getByRole('navigation', { name: '报表分页' })
  const footer = page.locator('.reports .pages')
  const total = footer.getByText('共 101 组', { exact: true })
  const buttons = pager.locator('button[data-page]')
  const current = pager.locator('button[aria-current="page"]')
  const slots = () =>
    pager.locator(':scope > :not(:first-child, :last-child)').evaluateAll((items) =>
      items.map((item) => {
        const rect = item.getBoundingClientRect()
        return [rect.x, rect.width, getComputedStyle(item).transform]
      }),
    )
  const currentPosition = () =>
    current.evaluate((button) => {
      const rect = button.getBoundingClientRect()
      return rect.x + rect.width / 2
    })
  await expect(current).toHaveText('1')
  const third = pager.getByRole('button', { name: '第 3 页', exact: true })
  await third.scrollIntoViewIfNeeded()
  const nav = (await pager.boundingBox())!
  const center = nav.x + nav.width / 2
  expect(await currentPosition()).toBeCloseTo(center, 1)
  await expect(buttons).toHaveText(['1', '2', '3'])
  const positions = await slots()
  await third.click()
  try {
    await expect(footer.getByText('正在加载', { exact: true })).toBeVisible()
    await expect(total).toBeVisible()
    expect(await slots()).toEqual(positions)
  } finally {
    gate.resolve()
  }
  await expect(current).toHaveText('3')
  expect(await currentPosition()).toBeCloseTo(center, 1)
  await expect(third).toBeFocused()
  await expect(buttons).toHaveText(['1', '2', '3', '4', '5'])
  expect(await slots()).toEqual(positions)
  await pager.getByRole('button', { name: '第 5 页', exact: true }).click()
  await expect(pager.getByRole('button', { name: '第 5 页', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
  const next = pager.getByRole('button', { name: '下一页', exact: true })
  await next.press('Enter')
  await expect(current).toHaveText('6')
  expect(await currentPosition()).toBeCloseTo(center, 1)
  await expect(buttons).toHaveText(['4', '5', '6', '7', '8'])
  expect(await slots()).toEqual(positions)
  await expect(next).toBeFocused()
})
