import { expect, test, type Page, type Route } from '@playwright/test'
import { type Bootstrap, type RunView } from '../src/model.ts'

const runId = 'grid-navigation'
const rows = Array.from({ length: 21 }, (_, id) => {
  const total = (id + 1) / 100
  const gain = [0, total / 2, total]
  return {
    id,
    params: { window: id + 3 },
    metrics: { total, sharpe: 21 - id },
    preview: gain,
    curves: { gain, draw: [], daily: [], ic: [], rankIc: [], turnover: [] },
    periods: {},
  }
})
const briefs = rows.map(({ id, params, metrics, preview }) => ({ id, params, metrics, preview }))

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
  }: {
    rowGate?: Promise<void>
    pageGate?: Promise<void>
  },
) {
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
    state: 'done',
    stream: true,
    paged: true,
    count: rows.length,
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
    if (index === 1) await rowGate
    await route.fulfill({ json: rows[index] })
  })
  await page.route('**/api/runs/page', async (route: Route) => {
    const { offset, limit } = route.request().postDataJSON()
    if (offset > 0) await pageGate
    await route.fulfill({ json: { rows: briefs.slice(offset, offset + limit), count: rows.length, offset } })
  })
  await page.goto('/')
  await expect(page.getByRole('button', { name: '查看组合 01', exact: true })).toBeVisible()
}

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
