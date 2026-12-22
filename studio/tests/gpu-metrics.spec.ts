import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import type { GPU, NodeConfig } from '../src/model.ts'

const node: NodeConfig = {
  id: 'studio-node',
  host: 'compute.invalid',
  name: '远端 GPU',
  port: 2222,
  root: '',
  platform: 'windows',
  auth: 'password',
  hasPassword: true,
}
const gpu = (uuid: string, index: number): GPU => ({
  uuid,
  index,
  name: 'NVIDIA ' + uuid,
  available: true,
  total: 8192,
  capability: '8.6',
})
const reading = (used: number, utilization: number | null, temperature: number | null) => ({
  used,
  total: 8192,
  utilization,
  temperature,
  sampledAt: Date.now(),
})
const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })

test.beforeEach(async ({ page }) => {
  await page.route('**/api/bootstrap', async (route) => {
    const info = await (await route.fetch()).json()
    return route.fulfill({ json: { ...info, nodes: [node], history: [], job: null } })
  })
  await page.route('**/api/devices', (route) =>
    route.fulfill({
      json: {
        cards: [gpu('LOCAL', 0)],
        cuda: '12.8',
        error: null,
      },
    }),
  )
})

test('同一节点只取一次读数，按 UUID 刷新并保留显卡选择和键盘焦点', async ({ page }) => {
  const calls: unknown[] = []
  let offline = false
  let probes = 0
  let changed = false
  await page.route('**/api/nodes/probe', (route) => {
    probes++
    return route.fulfill({ json: [gpu('A', 1), gpu('B', 0)].map((g) => ({ ...g, monitorId: 'probe-1' })) })
  })
  await page.route('**/api/devices/metrics', (route) => {
    const request = route.request().postDataJSON()
    if (!request.id) return route.fulfill({ json: { state: 'live', readings: { local: reading(0, 0, 31) } } })
    calls.push(request)
    if (offline) return route.fulfill({ status: 503, json: { error: 'offline' } })
    return route.fulfill({
      json: {
        state: 'live',
        readings: {
          b: reading(512, 0, null),
          a: changed ? reading(6144, 99, 77) : reading(4096, 21, 40),
        },
      },
    })
  })
  await page.goto('/#devices')
  const local = page.locator('.gpu-card').first()
  await expect(local).toContainText('0.00 / 8.00 GiB')
  await expect(local.locator('.gpu-stats b')).toHaveText(['0%', '31°C'])
  await button(page, '检测显卡').click()
  await expect(page.getByRole('dialog')).toContainText('每秒')
  expect(calls).toEqual([])
  expect(probes).toBe(0)
  await button(page, '连接并检测').press('Enter')
  const cards = page.locator('.remote-node .gpu-card')
  const first = cards.first()
  await expect(first.locator('.gpu-stats b')).toHaveText(['21%', '40°C'])
  await expect(cards.last().locator('.gpu-stats b')).toHaveText(['0%', '—'])
  await expect(first.getByRole('meter')).toHaveAttribute('value', '0.5')
  const select = first.getByRole('checkbox')
  await select.press('Space')
  await expect(select).toBeChecked()
  const time = await first.locator('time').getAttribute('datetime')
  changed = true
  await expect(first).toContainText('6.00 / 8.00 GiB')
  await expect(first.locator('.gpu-stats b')).toHaveText(['99%', '77°C'])
  await expect(first.getByRole('meter')).toHaveAttribute('value', '0.75')
  await expect(first.locator('time')).not.toHaveAttribute('datetime', time!)
  await expect(select).toBeFocused()
  const liveHeight = await first.evaluate((el) => el.clientHeight)
  offline = true
  await expect(first).toContainText('监控重试中')
  await expect(first.locator('.gpu-stats b')).toHaveText(['—', '—'])
  await expect(first.getByRole('meter')).toHaveCount(0)
  await expect(first.locator('time')).toHaveCount(0)
  await expect.poll(() => first.evaluate((el) => el.clientHeight)).toBe(liveHeight)
  await expect(local.locator('time')).toBeVisible()
  await expect(select).toBeChecked()
  offline = false
  await expect(first).toContainText('6.00 / 8.00 GiB')
  await expect(select).toBeChecked()
  await expect(select).toBeFocused()
  expect(probes).toBe(1)
  for (const call of calls)
    expect(call).toEqual({
      uuids: ['A', 'B'],
      id: node.id,
      confirmHost: node.host,
      confirmPlatform: 'windows',
      confirmPort: 2222,
      monitorId: 'probe-1',
    })
  await page.setViewportSize({ width: 320, height: 720 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320)
  expect(await first.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  const axe = await new AxeBuilder({ page })
    .include('.gpu-card')
    .withTags(['wcag2a', 'wcag2aa', 'wcag22aa'])
    .analyze()
  expect(axe.violations.map((v) => v.id)).toEqual([])
})

test('离开资源页或将标签页切到后台会停止轮询，返回前台立即重新采样', async ({ page }) => {
  let calls = 0
  await page.route('**/api/devices/metrics', (route) => {
    calls++
    return route.fulfill({ json: { state: 'live', readings: { local: reading(4096, calls, 41) } } })
  })
  await page.goto('/')
  await expect(button(page, '运行回测')).toBeVisible()
  expect(calls).toBe(0)
  const tab = page.getByRole('link', { name: '计算资源', exact: true })
  await tab.click()
  await expect.poll(() => calls).toBeGreaterThanOrEqual(2)
  const visible = (state: string) =>
    page.evaluate((state) => {
      Object.defineProperty(document, 'visibilityState', { configurable: true, value: state })
      document.dispatchEvent(new Event('visibilitychange'))
    }, state)
  await visible('hidden')
  const hidden = calls
  await page.waitForTimeout(1250)
  expect(calls).toBe(hidden)
  await visible('visible')
  await expect.poll(() => calls, { timeout: 900 }).toBeGreaterThan(hidden)
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await expect(page.locator('.gpu-card')).toHaveCount(0)
  const left = calls
  await page.waitForTimeout(1250)
  expect(calls).toBe(left)
  await tab.click()
  await expect(page.locator('.gpu-sample time')).toBeVisible()
  expect(calls).toBeGreaterThan(left)
})

test('慢请求不叠加，重新检测后丢弃旧读数，已撤销的授权不自动重连', async ({ page }) => {
  let count = 0
  let oldCalls = 0
  let revoked = 0
  let release!: () => void
  const pause = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route('**/api/nodes/probe', (route) => {
    count++
    return route.fulfill({ json: [{ ...gpu('A', 0), monitorId: String(count) }] })
  })
  await page.route('**/api/devices/metrics', async (route) => {
    const { monitorId } = route.request().postDataJSON()
    if (!monitorId)
      return route.fulfill({ json: { state: 'live', readings: { local: reading(512, 23, 45) } } })
    if (monitorId === '1') {
      oldCalls++
      await pause
      return route.fulfill({ json: { state: 'live', readings: { a: reading(2048, 50, 78) } } })
    }
    revoked++
    return route.fulfill({ json: { state: 'recheck' } })
  })
  await page.goto('/#devices')
  const detect = async () => {
    await button(page, '检测显卡').click()
    await button(page, '连接并检测').click()
  }
  const remote = page.locator('.remote-node')
  await detect()
  try {
    await expect.poll(() => oldCalls).toBe(1)
    await page.waitForTimeout(1200)
    expect(oldCalls).toBe(1)
    await detect()
    await expect(remote).toContainText('请重新检测')
  } finally {
    release()
  }
  await page.waitForTimeout(1200)
  expect(revoked).toBe(1)
  await expect(remote).not.toContainText('78°C')
  await expect(remote.locator('time')).toHaveCount(0)
  await page.reload()
  await expect(remote).toContainText('未验证')
  await expect(page.locator('.gpu-sample time')).toBeVisible()
  expect(revoked).toBe(1)
  expect(count).toBe(2)
})

test('打开已保存的回测、返回策略工作台和刷新后可查看同一份 GPU 曲线', async ({ page }) => {
  const info = await (await page.request.get('/api/bootstrap')).json()
  const startedAt = Date.UTC(2026, 0, 5, 12)
  const record = {
    id: 'recorded-gpu-run',
    time: new Date(startedAt + 131_000).toISOString(),
    config: { ...info.defaults, name: '显卡曲线回测', code: 'score = close', axes: [] },
    source: info.datasets[0],
    device: 'GPU',
    node: null,
    seconds: 131,
    count: 1,
    best: { total: 0.1, sharpe: 2 },
    params: {},
    dates: ['2026-01-05', '2026-01-06'],
    benchmark: null,
    rows: [{ id: 0, params: {}, metrics: { total: 0.1, sharpe: 2 }, curves: { gain: [0, 0.1] } }],
  }
  const legacy = { ...record, id: 'legacy-gpu-run', config: { ...record.config, name: '早期回测' } }
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({ json: { ...info, job: null, nodes: [], history: [record, legacy] } }),
  )
  await page.route('**/api/runs/' + record.id, (route) => route.fulfill({ json: record }))
  await page.route('**/api/runs/' + legacy.id, (route) => route.fulfill({ json: legacy }))
  await page.route('**/api/runs/' + legacy.id + '/gpu-history', (route) => route.fulfill({ json: null }))
  let reads = 0
  await page.route('**/api/runs/' + record.id + '/gpu-history', (route) => {
    reads++
    return route.fulfill({
      json: {
        id: record.id,
        startedAt,
        at: startedAt + 131_000,
        cards: [
          {
            node: '采样节点',
            ordinal: 1,
            points: [
              { at: startedAt, load: 0, memory: 25 },
              { at: startedAt + 1000, load: 30, memory: 25 },
              { at: startedAt + 130_000, load: 77, memory: 50, breakBefore: true },
            ],
          },
        ],
      },
    })
  })
  let liveRequests = 0
  await page.route('**/api/jobs/gpu-metrics', (route) => {
    liveRequests++
    return route.fulfill({ json: { cards: [] } })
  })
  await page.goto('/#history')
  const go = async (name: string) => {
    const link = page.getByRole('link', { name, exact: true })
    if (!(await link.isVisible())) await button(page, '导航菜单').click()
    await link.click()
  }
  const chart = page.getByRole('region', { name: '回测 GPU 监控' })
  const row = (name: string) => page.getByRole('row').filter({ hasText: name })
  await row('显卡曲线回测').getByRole('button', { name: '打开' }).click()
  await expect(chart).toContainText('采样节点 · GPU 1')
  await expect(chart).toContainText('77.0%')
  await expect(chart.locator('polyline')).toHaveCount(2)
  const explore = chart.getByRole('slider', { name: /按时间查看采样/ })
  await explore.press('Home')
  await expect(chart.locator('[data-series="load"] b')).toHaveText('0.0%')
  await go('回测记录')
  await expect(chart).toHaveCount(0)
  await go('策略工作台')
  await expect(chart).toContainText('77.0%')
  await page.reload()
  await expect(chart).toContainText('77.0%')
  expect(reads).toBeGreaterThanOrEqual(3)
  await go('回测记录')
  await row('早期回测').getByRole('button', { name: '打开' }).click()
  await expect(page.locator('.metrics')).toBeVisible()
  await expect(chart).toHaveCount(0)
  expect(liveRequests).toBe(0)
})
