import { test, expect, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import type { Bootstrap, GPU, NodeConfig } from '../src/model.ts'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
const gpu = (index: number, name: string, id: number): GPU => ({
  index,
  name,
  uuid: String(id).repeat(8) + '-aaaa-bbbb-cccc-' + String(id).repeat(12),
  total: 8192,
  used: 1416,
  available: true,
  capability: '8.9',
  driver: '580.0',
  temperature: 33,
  utilization: 9,
})
const nodes: NodeConfig[] = [
  {
    id: 'pack',
    name: '机房',
    host: 'a@worker.invalid',
    port: 2222,
    root: '',
    auth: 'password',
    autoPrepare: true,
    hasPassword: true,
  },
  {
    id: 'installed',
    name: '云端',
    host: 'node.invalid',
    port: 22,
    root: '/opt/app',
    auth: 'key',
    autoPrepare: false,
    hasPassword: false,
  },
]
const local = gpu(0, 'NVIDIA GeForce RTX 4060', 1)
const packaged = { ...gpu(0, 'NVIDIA GeForce RTX 3060 Ti', 2), usePackage: true }
const remote = gpu(1, 'NVIDIA L4', 3)
const demoVersion = '3'.repeat(64)
async function setup(page: Page, fixed = false, research = false) {
  const probes: string[] = []
  const synced = new Set(['pack'])
  const jobs: Record<string, unknown>[] = []
  await page.route('**/api/market-sync?dataset=*', async (r) => {
    const response = await r.fetch()
    const data = await response.json()
    for (const id of synced) data.copies[id] = { state: 'ready', version: demoVersion }
    return r.fulfill({ json: data })
  })
  await page.route('**/api/bootstrap', async (r) => {
    const res = await r.fetch()
    const state = (await res.json()) as Bootstrap
    state.history = []
    if (research)
      Object.assign(state.ai, {
        model: 'test',
        baseUrl: 'http://127.0.0.1:49998/v1',
        version: 'test',
        error: '',
      })
    state.nodes = nodes
    state.job = null
    state.defaults.dataset = 'demo'
    if (fixed) Object.assign(state.defaults, { code: 'score = close', axes: [] })
    return r.fulfill({ json: state })
  })
  await page.route('**/api/devices', (r) =>
    r.fulfill({
      json: {
        cards: [local, { ...gpu(1, 'NVIDIA Legacy', 4), available: false }],
        cuda: '12.8',
        error: null,
      },
    }),
  )
  await page.route('**/api/nodes/probe', (r) => {
    const { id } = r.request().postDataJSON()
    probes.push(id)
    return r.fulfill({ json: id === 'pack' ? [packaged] : [remote] })
  })
  await page.route('**/api/jobs', (r) => {
    jobs.push(r.request().postDataJSON())
    return r.fulfill({ status: 400, json: { error: '拦截测试任务' } })
  })
  await page.goto('/#devices')
  await expect(page.getByText('NVIDIA GeForce RTX 4060')).toBeVisible()
  return { probes, jobs, synced }
}
async function detect(page: Page, n: number) {
  const node = page.locator('.remote-node').nth(n)
  await node.getByRole('button', { name: '检测显卡' }).click()
  await button(page, '连接并检测').click()
  await expect(node.locator('.gpu-card')).toHaveCount(1)
}
async function work(page: Page) {
  if (await button(page, '导航菜单').isVisible()) await button(page, '导航菜单').click()
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await expect(button(page, '运行回测')).toBeEnabled()
}
async function noOverflow(page: Page) {
  const widths = await page.evaluate(() => [
    document.documentElement.scrollWidth,
    document.documentElement.clientWidth,
  ])
  expect(widths[0]).toBeLessThanOrEqual(widths[1])
}
async function accessible(page: Page, selector: string) {
  // Measure the resting colors once the select-all button has changed labels.
  await page.locator(selector).evaluateAll(async (items) => {
    await Promise.allSettled(
      items.flatMap((item) =>
        item
          .getAnimations({ subtree: true })
          .filter((a) => a.effect?.getTiming().iterations !== Infinity)
          .map((a) => a.finished),
      ),
    )
  })
  const result = await new AxeBuilder({ page })
    .include(selector)
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
    .analyze()
  expect(result.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
}
test('远程节点分组在检测前后都保留间距，操作和显卡归属各自节点', async ({ page }) => {
  const { probes } = await setup(page)
  const first = page.getByRole('group', { name: nodes[0].name, exact: true })
  const second = page.getByRole('group', { name: nodes[1].name, exact: true })
  const checkLayout = async () => {
    const a = await first.boundingBox()
    const b = await second.boundingBox()
    expect(b!.y - (a!.y + a!.height)).toBeGreaterThanOrEqual(12)
    for (const node of [first, second]) {
      await expect(node).toHaveCSS('border-top-style', 'solid')
      expect(await node.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
    }
  }
  await checkLayout()
  await detect(page, 0)
  await expect(first.locator('.gpu-card')).toContainText(packaged.name)
  await expect(second.locator('.gpu-card')).toHaveCount(0)
  await checkLayout()
  await page.setViewportSize({ width: 320, height: 740 })
  await checkLayout()
  const probe = second.getByRole('button', { name: '检测显卡' })
  await probe.press('Enter')
  await expect(page.getByRole('dialog')).toContainText(nodes[1].host)
  await button(page, '关闭').click()
  await expect(probe).toBeFocused()
  expect(probes).toEqual([nodes[0].id])
  await detect(page, 1)
  await expect(second.locator('.gpu-card')).toContainText(remote.name)
  await checkLayout()
  await noOverflow(page)
})
test('选择本机和两个节点，按设备逐项确认，只提交一次混合任务', async ({ page }) => {
  const { jobs, probes } = await setup(page)
  await expect(page.getByText('已选 1 张')).toBeVisible()
  await expect(page.getByRole('checkbox', { name: /Legacy/ })).toBeDisabled()
  expect(probes).toEqual([])
  await detect(page, 0)
  await detect(page, 1)
  const pack = page.getByRole('group', { name: '机房', exact: true }).getByRole('checkbox', { name: /机房/ })
  await pack.press('Space')
  await expect(pack).toBeChecked()
  await page.getByRole('checkbox', { name: /云端/ }).check()
  await expect(page.getByText('已选 3 张')).toBeVisible()
  await expect(page.getByText('共 12 份任务，按实测速度动态分配')).toBeVisible()
  await expect(page.getByText(/分配 \d+ 次/)).toHaveCount(0)
  await accessible(page, '.gpu-selection-panel')
  await accessible(page, '.gpu-card')
  await noOverflow(page)
  await work(page)
  await expect(page.getByText('智能多卡 · 已选 3 张')).toBeVisible()
  await button(page, '选择计算设备').click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('checkbox', { checked: true })).toHaveCount(3)
  await dialog.getByRole('checkbox', { name: /机房/ }).uncheck()
  await expect(dialog.getByText('已选 2 张')).toBeVisible()
  await dialog.getByRole('checkbox', { name: /机房/ }).check()
  await accessible(page, 'dialog')
  await button(page, '完成').click()
  await expect(button(page, '选择计算设备')).toBeFocused()
  await button(page, '运行回测').click()
  await expect(dialog).toContainText('a@worker.invalid')
  await expect(dialog).toContainText('node.invalid')
  await expect(dialog).toContainText('远端同名数据集')
  await expect(dialog).toContainText('读取远端副本')
  await expect(dialog).not.toContainText('按需上传')
  await expect(dialog.getByRole('checkbox', { name: '智能调度' })).toHaveCount(0)
  await expect(dialog.getByText('动态分配', { exact: true })).toHaveCount(3)
  await expect(dialog).not.toContainText('跳过远端连接')
  await expect(dialog.locator('.gpu-targets li')).toHaveCount(3)
  await button(page, '取消').click()
  expect(jobs).toEqual([])
  await page.keyboard.press('Control+Enter')
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0].scheduling).toBe('auto')
  expect(jobs[0].devices).toEqual([
    { ordinal: 0, uuid: local.uuid },
    { node: 'installed', ordinal: 1, uuid: remote.uuid, confirmHost: nodes[1].host, confirmPort: 22 },
    {
      node: 'pack',
      ordinal: 0,
      uuid: packaged.uuid,
      confirmHost: nodes[0].host,
      confirmPort: 2222,
      confirmPackage: 'demo',
      confirmReplica: demoVersion,
    },
  ])
  expect(jobs[0]).not.toHaveProperty('ordinal')
  expect(probes).toEqual(['pack', 'installed'])
  await page.reload()
  await expect(page.getByText('单卡执行')).toBeVisible()
  await button(page, '选择计算设备').click()
  await expect(dialog.getByRole('checkbox', { checked: true })).toHaveCount(1)
  await expect(dialog.getByText(/机房|云端/)).toHaveCount(0)
  expect(probes).toEqual(['pack', 'installed'])
})
test('窄屏选择，只有一个独立任务时远程待命且不发送数据', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  const { jobs } = await setup(page, true)
  await detect(page, 0)
  await button(page, '全选可用').click()
  await expect(page.getByText('已选 2 张')).toBeVisible()
  await expect(page.locator('.remote-node .gpu-check').first()).toContainText('待命')
  await noOverflow(page)
  await button(page, '清空选择').click()
  await expect(page.getByText('已选 0 张')).toBeVisible()
  await button(page, '全选可用').click()
  await work(page)
  await button(page, '调整显卡').click()
  await expect(page.getByRole('dialog').getByText('已选 2 张')).toBeVisible()
  await noOverflow(page)
  await button(page, '关闭').click()
  await button(page, '运行回测').click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toContainText('不会收到任务或数据')
  await expect(dialog).not.toContainText(nodes[0].host)
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs[0]).toMatchObject({ ordinal: 0, uuid: local.uuid })
  expect(jobs[0]).not.toHaveProperty('node')
  expect(jobs[0]).not.toHaveProperty('devices')
  expect(jobs[0]).not.toHaveProperty('scheduling')
})
test('多卡任务显示独立进度，重新检测失败时去掉该节点', async ({ page }) => {
  await setup(page)
  await detect(page, 0)
  await button(page, '全选可用').click()
  await page.route('**/api/nodes/probe', (r) => r.fulfill({ status: 400, json: { error: '测试离线' } }), {
    times: 1,
  })
  await page.locator('.remote-node').first().getByRole('button', { name: '检测显卡' }).click()
  await button(page, '连接并检测').click()
  await expect(page.getByText('测试离线')).toBeVisible()
  await button(page, '取消').click()
  await expect(page.getByText('已选 1 张')).toBeVisible()
  await detect(page, 0)
  await button(page, '全选可用').click()
  await work(page)
  const job = {
    name: '测试',
    id: 'mock',
    state: 'running',
    message: '并行回测',
    done: 7,
    total: 12,
    scheduling: { dispatch: 'guided', live: true, mode: 'auto', measured: 1, selected: 2 },
    devices: [
      { node: null, ordinal: 0, done: 3, total: 3, message: '已完成', phase: 'retired', rate: 4.5 },
      {
        node: '机房',
        ordinal: 0,
        done: 4,
        total: 5,
        message: '正在汇总远端组合表现',
        phase: 'probe',
        probeCount: 5,
      },
    ],
  }
  await page.route('**/api/jobs', (r) => r.fulfill({ json: job }))
  await page.route('**/api/jobs/mock', (r) => r.fulfill({ json: job }))
  await button(page, '运行回测').click()
  await button(page, '确认运行').click()
  await expect(page.getByRole('progressbar', { name: '本机 · GPU 0' })).toHaveAttribute('aria-valuenow', '3')
  await expect(page.getByRole('progressbar', { name: '机房 · GPU 0' })).toHaveAttribute('aria-valuenow', '4')
  await expect(page.getByRole('progressbar', { name: '本机 · GPU 0' })).toHaveAttribute('aria-valuemax', '12')
  await expect(page.locator('.gpu-progress')).toContainText('已完成 3 次')
  await expect(page.locator('.gpu-progress')).not.toContainText('已完成 3 次 · 已完成')
  await expect(page.locator('.gpu-progress')).not.toContainText('3 / 3')
  await expect(page.locator('.jobprogress')).toContainText('智能多卡 · 已测速 1/2 张')
  await expect(page.locator('.gpu-progress')).toContainText('4.5 组/秒 · 已停止派发')
  await expect(page.locator('.gpu-progress')).toContainText('首批实测中 · 5 组')
  await expect(page.getByText('7/12 次')).toBeVisible()
  await accessible(page, '.gpu-progress')
})
test('原生 Windows 自动准备支持同一节点两张卡，按系统确认缓存和数据集', async ({ page }) => {
  const { jobs, synced } = await setup(page)
  const host = 'test@win-dual.invalid'
  const win = [
    { ...gpu(0, 'NVIDIA GeForce RTX 2080 Ti', 7), capability: '7.5', usePackage: true },
    { ...gpu(1, 'NVIDIA GeForce RTX 2080 Ti', 8), capability: '7.5', usePackage: true },
  ]
  const probes: unknown[] = []
  await page.route('**/api/nodes/probe', (r) => {
    const payload = r.request().postDataJSON()
    probes.push(payload)
    synced.add(payload.id)
    return r.fulfill({ json: payload.confirmPlatform === 'windows' ? win : [packaged] })
  })
  // Retain the real disposable profile store. Fetches and jobs never reach an SSH host.
  await page.unroute('**/api/bootstrap')
  await page.setViewportSize({ width: 360, height: 740 })
  await button(page, '添加远程 GPU').click()
  const dialog = page.getByRole('dialog')
  const linux = dialog.getByRole('radio', { name: 'Linux' })
  const windows = dialog.getByRole('radio', { name: 'Windows' })
  await expect(linux).toBeChecked()
  await linux.press('ArrowRight')
  await expect(windows).toBeChecked()
  await expect(dialog).toContainText('cmd.exe')
  await expect(dialog.getByLabel('远端项目目录')).toHaveCount(0)
  await expect(dialog.getByRole('group', { name: '回测环境' })).toHaveCount(0)
  await expect(dialog.getByRole('radio', { name: /自动准备|已有项目/ })).toHaveCount(0)
  await dialog.getByLabel('节点名称').fill('Windows 双卡')
  await dialog.getByLabel('SSH 主机').fill(host)
  await noOverflow(page)
  await accessible(page, 'dialog')
  await button(page, '保存节点').click()
  const item = page.locator('.remote-node').filter({ hasText: host })
  await expect(item).toContainText('Windows · 自动准备')
  expect(probes).toHaveLength(0)
  await page.reload()
  await item.getByRole('button', { name: '编辑节点' }).click()
  await expect(windows).toBeChecked()
  await expect(dialog.getByRole('radio', { name: /自动准备|已有项目/ })).toHaveCount(0)
  await expect(dialog.getByLabel('远端项目目录')).toHaveCount(0)
  await button(page, '关闭').click()
  await expect(item.getByRole('button', { name: '编辑节点' })).toBeFocused()
  await item.getByRole('button', { name: '检测显卡' }).click()
  await expect(dialog).toContainText('Windows x64')
  await expect(dialog).not.toContainText('Python 3')
  await button(page, '连接并检测').click()
  await expect(item.locator('.gpu-card')).toHaveCount(2)
  expect(probes).toEqual([
    { id: expect.any(String), confirmHost: host, confirmPort: 22, confirmPlatform: 'windows' },
  ])
  await button(page, '全选可用').click()
  await work(page)
  await button(page, '运行回测').click()
  await expect(dialog.locator('.gpu-targets li')).toHaveCount(3)
  await expect(dialog).toContainText('%LOCALAPPDATA%\\Sandevistan\\workers-v1')
  await expect(dialog).not.toContainText('~/.cache')
  await expect(dialog).not.toContainText('blocks-v1')
  await dialog.getByRole('checkbox', { name: '在远端缓存行情和 CUDA 内核' }).check()
  await expect(dialog.getByRole('checkbox', { name: /智能调度|平均分配|动态分配/ })).toHaveCount(0)
  await expect(dialog.getByText('%LOCALAPPDATA%\\Sandevistan\\blocks-v1', { exact: true })).toHaveCount(1)
  expect(await dialog.locator('.modal-body').evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  await accessible(page, 'dialog')
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  const dataset = (jobs[0].config as { dataset: string }).dataset
  expect(jobs[0]).toMatchObject({
    scheduling: 'auto',
    devices: [
      { ordinal: 0, uuid: local.uuid },
      ...win.map((card) => ({
        ordinal: card.index,
        uuid: card.uuid,
        confirmPlatform: 'windows',
        confirmPackage: dataset,
        confirmReplica: demoVersion,
        confirmCache: dataset,
        confirmHost: host,
      })),
    ],
  })
  await page.goto('/#devices')
  await item.getByRole('button', { name: '编辑节点' }).click()
  await windows.press('ArrowLeft')
  await button(page, '保存节点').click()
  await expect(item).toContainText('Linux · 自动准备')
  await expect(item.locator('.gpu-card')).toHaveCount(0)
  await item.getByRole('button', { name: '移除节点' }).click()
  await button(page, '确认移除').click()
  await expect(item).toHaveCount(0)
})
test('动态分配始终开启，取消确认后只重置本次缓存授权', async ({ page }) => {
  const { jobs } = await setup(page)
  await detect(page, 0)
  await button(page, '全选可用').click()
  await work(page)
  await button(page, '运行回测').click()
  const dialog = page.getByRole('dialog')
  const cache = dialog.getByRole('checkbox', { name: '在远端缓存行情和 CUDA 内核' })
  const scheduling = dialog.getByRole('checkbox', { name: /智能调度|平均分配|动态分配/ })
  await expect(cache).not.toBeChecked()
  await expect(scheduling).toHaveCount(0)
  await expect(dialog).toContainText('读取远端副本')
  await expect(dialog).not.toContainText('blocks-v1')
  await expect(dialog).toContainText('首批结果计入回测。大网格可在首批计算时预取下一批')
  await expect(dialog.getByText('6 次', { exact: true })).toHaveCount(0)
  await cache.press('Space')
  await expect(cache).toBeChecked()
  await expect(dialog).toContainText('blocks-v1')
  await expect(dialog).toContainText('2 GiB')
  await expect(dialog.getByText('动态分配', { exact: true })).toHaveCount(2)
  await accessible(page, 'dialog')
  await button(page, '关闭').click()
  expect(jobs).toHaveLength(0)
  await button(page, '切换浅色模式').click()
  await page.setViewportSize({ width: 360, height: 720 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await button(page, '运行回测').click()
  await expect(cache).not.toBeChecked()
  await expect(scheduling).toHaveCount(0)
  await expect(dialog.getByText('动态分配', { exact: true })).toHaveCount(2)
  await cache.check()
  await noOverflow(page)
  expect(await dialog.locator('.modal-body').evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  await accessible(page, 'dialog')
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0]).toMatchObject({
    scheduling: 'auto',
    devices: [
      { ordinal: 0, uuid: local.uuid },
      {
        node: 'pack',
        confirmHost: nodes[0].host,
        confirmPort: 2222,
        confirmPackage: 'demo',
        confirmReplica: demoVersion,
        confirmCache: 'demo',
      },
    ],
  })
})
test('报告按显卡列出上传、下载、已复用和增量数据', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const transfer = {
    sent: 166576,
    received: 152482,
    panelBytes: 272954448,
    panelUploaded: 137232,
    kernelBytes: 22213920,
    kernelUploaded: 0,
    cacheEnabled: true,
    cacheRequested: true,
    hits: 59,
    patches: 7,
    misses: 0,
    unsaved: 0,
  }
  const report = {
    id: 'transfer-test',
    config: info.defaults,
    source: info.datasets[0],
    device: '2 卡并行',
    seconds: 3,
    dates: ['2025-01-02', '2025-01-03'],
    baseDate: '2025-01-01',
    benchmark: { gain: [0, 0] },
    rows: [{ id: 0, params: {}, metrics: { total: 0.1, sharpe: 1 }, curves: { gain: [0, 0.1] } }],
    devices: [
      { node: null, ordinal: 0, device: local.name, seconds: 2, total: 7 },
      { node: '机房', ordinal: 0, device: packaged.name, seconds: 3, total: 5, transfer },
    ],
    scheduling: {
      mode: 'auto',
      dispatch: 'guided',
      selected: 2,
      used: 2,
      remote: 1,
      measured: 2,
      reason: '预计并行更快，启用 1 张远端显卡',
    },
  }
  await page.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, job: null, history: [report] } }))
  await page.route('**/api/runs/transfer-test', (r) => r.fulfill({ json: report }))
  await page.goto('/')
  const stats = page.locator('.gpu-results .gpu-traffic')
  await expect(stats).toHaveCount(1)
  await expect(stats).toContainText('上传 166.58 KB · 下载 152.48 KB')
  await expect(stats).toContainText('缓存命中 59 次 · 增量 7 次 · 少传 295.03 MB')
  await expect(stats).toContainText('内核 0 B')
  await expect(page.locator('.report-source, .gpu-routing')).toHaveCount(0)
  Object.assign(report.scheduling, { live: true, reason: '按实测速度分配，收尾时减少慢卡任务' })
  Object.assign(report.devices[1], { rate: 9.5, probeSeconds: 0.84, probeCount: 8, readySeconds: 1.7 })
  Object.assign(transfer, { residentBytes: 8e6 })
  await page.reload()
  await expect(page.locator('.gpu-results')).toContainText('显存复用少传 8.00 MB')
  await expect(page.locator('.gpu-results')).toContainText('9.5 组/秒')
  await expect(page.locator('.gpu-results')).toContainText('启动 1.70 s')
  await expect(page.locator('.gpu-results')).toContainText('首批 8 组 · 0.84 s')
  await expect(page.locator('.report-source, .gpu-routing')).toHaveCount(0)
  await accessible(page, '.gpu-results')
  await page.setViewportSize({ width: 360, height: 740 })
  await noOverflow(page)
})

test('聊天研究只在明确确认后使用检测过的远端卡', async ({ page }) => {
  await page.route('**/api/mining/runtime', (r) =>
    r.fulfill({ json: { ready: true, version: '1.0', installing: false, failed: false } }),
  )
  const { probes, synced } = await setup(page, false, true)
  synced.delete('pack')
  await detect(page, 0)
  await detect(page, 1)
  await work(page)
  const sent: Record<string, unknown>[] = []
  await page.route('**/api/mining', (r) => {
    if (r.request().method() === 'GET') return r.continue()
    sent.push(r.request().postDataJSON())
    return r.fulfill({ status: 409, json: { error: '远端行情检查未通过', marketIssues: { pack: 'sync' } } })
  })
  await button(page, 'AI 助手').click()
  const box = page.locator('.assistant')
  await box.getByRole('button', { name: '研究并回测' }).click()
  await box.getByRole('button', { name: /计算资源 ·/ }).click()
  const start = button(page, '开始研究')
  await expect(start).toBeEnabled()
  const group = box.locator('.mining-devices')
  await expect(group.getByRole('checkbox')).toHaveCount(1)
  const extra = group.getByRole('checkbox', { name: /机房/ })
  await extra.focus()
  await extra.press('Space')
  await expect(start).toBeDisabled()
  const confirm = box.getByRole('checkbox', { name: /允许向所选节点/ })
  await expect(box.locator('.run-market')).toContainText('机房')
  await expect(confirm).toHaveCount(0)
  await expect(start).toBeDisabled()
  expect(sent).toHaveLength(0)
  synced.add('pack')
  await button(page, '重新检查').click()
  await expect(confirm).not.toBeChecked()
  await confirm.click()
  await expect(start).toBeEnabled()
  await extra.click()
  await extra.click()
  await expect(confirm).not.toBeChecked()
  await expect(start).toBeDisabled()
  await confirm.click()
  await accessible(page, '.mining-devices')
  await start.click()
  await expect.poll(() => sent.length).toBe(1)
  expect(sent[0].devices).toEqual([
    {
      node: 'pack',
      ordinal: 0,
      uuid: packaged.uuid,
      confirmHost: nodes[0].host,
      confirmPort: 2222,
      confirmPackage: 'demo',
      confirmMining: 'demo',
    },
  ])
  await expect(box.locator('.run-market')).toContainText('机房')
  await expect(start).toBeDisabled()
  await expect(confirm).toHaveCount(0)
  await button(page, '重新检查').click()
  await expect(confirm).not.toBeChecked()
  await expect(start).toBeDisabled()
  expect(sent).toHaveLength(1)
  expect(probes).toEqual(['pack', 'installed'])
})

test('窄屏两处选卡都按勾选数量切换，键盘操作后提交智能调度', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 })
  const { jobs } = await setup(page)
  const status = page.locator('.gpu-selection-panel').getByRole('status')
  await expect(page.getByRole('group', { name: '计算模式' })).toHaveCount(0)
  await expect(status).toContainText('单卡执行')
  await expect(page.getByRole('checkbox', { name: /4060/ })).toBeChecked()
  await expect(page.getByRole('checkbox', { name: /Legacy/ })).toBeDisabled()
  await expect(page.getByRole('button', { name: /仅使用此卡/ })).toHaveCount(0)
  await detect(page, 0)
  const pack = page.locator('.gpu-card').getByRole('checkbox', { name: /机房/ })
  await pack.press('Space')
  await expect(pack).toBeChecked()
  await expect(status).toContainText('智能多卡')
  await expect(page.getByText('共 12 份任务，按实测速度动态分配')).toBeVisible()
  await noOverflow(page)
  await work(page)
  await expect(page.getByText('智能多卡 · 已选 2 张')).toBeVisible()
  await button(page, '调整显卡').click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('checkbox', { checked: true })).toHaveCount(2)
  await expect(dialog.getByRole('radio')).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: /仅使用此卡/ })).toHaveCount(0)
  const extra = dialog.getByRole('checkbox', { name: /机房/ })
  await extra.press('Space')
  await expect(extra).toBeFocused()
  await expect(dialog.getByRole('checkbox', { checked: true })).toHaveCount(1)
  await expect(dialog.getByRole('status')).toContainText('单卡执行')
  await extra.press('Space')
  await expect(dialog.getByRole('status')).toContainText('智能多卡')
  await accessible(page, 'dialog')
  await noOverflow(page)
  await button(page, '完成').click()
  expect(jobs).toHaveLength(0)
  await button(page, '运行回测').click()
  await expect(dialog).toContainText('收尾时慢卡可提前停止领取')
  await expect(dialog.getByRole('checkbox', { name: '在远端缓存行情和 CUDA 内核' })).not.toBeChecked()
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0]).toMatchObject({
    scheduling: 'auto',
    stream: true,
    devices: [{ uuid: local.uuid }, { uuid: packaged.uuid }],
  })
})

test('弹窗取消勾选远端卡后只提交本机单卡请求，不携带多卡策略', async ({ page }) => {
  const { jobs } = await setup(page)
  await detect(page, 0)
  await button(page, '全选可用').click()
  await expect(page.getByText('已选 2 张')).toBeVisible()
  await work(page)
  await button(page, '调整显卡').click()
  const picker = page.getByRole('dialog')
  await picker.getByRole('checkbox', { name: /机房/ }).uncheck()
  await expect(picker.getByRole('checkbox', { name: /4060/ })).toBeChecked()
  await expect(picker.getByRole('checkbox', { name: /机房/ })).not.toBeChecked()
  await button(page, '完成').click()
  await expect(page.locator('.gpu-work-summary')).toContainText('单卡执行')
  await button(page, '运行回测').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0]).toMatchObject({ ordinal: local.index, uuid: local.uuid })
  expect(jobs[0]).not.toHaveProperty('node')
  expect(jobs[0]).not.toHaveProperty('devices')
  expect(jobs[0]).not.toHaveProperty('scheduling')
})

test('计算资源取消勾选本机卡后远端单卡仍须确认，刷新不恢复远端', async ({ page }) => {
  const { jobs, probes } = await setup(page)
  await detect(page, 1)
  await button(page, '全选可用').click()
  await expect(page.getByText('已选 2 张')).toBeVisible()
  await page.getByRole('checkbox', { name: /4060/ }).press('Space')
  await expect(page.getByRole('checkbox', { name: /4060/ })).not.toBeChecked()
  await expect(page.getByRole('checkbox', { name: /云端/ })).toBeChecked()
  await expect(page.getByText('已选 1 张')).toBeVisible()
  await work(page)
  await expect(page.locator('.gpu-work-summary')).toContainText('云端')
  await button(page, '运行回测').click()
  await expect(page.getByRole('dialog')).toContainText(nodes[1].host)
  expect(jobs).toHaveLength(0)
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0]).toMatchObject({
    ordinal: remote.index,
    uuid: remote.uuid,
    node: 'installed',
    confirmHost: nodes[1].host,
  })
  expect(jobs[0]).not.toHaveProperty('devices')
  expect(jobs[0]).not.toHaveProperty('scheduling')
  await page.reload()
  await expect(page.getByText('请勾选至少一张可用显卡。')).toBeVisible()
  await expect(button(page, '运行回测')).toBeDisabled()
  expect(probes).toEqual(['installed'])
})

test('空选后阻止运行并保留空选，重新勾选后恢复单卡', async ({ page }) => {
  const { jobs } = await setup(page)
  await work(page)
  await button(page, '选择计算设备').click()
  const picker = page.getByRole('dialog')
  await picker.getByRole('checkbox', { name: /本机/ }).press('Space')
  await expect(picker.getByRole('status')).toContainText('已选 0 张')
  await button(page, '完成').click()
  await expect(button(page, '运行回测')).toBeDisabled()
  await page.keyboard.press('Control+Enter')
  await page.reload()
  await expect(page.getByText('请勾选至少一张可用显卡。')).toBeVisible()
  await expect(button(page, '运行回测')).toBeDisabled()
  await button(page, '选择计算设备').click()
  await expect(picker.getByRole('checkbox', { checked: true })).toHaveCount(0)
  await picker.getByRole('checkbox', { name: /本机/ }).check()
  await button(page, '完成').click()
  await expect(button(page, '运行回测')).toBeEnabled()
  expect(jobs).toHaveLength(0)
})

test('保留旧版本机单卡，按勾选顺序恢复多张本机卡，设备失效时阻止误跑', async ({ page }) => {
  const { jobs } = await setup(page)
  const second = gpu(1, 'NVIDIA GeForce RTX 4080', 5)
  let cards = [local, second]
  await page.route('**/api/devices', (route) => route.fulfill({ json: { cards, cuda: '12.8', error: null } }))
  await page.evaluate((uuid) => {
    localStorage.setItem('sdv-local-card', JSON.stringify('local:' + uuid))
    localStorage.setItem('sdv-local-pool', 'null')
  }, second.uuid)
  await page.reload()
  const firstBox = page.getByRole('checkbox', { name: /4060/ })
  const secondBox = page.getByRole('checkbox', { name: /4080/ })
  await expect(secondBox).toBeChecked()
  await expect(firstBox).not.toBeChecked()
  await firstBox.check()
  await expect(page.getByText('已选 2 张')).toBeVisible()
  await page.reload()
  await expect(firstBox).toBeChecked()
  await expect(secondBox).toBeChecked()
  await work(page)
  await expect(page.locator('.gpu-work-summary')).toHaveText(/4080.*4060/)
  await button(page, '运行回测').click()
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
  expect(jobs[0]).toMatchObject({
    scheduling: 'auto',
    devices: [{ uuid: second.uuid }, { uuid: local.uuid }],
  })
  cards = [local]
  await page.reload()
  await expect(page.getByText('部分已选显卡不可用。')).toBeVisible()
  await expect(button(page, '运行回测')).toBeDisabled()
  await button(page, '移除失效选择').click()
  await expect(button(page, '运行回测')).toBeEnabled()
  await expect(page.locator('.gpu-work-summary')).toHaveText(/单卡执行.*4060/)
  await page.reload()
  await expect(button(page, '运行回测')).toBeEnabled()
  await expect(page.locator('.gpu-work-summary')).toHaveText(/单卡执行.*4060/)
})

test('同一张显卡的两个节点别名只计一次，取消勾选后可切换访问节点', async ({ page }) => {
  const { jobs } = await setup(page)
  await page.route('**/api/nodes/probe', (route) =>
    route.fulfill({
      json: [
        {
          ...remote,
          uuid: route.request().postDataJSON().id === 'pack' ? remote.uuid!.toUpperCase() : remote.uuid,
        },
      ],
    }),
  )
  await detect(page, 0)
  await detect(page, 1)
  await button(page, '全选可用').click()
  await expect(page.getByText('已选 2 张')).toBeVisible()
  const aliases = page.locator('.remote-node .gpu-card')
  await expect(aliases.first().getByRole('checkbox')).toBeChecked()
  await expect(aliases.last().getByRole('checkbox')).toBeDisabled()
  await expect(aliases.last()).toContainText('同一卡已选')
  await aliases.first().getByRole('checkbox').uncheck()
  await expect(aliases.last().getByRole('checkbox')).toBeEnabled()
  await aliases.last().getByRole('checkbox').check()
  await page.getByRole('checkbox', { name: /4060/ }).uncheck()
  await expect(aliases.first().getByRole('checkbox')).toBeDisabled()
  await expect(aliases.last().getByRole('checkbox')).toBeChecked()
  await expect(page.getByText('已选 1 张')).toBeVisible()
  await work(page)
  await expect(page.locator('.gpu-work-summary')).toHaveText(/单卡执行.*云端/)
  expect(jobs).toHaveLength(0)
})

test('接口启动的强制多卡任务仍显示原进度，选卡时没有模式开关', async ({ page }) => {
  const { jobs } = await setup(page)
  const info = (await (await page.request.get('/api/bootstrap')).json()) as Bootstrap
  const job = {
    name: '接口任务',
    id: 'legacy',
    state: 'running',
    message: '并行回测',
    done: 4,
    total: 12,
    scheduling: { dispatch: 'guided', live: true, mode: 'guided', measured: 1, selected: 2 },
  }
  await page.route('**/api/bootstrap', (r) => r.fulfill({ json: { ...info, history: [], job } }))
  await page.route('**/api/jobs/legacy', (r) => r.fulfill({ json: job }))
  await page.reload()
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await expect(button(page, '取消回测')).toBeEnabled()
  await expect(page.locator('.jobprogress')).toContainText('强制多卡 · 已测速 1/2 张')
  await button(page, '选择计算设备').click()
  const picker = page.getByRole('dialog')
  await expect(picker.getByRole('radio')).toHaveCount(0)
  await expect(picker.getByRole('checkbox', { name: /本机/ })).toBeChecked()
  await button(page, '完成').click()
  await expect(page.locator('.jobprogress')).toContainText('强制多卡 · 已测速 1/2 张')
  expect(jobs).toHaveLength(0)
})

test('回测报表底部逐卡显示双曲线、断线缺口和完成统计', async ({ page }) => {
  const info = (await (await page.request.get('/api/bootstrap')).json()) as Bootstrap
  const startedAt = Date.now() - 20_000
  const id = 'gpu-charts'
  const devices = [
    { node: null, ordinal: 0, device: local.name, done: 4, total: 4 },
    { node: '机房', ordinal: 0, device: packaged.name, done: 5, total: 5 },
    { node: '云端', ordinal: 1, device: remote.name, done: 3, total: 3 },
  ].map((d) => ({ ...d, message: '已完成', seconds: 2, rate: 4.5 }))
  const job = { id, startedAt, name: info.defaults.name, message: '并行回测', done: 10, total: 12, devices }
  const report = {
    id,
    config: info.defaults,
    source: info.datasets[0],
    device: '3 卡并行',
    seconds: 2,
    dates: ['2025-01-02', '2025-01-03'],
    baseDate: '2025-01-01',
    benchmark: { gain: [0, 0] },
    rows: [{ id: 0, params: {}, metrics: { total: 0.1 }, curves: { gain: [0, 0.1] } }],
    devices,
  }
  let finished = false
  let calls = 0
  let phase = 'live'
  let at = startedAt
  let releaseReport!: () => void
  const reportReady = new Promise<void>((resolve) => {
    releaseReport = resolve
  })
  const strategy = 'chart-test-draft'
  await page.addInitScript(
    ({ draft, task, config }) => {
      localStorage.setItem('sdv-studio-1', JSON.stringify({ id: draft, list: [{ id: draft, config }] }))
      localStorage.setItem('sdv-job', JSON.stringify({ strategy: draft, job: task }))
    },
    { draft: strategy, task: id, config: info.defaults },
  )
  await page.route('**/api/bootstrap', (r) =>
    r.fulfill({ json: { ...info, job: { ...job, state: 'running' }, history: [] } }),
  )
  await page.route('**/api/jobs/' + id, (r) =>
    r.fulfill({ json: { ...job, state: finished ? 'done' : 'running' } }),
  )
  await page.route('**/api/runs/' + id, async (r) => {
    await reportReady
    return r.fulfill({ json: report })
  })
  await page.route('**/api/runs/' + id + '/gpu-history', (r) => r.fulfill({ json: null }))
  await page.route('**/api/jobs/gpu-metrics', (r) => {
    expect(r.request().postDataJSON()).toEqual({ id, startedAt })
    calls++
    at += phase === 'offline' ? 4000 : 1000
    const cards = devices.map(({ node, ordinal }, rank) => ({
      node,
      ordinal,
      state: rank === 2 && phase === 'offline' ? 'retry' : 'live',
      reading:
        rank === 2 && phase === 'offline'
          ? null
          : {
              sampledAt: at,
              total: 8192,
              used: 1024 * rank,
              utilization: 30 * rank,
            },
    }))
    return r.fulfill({ json: { at, cards } })
  })
  await page.goto('/')
  const footer = page.getByRole('region', { name: '回测报表', exact: true })
  const progress = footer.getByRole('progressbar', { name: '回测进度' })
  const charts = footer.getByRole('region', { name: '回测 GPU 监控' })
  const cards = charts.locator('article')
  const results = footer.getByRole('list', { name: '本次回测显卡分工' })
  await expect(progress).toBeVisible()
  await expect(page.locator('.performance progress')).toHaveCount(0)
  await expect(cards).toHaveCount(3)
  await expect(cards.first().locator('.backtest-gpu-legend b')).toHaveText(['0.0%', '0.0%'])
  await expect(cards.last().locator('.backtest-gpu-legend b')).toHaveText(['60.0%', '25.0%'])
  await expect(cards.last().locator('polyline')).toHaveCount(2)
  expect((await charts.boundingBox())!.y).toBeGreaterThan((await progress.boundingBox())!.y)
  await expect(results).toHaveCount(0)
  const slider = cards.last().getByRole('slider')
  await slider.press('Home')
  await expect(slider).toHaveAttribute('aria-valuenow', '1')
  await expect(slider).toHaveAttribute('aria-valuetext', /负载 60.0%.*显存使用比例 25.0%/)
  await expect(slider).toBeFocused()
  await accessible(page, '.backtest-gpus')
  phase = 'offline'
  await expect(cards.last()).toContainText('监控重试中')
  await slider.press('Escape')
  await expect(cards.last().locator('.backtest-gpu-legend b')).toHaveText(['—', '—'])
  phase = 'live'
  await expect(cards.last().locator('circle')).toHaveCount(2)
  await expect(cards.last().locator('polyline')).toHaveCount(4)
  finished = true
  try {
    await expect(progress).toHaveCount(0)
    await expect(cards).toHaveCount(3)
    await expect(results).toHaveCount(0)
  } finally {
    releaseReport()
  }
  await expect(results).toContainText('RTX 3060 Ti')
  await expect(footer.locator('progress')).toHaveCount(0)
  await expect(cards).toHaveCount(3)
  expect((await results.boundingBox())!.y).toBeGreaterThanOrEqual(
    (await charts.boundingBox())!.y + (await charts.boundingBox())!.height,
  )
  const finalCalls = calls
  await page.setViewportSize({ width: 320, height: 740 })
  await noOverflow(page)
  expect((await cards.nth(1).boundingBox())!.y).toBeGreaterThan((await cards.first().boundingBox())!.y)
  await page.waitForTimeout(1150)
  expect(calls).toBe(finalCalls)
})
