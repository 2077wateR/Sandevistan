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
async function setup(page: Page, fixed = false) {
  const probes: string[] = []
  const jobs: Record<string, unknown>[] = []
  await page.route('**/api/bootstrap', async (r) => {
    const res = await r.fetch()
    const state = (await res.json()) as Bootstrap
    state.history = []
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
  return { probes, jobs }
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
test('选择本机和两个节点，按设备逐项确认，只提交一次混合任务', async ({ page }) => {
  const { jobs, probes } = await setup(page)
  const mode = page.getByRole('radio', { name: '多卡并行' })
  await mode.check()
  await expect(page.getByText('已选 1 张')).toBeVisible()
  await expect(page.getByRole('checkbox', { name: /Legacy/ })).toBeDisabled()
  expect(probes).toEqual([])
  await detect(page, 0)
  await detect(page, 1)
  const pack = page.getByRole('checkbox', { name: /机房/ })
  await pack.press('Space')
  await expect(pack).toBeChecked()
  await page.getByRole('checkbox', { name: /云端/ }).check()
  await expect(page.getByText('已选 3 张')).toBeVisible()
  await expect(page.getByText('分配 4 次', { exact: true })).toHaveCount(3)
  await accessible(page, '.gpu-mode-panel')
  await accessible(page, '.gpu-card')
  await noOverflow(page)
  await work(page)
  await expect(page.getByText('3 卡并行')).toBeVisible()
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
  await expect(dialog).toContainText('发送所需行情')
  await expect(dialog.locator('.gpu-targets li')).toHaveCount(3)
  await button(page, '取消').click()
  expect(jobs).toEqual([])
  await page.keyboard.press('Control+Enter')
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs).toHaveLength(1)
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
  await page.getByRole('radio', { name: '多卡并行' }).check()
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
  await page.keyboard.press('Escape')
  await button(page, '运行回测').click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toContainText('不会收到任务或数据')
  await expect(dialog).not.toContainText(nodes[0].host)
  await button(page, '确认运行').click()
  await expect(page.getByText('拦截测试任务')).toBeVisible()
  expect(jobs[0]).toMatchObject({ ordinal: 0, uuid: local.uuid })
  expect(jobs[0]).not.toHaveProperty('node')
  expect(jobs[0]).not.toHaveProperty('devices')
})
test('多卡任务显示独立进度，重新检测失败时去掉该节点', async ({ page }) => {
  await setup(page)
  await page.getByRole('radio', { name: '多卡并行' }).check()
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
    devices: [
      { node: null, ordinal: 0, done: 3, total: 6, message: '正在汇总组合表现' },
      { node: '机房', ordinal: 0, done: 4, total: 6, message: '正在汇总远端组合表现' },
    ],
  }
  await page.route('**/api/jobs', (r) => r.fulfill({ json: job }))
  await page.route('**/api/jobs/mock', (r) => r.fulfill({ json: job }))
  await button(page, '运行回测').click()
  await button(page, '确认运行').click()
  await expect(page.getByRole('progressbar', { name: '本机 · GPU 0' })).toHaveAttribute('aria-valuenow', '3')
  await expect(page.getByRole('progressbar', { name: '机房 · GPU 0' })).toHaveAttribute('aria-valuenow', '4')
  await expect(page.getByText('7/12 次')).toBeVisible()
  await accessible(page, '.gpu-progress')
})
