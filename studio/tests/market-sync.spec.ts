import { test, expect, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import type { Bootstrap, GPU, NodeConfig } from '../src/model.ts'
import type { SyncAction, SyncStatus } from '../src/useMarketSync.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const linux: NodeConfig = {
  id: 'one',
  name: '计算节点 A',
  host: 'one.invalid',
  port: 2222,
  platform: 'linux',
  auth: 'key',
  root: '',
  hasPassword: false,
  autoPrepare: true,
}
const win: NodeConfig = {
  ...linux,
  id: 'two',
  name: '训练节点 B',
  host: 'two.invalid',
  port: 22,
  platform: 'windows',
  auth: 'password',
  hasPassword: true,
}
const manual: NodeConfig = { ...linux, id: 'other', name: '项目节点', root: '/opt/app', autoPrepare: false }
const local: GPU = {
  name: 'NVIDIA GeForce RTX 4060',
  index: 0,
  capability: '8.9',
  total: 8192,
  used: 1400,
  available: true,
  uuid: '11111111-aaaa-bbbb-cccc-111111111111',
}
const remote = {
  ...local,
  uuid: '22222222-aaaa-bbbb-cccc-222222222222',
  name: 'NVIDIA GeForce RTX 3060',
  usePackage: true,
}
const source = {
  id: 'daily',
  name: 'A 股全市场',
  start: '2020-01-02',
  end: '2026-04-17',
  count: 5718,
  days: 1523,
  fields: ['close', 'open', 'high', 'low', 'volume', 'amount', 'returns', 'vwap'],
  stamp: 'a'.repeat(64),
  size: 322936234,
}
const basket = {
  ...source,
  id: 'csv-' + '1'.repeat(20),
  name: '精选行情',
  count: 34,
  stamp: 'b'.repeat(64),
  size: 530426,
}
const sibling = { ...basket, id: 'csv-' + '2'.repeat(20), stamp: 'c'.repeat(64), size: 450001 }
const ready = {
  state: 'ready' as const,
  checked: 1797400000,
  version: 'e12a6bd1'.repeat(8),
  size: source.size,
}
const section = (p: Page) => p.locator('.daily-sync')
type Request = { action: SyncAction; targets: { id: string }[]; id?: string; dataset: string }

async function setup(page: Page, nodes = [linux, win, manual], active = source) {
  const posts: Request[] = []
  const jobs: Record<string, unknown>[] = []
  const probes: string[] = []
  const data: SyncStatus = {
    source,
    copies: { one: { ...ready }, two: { ...ready, state: 'stale' } },
    task: null,
  }
  const custom: SyncStatus = {
    source: basket,
    copies: { one: { ...ready, version: 'b'.repeat(64), size: basket.size } },
    task: null,
  }
  const another: SyncStatus = { source: sibling, copies: {}, task: null }
  const byId: Record<string, SyncStatus> = { daily: data, [basket.id]: custom, [sibling.id]: another }
  const reads: string[] = []
  await page.route('**/api/bootstrap', async (r) => {
    const state = (await (await r.fetch()).json()) as Bootstrap
    state.nodes = nodes
    state.job = null
    state.history = []
    state.defaults.dataset = active.id
    state.datasets = [source, basket, sibling, ...state.datasets.filter((d) => d.id !== 'daily')]
    return r.fulfill({ json: state })
  })
  await page.route('**/api/devices', (r) =>
    r.fulfill({ json: { cards: [local], cuda: '12.8', error: null } }),
  )
  await page.route('**/api/nodes/probe', (r) => {
    probes.push(r.request().postDataJSON().id)
    return r.fulfill({ json: [remote] })
  })
  await page.route('**/api/jobs', (r) => {
    jobs.push(r.request().postDataJSON())
    return r.fulfill({ status: 400, json: { error: '拦截测试任务' } })
  })
  await page.route('**/api/market-sync**', (r) => {
    const obj: Request | null = r.request().method() === 'POST' ? r.request().postDataJSON() : null
    const running = Object.values(byId).find((d) => d.task?.running)
    const id =
      obj?.dataset ??
      (obj?.id ? running?.source?.id : new URL(r.request().url()).searchParams.get('dataset')) ??
      'daily'
    const data = byId[id]
    if (!data) return r.fallback()
    if (obj) {
      posts.push(obj)
      if (obj.id && data.task) {
        data.task.cancelled = true
        data.task.running = false
        for (const item of Object.values(data.task.items)) item.state = 'cancelled'
      } else {
        data.task = {
          dataset: obj.dataset,
          action: obj.action,
          id: 'test',
          running: obj.action === 'sync',
          cancelled: false,
          items: {},
        }
        for (const t of obj.targets) {
          data.task.items[t.id] = {
            state: data.task.running ? 'running' : 'done',
            done: 123456789,
            uploaded: 1024,
          }
          if (obj.action === 'clear') delete data.copies[t.id]
          if (obj.action === 'verify') data.copies[t.id] = ready
        }
      }
    } else reads.push(id)
    return r.fulfill({ json: { ...data, dataset: id, task: running?.task ?? data.task } })
  })
  await page.goto('/#devices')
  await expect(section(page)).toContainText(active === basket ? '530.43 KB' : '322.94 MB')
  return { posts, jobs, probes, data, custom, reads }
}

async function accessible(page: Page, selector: string) {
  await page.locator(selector).evaluateAll(async (list) => {
    await Promise.allSettled(
      list.flatMap((el) =>
        el
          .getAnimations({ subtree: true })
          .filter((a) => a.effect?.getTiming().iterations !== Infinity)
          .map((a) => a.finished),
      ),
    )
  })
  const { violations } = await new AxeBuilder({ page })
    .include(selector)
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
    .analyze()
  expect(violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
}

test('行情同步只向二次确认过的自动准备节点发起，支持取消及键盘焦点还原', async ({ page }) => {
  const { posts, probes } = await setup(page)
  const panel = section(page)
  const dialog = page.getByRole('dialog')
  await expect(panel.getByRole('checkbox')).toHaveCount(2)
  await expect(panel).not.toContainText(manual.name)
  await expect(panel).toContainText('需更新')
  await expect(panel).toContainText('已同步')
  const all = button(page, '同步全部 · 2')
  await all.press('Enter')
  await expect(dialog).toContainText(linux.host)
  await expect(dialog).toContainText(win.host)
  await expect(dialog).toContainText('保留到手动清除')
  await dialog.getByRole('button', { name: '关闭', exact: true }).click()
  await expect(all).toBeFocused()
  expect(posts).toEqual([])
  const choose = panel.getByRole('checkbox', { name: '选择同步节点 ' + win.name })
  await choose.press('Space')
  await expect(choose).toBeChecked()
  await button(page, '同步所选 · 1').click()
  await expect(dialog).toContainText(win.host)
  await expect(dialog).not.toContainText(linux.host)
  await button(page, '开始同步 · 1 台').click()
  await expect(panel.getByRole('progressbar')).toBeVisible()
  expect(posts).toEqual([
    {
      action: 'sync',
      confirmAction: 'sync',
      dataset: 'daily',
      stamp: source.stamp,
      targets: [{ id: win.id, confirmHost: win.host, confirmPort: win.port, confirmPlatform: 'windows' }],
    },
  ])
  await expect(button(page, '同步 ' + linux.name)).toBeDisabled()
  await accessible(page, '.daily-sync')
  await button(page, '取消操作').click()
  await expect(panel).toContainText('已取消')
  expect(posts.at(-1)).toEqual({ id: 'test' })
  expect(probes).toEqual([])
})

test('确认全部同步、逐台隔离失败、校验和清除', async ({ page }) => {
  const { posts, data } = await setup(page)
  await button(page, '同步全部 · 2').click()
  await button(page, '开始同步 · 2 台').click()
  await expect(section(page).getByRole('progressbar')).toHaveCount(2)
  expect(posts[0].targets.map((t) => t.id)).toEqual(['one', 'two'])
  data.task!.running = false
  data.task!.items.one.state = 'done'
  Object.assign(data.task!.items.two, { state: 'failed', error: '请检查连接' })
  await expect(section(page)).toContainText('1 台节点操作失败')
  await expect(section(page)).toContainText('请检查连接')
  await button(page, '校验 ' + win.name).click()
  await button(page, '开始校验').click()
  await expect(section(page).getByText('已同步', { exact: true })).toHaveCount(2)
  const clear = button(page, '清除 ' + linux.name + ' 的行情副本')
  await clear.click()
  await expect(button(page, '取消')).toBeFocused()
  await button(page, '关闭').click()
  await expect(clear).toBeFocused()
  expect(posts).toHaveLength(2)
  await clear.click()
  await button(page, '确认清除').click()
  await expect(section(page)).toContainText('未同步')
  expect(posts.map((p) => p.action)).toEqual(['sync', 'verify', 'clear'])
  expect(posts[2].targets.map((t) => t.id)).toEqual([linux.id])
})

for (const stale of [false, true])
  test('日线任务只使用同版本远端副本 ' + (stale ? '过期' : '就绪'), async ({ page }) => {
    const { data, jobs, posts } = await setup(page)
    if (stale) data.copies.one.state = 'stale'
    const group = page.getByRole('group', { name: linux.name, exact: true })
    await group.getByRole('button', { name: '检测显卡' }).click()
    await button(page, '连接并检测').click()
    await group.getByRole('checkbox').check()
    await page.getByRole('link', { name: '策略工作台', exact: true }).click()
    await button(page, '运行回测').click()
    const dialog = page.getByRole('dialog')
    if (stale) {
      await expect(dialog.locator('.gpu-targets')).toContainText('需更新')
      await expect(dialog).not.toContainText('按需上传')
      await expect(button(page, '确认运行')).toBeDisabled()
      await expect(dialog.getByRole('alert')).toContainText(linux.name)
      await expect(dialog.getByRole('alert')).not.toContainText(win.name)
      expect(posts).toEqual([])
      expect(jobs).toEqual([])
      return
    }
    await expect(dialog).toContainText('读取远端副本')
    await button(page, '确认运行').click()
    await expect(page.getByText('拦截测试任务')).toBeVisible()
    const chosen = jobs[0].devices as Record<string, unknown>[]
    const other = chosen.find((n) => n.node === linux.id)!
    expect(other.confirmPackage).toBe('daily')
    expect(other.confirmReplica).toBe(ready.version)
    expect(other.confirmCache).toBeUndefined()
    expect(chosen.find((n) => !n.node)).not.toHaveProperty('confirmReplica')
    expect(posts).toEqual([])
  })

test('行情预同步在四种语言和深浅主题无横向溢出，窄屏弹窗可操作', async ({ context }) => {
  for (const lang of ['zh-CN', 'en-US', 'ja-JP', 'ko-KR']) {
    for (const theme of ['light', 'dark']) {
      const page = await context.newPage()
      await page.addInitScript(
        ([a, b]) => {
          localStorage.setItem('sdv-language', a)
          localStorage.setItem('sdv-theme', b)
        },
        [lang, theme],
      )
      await page.setViewportSize({ width: 1440, height: 980 })
      await setup(page)
      await expect(page.locator('html')).toHaveAttribute('lang', lang)
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
      const panel = section(page)
      if (lang === 'zh-CN') await accessible(page, '.daily-sync')
      for (const width of [1440, 1230, 1024, 789, 600, 390, 360, 320]) {
        await page.setViewportSize({ width, height: 900 })
        await panel.scrollIntoViewIfNeeded()
        const overflow = await panel.evaluate((el) =>
          [el, ...el.querySelectorAll('table,tr,td,th,.sync-actions,.panel-head')]
            .filter((e) => e.clientWidth && e.scrollWidth > e.clientWidth + 1)
            .map((e) => [e.tagName, e.className, e.clientWidth, e.scrollWidth]),
        )
        expect(overflow, lang + ' ' + theme + ' ' + width).toEqual([])
        expect(
          await panel
            .locator('time')
            .evaluateAll((items) =>
              items.every((el) => el.getClientRects().length <= 2 && el.parentElement!.clientWidth >= 100),
            ),
        ).toBe(true)
        expect(
          await panel
            .locator('.sync-actions')
            .first()
            .evaluate((el) => el.clientWidth),
        ).toBeGreaterThan(200)
        if (
          process.env.SDV_SYNC_SCREENSHOTS &&
          lang === 'zh-CN' &&
          theme === 'dark' &&
          [1440, 360].includes(width)
        )
          await panel.screenshot({ path: process.env.SDV_SYNC_SCREENSHOTS + '/sync-' + width + '.png' })
      }
      await panel.getByRole('combobox').press('Enter')
      const choices = page.getByRole('listbox')
      await expect(choices).toBeVisible()
      expect(
        await choices.evaluate(
          (el) =>
            el.getBoundingClientRect().left >= 0 &&
            el.getBoundingClientRect().right <= innerWidth + 1 &&
            [...el.querySelectorAll('[role="option"]')].every(
              (item) => item.scrollWidth <= item.clientWidth + 1,
            ),
        ),
      ).toBe(true)
      await page.keyboard.press('Escape')
      await expect(panel.getByRole('combobox')).toBeFocused()
      await panel.locator('.panel-head .primary').click()
      const dialog = page.getByRole('dialog')
      await expect(dialog).toContainText(linux.host)
      expect(await dialog.evaluate((d) => d.scrollWidth <= d.clientWidth + 1)).toEqual(true)
      if (lang === 'en-US') await accessible(page, 'dialog')
      await dialog.getByRole('button', { name: /^(关闭|Close|閉じる|닫기)$/ }).click()
      await page.close()
    }
  }
})

test('预同步默认选最新快照，同时接受历史版本和数据库里的单标的数据', async ({ page }) => {
  const old = { ...basket, name: '历史行情', provider: 'Twelve Data' }
  const latest = { ...sibling, name: '当前行情', provider: 'combined', supersedes: [old.id] }
  const single = { ...basket, id: 'csv-' + '3'.repeat(20), name: '单标的行情', count: 1, draft: true }
  const empty = { ...single, id: 'csv-' + '4'.repeat(20), name: '空数据集', count: 0 }
  await page.route('**/api/bootstrap', async (route) => {
    const state = (await (await route.fetch()).json()) as Bootstrap
    state.nodes = [linux]
    state.history = []
    state.job = null
    state.defaults.dataset = old.id
    state.datasets = [source, old, latest]
    state.draftDatasets = [single, empty]
    await route.fulfill({ json: state })
  })
  const reads: string[] = []
  await page.route('**/api/market-sync?dataset=*', (route) => {
    const id = new URL(route.request().url()).searchParams.get('dataset')!
    reads.push(id)
    const selected = [source, old, latest, single].find((item) => item.id === id)
    return route.fulfill({ json: { dataset: id, source: selected, copies: {}, task: null } })
  })
  await page.goto('/#devices')
  const choose = section(page).getByRole('combobox', { name: '选择同步行情' })
  await expect(choose).toContainText('当前行情')
  await expect.poll(() => reads.at(-1)).toBe(latest.id)
  await choose.click()
  const options = page.getByRole('listbox')
  await expect(options.getByRole('option', { name: /空数据集/ })).toHaveCount(0)
  await options.getByRole('option', { name: /历史行情/ }).click()
  await expect.poll(() => reads.at(-1)).toBe(old.id)
  await choose.click()
  await options.getByRole('option', { name: /单标的行情/ }).click()
  await expect.poll(() => reads.at(-1)).toBe(single.id)
})

test('键盘切换同名行情并独立同步、校验和清除，其他任务不能串到当前列表', async ({ page }) => {
  const { posts, probes, reads } = await setup(page)
  const panel = section(page)
  const select = panel.getByRole('combobox', { name: '选择同步行情' })
  const first = panel.getByRole('checkbox').first()
  const dialog = page.getByRole('dialog')
  await first.check()
  await select.press('Enter')
  const menu = page.getByRole('listbox')
  await expect(menu.getByRole('option', { name: /精选行情/ })).toHaveCount(2)
  await expect(menu).toContainText('#11111111')
  await expect(menu).toContainText('2020-01-02 – 2026-04-17')
  if (process.env.SDV_SYNC_SCREENSHOTS) {
    await menu.screenshot({ path: process.env.SDV_SYNC_SCREENSHOTS + '/sync-menu.png' })
  }
  await expect(menu.getByRole('option', { name: /A 股全市场/ })).toBeFocused()
  await page.keyboard.press('ArrowDown')
  await expect(menu.getByRole('option', { name: /#11111111/ })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(select).toBeFocused()
  await expect(panel).toContainText('每台 530.43 KB')
  await expect(first).not.toBeChecked()
  await expect(panel).not.toContainText('322.94 MB')
  await expect(panel).toContainText('版本 bbbbbbbb')
  expect(posts).toEqual([])
  expect(reads.at(-1)).toBe(basket.id)
  await button(page, '同步 ' + linux.name).click()
  await expect(dialog).toContainText('#11111111')
  await expect(dialog).toContainText('原始 CSV、Parquet 文件和标的详情保留在本机')
  await button(page, '开始同步 · 1 台').click()
  await expect(panel.getByRole('progressbar')).toBeVisible()
  await select.click()
  await page.getByRole('option', { name: /#22222222/ }).click()
  await expect(panel).toContainText('每台 450.00 KB')
  await expect(panel.getByRole('progressbar')).toHaveCount(0)
  await expect(panel.getByText('未同步', { exact: true })).toHaveCount(2)
  await expect(button(page, '同步 ' + linux.name)).toBeDisabled()
  await button(page, '查看进行中的任务').click()
  await expect(select).toContainText('#11111111')
  await button(page, '取消操作').click()
  await expect(panel).toContainText('已取消')
  await button(page, '校验 ' + linux.name).click()
  await expect(dialog).toContainText('#11111111')
  await button(page, '开始校验').click()
  await expect(dialog).toHaveCount(0)
  await expect(panel.getByRole('row').filter({ hasText: linux.name })).toContainText('已同步')
  await button(page, '清除 ' + linux.name + ' 的行情副本').click()
  await expect(dialog).toContainText('#11111111')
  await expect(dialog).not.toContainText('#22222222')
  await button(page, '确认清除').click()
  await expect(panel.getByText('未同步', { exact: true })).toHaveCount(2)
  await select.click()
  await page.getByRole('option', { name: /A 股全市场/ }).click()
  await expect(panel).toContainText('每台 322.94 MB')
  await expect(panel).toContainText('版本 e12a6bd1')
  expect(posts.filter((p) => p.action).map((p) => [p.action, p.dataset])).toEqual([
    ['sync', basket.id],
    ['verify', basket.id],
    ['clear', basket.id],
  ])
  expect(posts[0]).toMatchObject({ stamp: basket.stamp })
  expect(posts[2]).toMatchObject({ stamp: basket.stamp })
  expect(probes).toEqual([])
})

for (const stale of [true, false])
  test(
    '同步页选择不改变回测行情，导入行情必须匹配目标节点副本 ' + (stale ? '过期' : '就绪'),
    async ({ page }) => {
      const { custom, jobs, posts, reads } = await setup(page, [linux, win], basket)
      if (stale) custom.copies.one.state = 'stale'
      const panel = section(page)
      await panel.getByRole('combobox').click()
      await page.getByRole('option', { name: /A 股全市场/ }).click()
      await expect(panel).toContainText('每台 322.94 MB')
      const group = page.getByRole('group', { name: linux.name, exact: true })
      await group.getByRole('button', { name: '检测显卡' }).click()
      await button(page, '连接并检测').click()
      await group.getByRole('checkbox').check()
      await page.getByRole('link', { name: '策略工作台', exact: true }).click()
      await expect(page.getByRole('combobox', { name: '选择股票池' })).toContainText('#11111111')
      await button(page, '运行回测').click()
      const dialog = page.getByRole('dialog')
      if (stale) {
        await expect(dialog).toContainText('请先将「精选行情')
        await expect(dialog).toContainText('#11111111')
        await expect(dialog.locator('.gpu-targets')).toContainText('需更新')
        await expect(button(page, '确认运行')).toBeDisabled()
        expect(jobs).toEqual([])
      } else {
        await expect(dialog).toContainText('读取远端副本')
        await expect(dialog).toContainText('#11111111')
        await button(page, '确认运行').click()
        await expect(page.getByText('拦截测试任务')).toBeVisible()
        expect(jobs[0].config).toMatchObject({ dataset: basket.id })
        const devices = jobs[0].devices as Record<string, unknown>[]
        expect(devices.find((n) => n.node === linux.id)).toMatchObject({
          confirmPackage: basket.id,
          confirmReplica: custom.copies.one.version,
        })
        expect(devices.find((n) => !n.node)).not.toHaveProperty('confirmReplica')
      }
      expect(reads.at(-1)).toBe(basket.id)
      expect(posts).toEqual([])
    },
  )

test('聊天普通回测也需同步并明确确认，切换节点不会沿用先前的确认', async ({ page }) => {
  const { custom, jobs, posts } = await setup(page, [linux, manual], basket)
  const group = page.getByRole('group', { name: linux.name, exact: true })
  await group.getByRole('button', { name: '检测显卡' }).click()
  await button(page, '连接并检测').click()
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await page.route('**/api/assistant', (r) =>
    r.fulfill({
      json: {
        text: '本机测试',
        tool: {
          name: 'run_grid_search',
          count: 12,
          requestedCards: 2,
          config: r.request().postDataJSON().config,
        },
      },
    }),
  )
  await button(page, 'AI 助手').click()
  const input = page.getByRole('textbox', { name: '向 AI 提问' })
  await input.fill('回测当前股票池')
  await input.press('Enter')
  const card = page.locator('.assistant .tool-card')
  const run = card.getByRole('button', { name: '运行回测' })
  const extra = card.getByRole('checkbox', { name: /计算节点 A/ })
  const consent = card.getByRole('checkbox', { name: /允许在所选节点运行/ })
  await extra.check()
  await expect(card).toContainText('读取远端副本')
  await expect(run).toBeDisabled()
  await consent.check()
  await expect(run).toBeEnabled()
  await extra.uncheck()
  custom.copies.one.state = 'stale'
  await extra.check()
  await expect(card).toContainText('请先将「精选行情')
  await expect(run).toBeDisabled()
  await expect(consent).toHaveCount(0)
  expect(jobs).toEqual([])
  await extra.uncheck()
  custom.copies.one.state = 'ready'
  await extra.check()
  await expect(consent).not.toBeChecked()
  await consent.check()
  await run.click()
  await expect(card).toContainText('拦截测试任务')
  const selected = jobs[0].devices as Record<string, unknown>[]
  expect(selected.find((n) => n.node === linux.id)).toMatchObject({
    confirmPackage: basket.id,
    confirmReplica: custom.copies.one.version,
  })
  expect(posts).toEqual([])
})

async function openRun(page: Page, nodes: NodeConfig[]) {
  for (const node of nodes) {
    const group = page.getByRole('group', { name: node.name, exact: true })
    await group.getByRole('button', { name: '检测显卡' }).click()
    await button(page, '连接并检测').click()
    await expect(group.getByRole('checkbox').first()).toBeVisible()
    for (const checkbox of await group.getByRole('checkbox').all()) await checkbox.check()
  }
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await button(page, '运行回测').click()
  const dialog = page.getByRole('dialog', { name: '确认运行回测' })
  await expect(dialog).toBeVisible()
  return dialog
}

test('取消预同步后旧记录不能放行，确认回测直接提交已读到的版本', async ({ page }) => {
  const { data, reads, posts, jobs } = await setup(page)
  data.task = {
    id: 'cancelled',
    dataset: source.id,
    running: false,
    cancelled: true,
    action: 'sync',
    items: { one: { state: 'cancelled', done: 0, uploaded: 0 } },
  }
  const dialog = await openRun(page, [linux])
  const run = button(page, '确认运行')
  await expect(dialog.locator('.gpu-targets')).toContainText('已取消')
  await expect(run).toBeDisabled()
  expect(jobs).toEqual([])
  data.task = null
  await button(page, '重新检查').click()
  await expect(dialog.locator('.gpu-targets')).toContainText('已同步')
  await expect(run).toBeEnabled()
  const beforeSubmit = [...reads]
  await run.click()
  await expect.poll(() => jobs.length).toBe(1)
  expect(jobs[0].devices).toContainEqual(
    expect.objectContaining({ node: linux.id, confirmReplica: ready.version }),
  )
  expect(reads).toEqual(beforeSubmit)
  expect(posts).toEqual([])
})

test('多卡缺一台就暂停，同步只处理未就绪的主机，结束后仍需确认运行', async ({ page }) => {
  const { data, posts, jobs } = await setup(page)
  await page.route('**/api/nodes/probe', (r) =>
    r.fulfill({
      json:
        r.request().postDataJSON().id === win.id
          ? [0, 1].map((index) => ({
              ...remote,
              index,
              uuid: String(index + 3).repeat(8) + remote.uuid.slice(8),
            }))
          : [remote],
    }),
  )
  const dialog = await openRun(page, [linux, win])
  const run = button(page, '确认运行')
  const sync = button(page, '同步行情 · 1 台')
  const targets = dialog.locator('.gpu-targets li')
  await expect(targets.filter({ hasText: linux.name })).toContainText('已同步')
  await expect(targets.filter({ hasText: win.name }).filter({ hasText: '需更新' })).toHaveCount(2)
  await expect(dialog.getByRole('alert')).toContainText(win.name)
  await expect(dialog.getByRole('alert')).not.toContainText(linux.name)
  await expect(dialog.getByText('动态分配', { exact: true })).toHaveCount(4)
  await expect(run).toBeDisabled()
  await accessible(page, '.run-market')
  await sync.focus()
  await sync.press('Enter')
  const confirm = page.getByRole('dialog', { name: '确认同步行情' })
  await expect(confirm).toContainText(win.host)
  await expect(confirm).not.toContainText(linux.host)
  await expect(confirm).toContainText(source.name)
  await confirm.getByRole('button', { name: '取消' }).click()
  await expect(sync).toBeFocused()
  expect(posts).toEqual([])
  await sync.click()
  await button(page, '开始同步 · 1 台').click()
  await expect(dialog.getByRole('progressbar')).toBeVisible()
  await expect(targets.filter({ hasText: '正在同步' })).toHaveCount(2)
  expect(posts).toEqual([
    {
      action: 'sync',
      confirmAction: 'sync',
      dataset: 'daily',
      stamp: source.stamp,
      targets: [{ id: win.id, confirmHost: win.host, confirmPort: win.port, confirmPlatform: 'windows' }],
    },
  ])
  await expect(run).toBeDisabled()
  data.task!.running = false
  data.task!.items.two.state = 'done'
  data.copies.two = ready
  await expect(run).toBeEnabled()
  await expect(targets.filter({ hasText: '已同步' })).toHaveCount(3)
  await expect(dialog.getByRole('alert')).toHaveCount(0)
  expect(jobs).toEqual([])
  await run.click()
  await expect.poll(() => jobs.length).toBe(1)
  const selected = jobs[0].devices as Record<string, unknown>[]
  expect(selected.filter((d) => d.node).map((d) => d.confirmReplica)).toEqual([
    ready.version,
    ready.version,
    ready.version,
  ])
})

test('确认时同步记录已失效，保持确认框并可修复；同步失败不放行', async ({ page }) => {
  const { data, posts, jobs } = await setup(page)
  let unblock!: () => void
  const hold = new Promise<void>((resolve) => (unblock = resolve))
  await page.route(
    '**/api/jobs',
    async (r) => {
      await hold
      return r.fulfill({ status: 409, json: { error: '检查失败', marketIssues: { one: 'sync' } } })
    },
    { times: 1 },
  )
  const dialog = await openRun(page, [linux])
  const run = button(page, '确认运行')
  await run.click()
  await expect(dialog.getByRole('status')).toContainText('正在提交任务')
  await expect(run).toBeDisabled()
  await expect(button(page, '取消')).toBeDisabled()
  await expect(button(page, '关闭')).toBeDisabled()
  await expect(dialog.getByRole('checkbox')).toBeDisabled()
  unblock()
  await expect(dialog.locator('.run-market')).toBeFocused()
  await expect(dialog.getByRole('alert')).toContainText(linux.name)
  await expect(run).toBeDisabled()
  expect(posts).toEqual([])
  await button(page, '同步行情 · 1 台').click()
  await button(page, '开始同步 · 1 台').click()
  await expect(dialog.getByRole('progressbar')).toBeVisible()
  data.task!.running = false
  Object.assign(data.task!.items.one, { state: 'failed', error: '请检查连接' })
  await expect(dialog.getByRole('alert')).toContainText('请检查连接')
  await expect(run).toBeDisabled()
  expect(jobs).toEqual([])
  await button(page, '同步行情 · 1 台').click()
  await button(page, '开始同步 · 1 台').click()
  await expect(dialog.getByRole('progressbar')).toBeVisible()
  data.task!.running = false
  data.task!.items.one.state = 'done'
  await expect(run).toBeEnabled()
  expect(jobs).toEqual([])
  await run.click()
  await expect.poll(() => jobs.length).toBe(1)
  expect(posts).toHaveLength(2)
})

test('已有项目行情不一致需手动同步，连接失败可重试，始终不发起自动上传', async ({ page }) => {
  const { posts, jobs } = await setup(page)
  await page.route('**/api/nodes/probe', (r) => r.fulfill({ json: [{ ...remote, usePackage: false }] }))
  const responses = ['project', 'unavailable']
  await page.route(
    '**/api/jobs',
    (r) =>
      r.fulfill({ status: 409, json: { error: '检查失败', marketIssues: { other: responses.shift() } } }),
    { times: 2 },
  )
  const dialog = await openRun(page, [manual])
  const run = button(page, '确认运行')
  const retry = button(page, '重新检查')
  await expect(dialog).toContainText('只读核验')
  await run.click()
  await expect(dialog.getByRole('alert')).toContainText('手动')
  await expect(dialog.getByRole('alert')).toContainText(manual.name)
  await expect(dialog.getByRole('button', { name: /同步行情/ })).toHaveCount(0)
  await expect(run).toBeDisabled()
  await retry.click()
  await run.click()
  await expect(dialog.getByRole('alert')).toContainText('无法核验')
  await expect(run).toBeDisabled()
  await retry.click()
  await run.click()
  await expect.poll(() => jobs.length).toBe(1)
  expect(posts).toEqual([])
})

test('读取失败、版本无效或副本缺失时，远端单卡和多卡均不能确认', async ({ page }) => {
  const { data, posts, jobs } = await setup(page)
  await page.route(
    '**/api/market-sync?dataset=daily',
    (r) => r.fulfill({ status: 500, json: { error: '读取失败' } }),
    { times: 1 },
  )
  const dialog = await openRun(page, [linux])
  const run = button(page, '确认运行')
  await expect(dialog.getByRole('alert')).toContainText('读取失败')
  await expect(run).toBeDisabled()
  data.copies.one.version = 'bad-version'
  await button(page, '重新检查').click()
  await expect(dialog.getByRole('alert')).toContainText(linux.name)
  await expect(run).toBeDisabled()
  await button(page, '取消').click()
  await page.getByRole('link', { name: '计算资源', exact: true }).click()
  await page.getByRole('checkbox', { name: /4060/ }).uncheck()
  delete data.copies.one
  await openRun(page, [linux])
  await expect(dialog.locator('.gpu-targets')).toContainText('未同步')
  await expect(dialog).not.toContainText('按需上传')
  await expect(run).toBeDisabled()
  expect(jobs).toEqual([])
  data.copies.one = ready
  await button(page, '重新检查').click()
  await expect(run).toBeEnabled()
  await run.click()
  await expect.poll(() => jobs.length).toBe(1)
  expect(jobs[0].confirmReplica).toBe(ready.version)
  expect(posts).toEqual([])
})

test('快速切换时不显示旧副本，异常响应不能代替选择的行情', async ({ page }) => {
  const { posts } = await setup(page)
  const panel = section(page)
  const select = panel.getByRole('combobox')
  let unblock!: () => void
  const blocked = new Promise<void>((resolve) => {
    unblock = resolve
  })
  let first = true
  await page.route('**/api/market-sync?dataset=' + basket.id, async (r) => {
    if (first) {
      first = false
      await blocked
    }
    await r.fulfill({ json: { dataset: 'daily', source, copies: { one: ready }, task: null } })
  })
  await select.click()
  await page.getByRole('option', { name: /#11111111/ }).click()
  await expect(panel).toContainText('正在读取同步记录')
  await expect(button(page, '同步 ' + linux.name)).toBeDisabled()
  await expect(panel).not.toContainText('版本 e12a6bd1')
  await select.click()
  await page.getByRole('option', { name: /#22222222/ }).click()
  unblock()
  await expect(panel).toContainText('每台 450.00 KB')
  await expect(panel).not.toContainText('已同步')
  await select.click()
  await page.getByRole('option', { name: /#11111111/ }).click()
  await expect(panel).toContainText('本机行情已变化，请刷新后再确认')
  await expect(button(page, '同步 ' + linux.name)).toBeDisabled()
  await expect(panel).not.toContainText('版本 e12a6bd1')
  expect(posts).toEqual([])
})

test('多卡运行前的行情提醒在四种语言下可读，窄屏可用键盘确认或取消同步', async ({ context }) => {
  for (const [lang, theme] of [
    ['zh-CN', 'dark'],
    ['en-US', 'light'],
    ['ja-JP', 'dark'],
    ['ko-KR', 'light'],
  ]) {
    const page = await context.newPage()
    await page.addInitScript(
      ([a, b]) => {
        localStorage.setItem('sdv-language', a)
        localStorage.setItem('sdv-theme', b)
      },
      [lang, theme],
    )
    await page.setViewportSize({ width: 1440, height: 940 })
    const { data, jobs, posts } = await setup(page)
    data.copies.one.state = 'stale'
    const node = page.getByRole('group', { name: linux.name, exact: true })
    await node.getByRole('button', { name: /^(检测显卡|Detect GPUs|GPU 감지|GPU を検出)$/ }).click()
    await page
      .getByRole('button', { name: /^(连接并检测|Connect and detect|연결 후 감지|接続して検出)$/ })
      .click()
    await node.getByRole('checkbox').check()
    await page.getByRole('link', { name: /^(策略工作台|Workbench|전략 작업실|ワークスペース)$/ }).click()
    await page
      .getByRole('button', { name: /^(运行回测|Run backtest|백테스트 실행|バックテスト実行)$/ })
      .click()
    const dialog = page.getByRole('dialog').first()
    const sync = dialog.locator('.run-market .primary')
    await expect(dialog.getByRole('alert')).toContainText(linux.name)
    if (lang === 'en-US') await expect(sync).toHaveText('Sync data · 1 node')
    await expect(dialog.locator(':scope > .actions .primary')).toBeDisabled()
    await accessible(page, 'dialog')
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: width > 600 ? 940 : 740 })
      await expect(sync).toBeInViewport()
      const overflow = await dialog.evaluate((d) =>
        [d, ...d.querySelectorAll('.modal-body,.run-market,.sync-actions,.button')]
          .filter((el) => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
          .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
      )
      expect(overflow, lang + ' / ' + width).toEqual([])
      if (process.env.SDV_SYNC_SCREENSHOTS)
        await dialog.screenshot({
          animations: 'disabled',
          path: process.env.SDV_SYNC_SCREENSHOTS + '/preflight-' + lang + '-' + width + '.png',
        })
    }
    await sync.focus()
    await sync.press('Enter')
    const nested = page.locator('dialog dialog')
    await expect(nested).toContainText(linux.host)
    await expect(nested.locator('.actions .primary')).toBeInViewport()
    await nested.getByRole('button', { name: /^(取消|Cancel|취소|キャンセル)$/ }).click()
    await expect(sync).toBeFocused()
    expect(posts).toEqual([])
    expect(jobs).toEqual([])
    await page.close()
  }
})
