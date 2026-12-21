import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import AxeBuilder from '@axe-core/playwright'
import { choose } from './controls.ts'
import type { Bootstrap } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const saved = (p: Page) => p.evaluate(() => localStorage.getItem('sdv-studio-1'))
const header = (p: Page) => p.locator('.site-head .language-picker [role=combobox]')

// Never inherit a report from a preceding test or require a particular GPU.
async function open(p: Page, custom = false) {
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const defaults = {
    ...info.defaults,
    dataset: 'demo',
    start: '2024-01-02',
    end: '2025-12-31',
    ...(custom ? { name: '用户策略 {1}', code: '# 我的注释\nscore = missing_value', axes: [] } : {}),
  }
  await p.route('**/api/bootstrap', (r) =>
    r.fulfill({ json: { ...info, defaults, nodes: [], job: null, history: [] } }),
  )
  await p.goto('/')
  await expect(p.locator('.cm-content')).toBeVisible()
}

test('键盘及偏好设置切换四种语言，保留原始策略、网格和日期', async ({ page: p }) => {
  await open(p)
  const raw = await saved(p)
  expect(raw).toBeTruthy()
  const picker = header(p)
  await expect(picker).toHaveAccessibleName('界面语言')
  await picker.press('Enter')
  const choices = p.getByRole('option')
  await expect(choices).toHaveText(['简体中文', 'English', '한국어', '日本語'])
  expect(await choices.evaluateAll((items) => items.map((item) => item.getAttribute('lang')))).toEqual([
    'zh-CN',
    'en-US',
    'ko-KR',
    'ja-JP',
  ])
  await expect(choices.first()).toBeFocused()
  await p.keyboard.press('ArrowDown')
  await expect(choices.nth(1)).toBeFocused()
  await p.keyboard.press('Enter')
  await expect(picker).toBeFocused()
  await expect(p.locator('html')).toHaveAttribute('lang', 'en-US')
  await expect(p).toHaveTitle('Workbench · Sandevistan')
  await expect(p.locator('.cm-content')).toHaveAttribute('aria-label', 'Factor strategy code')
  await expect(p.locator('.cm-content')).toContainText('# Short-term reversal')
  await expect(p.locator('h1')).toContainText('Price-volume reversal')
  await button(p, 'Help & preferences').click()
  const preferences = p.getByRole('dialog')
  await preferences.getByRole('combobox', { name: 'Language' }).click()
  await preferences.getByRole('option', { name: '한국어' }).click()
  await expect(preferences).toContainText('도움말 및 환경설정')
  await expect(preferences.getByRole('listbox')).toBeHidden()
  await preferences.getByRole('button', { name: '닫기', exact: true }).click()
  await expect(p.locator('html')).toHaveAttribute('lang', 'ko-KR')
  await expect(button(p, '백테스트 실행')).toBeVisible()
  await p.reload()
  await expect(header(p)).toHaveAccessibleName('언어')
  await expect(p).toHaveTitle('전략 작업실 · Sandevistan')
  await choose(p, '언어', '日本語')
  await expect(p.locator('html')).toHaveAttribute('lang', 'ja-JP')
  await expect(p.locator('.cm-content')).toHaveAttribute('aria-label', 'ファクター戦略コード')
  await expect(p.locator('nav a')).toHaveText([
    'ワークスペース',
    '戦略一覧',
    'データベース',
    '実行履歴',
    '計算リソース',
  ])
  await expect(p.locator('.code-info')).toContainText('構文チェック済み')
  await choose(p, '言語', '简体中文')
  await expect(p.locator('.cm-content')).toContainText('# 计算短期反转因子')
  expect(await saved(p)).toEqual(raw)
})

test('四种语言在工具栏和报表切换布局时仍能完整显示导航、运行按钮和指标名称', async ({ page: p }) => {
  await openWithReport(p)
  const controls = p.locator(
    '.nav-shell, .nav-actions, .run-tools, .run-tools button, .metrics, .metrics dt, .help-tip',
  )
  await expect(p.locator('.metrics dt')).toHaveCount(5)
  for (const [label, language] of [
    ['界面语言', 'English'],
    ['Language', '한국어'],
    ['언어', '日本語'],
    ['言語', '简体中文'],
  ] as const) {
    await choose(p, label, language)
    await p.evaluate(() => document.fonts.ready)
    for (const width of [320, 360, 376, 430, 560, 561, 600, 716, 835, 935, 990, 1081, 1100, 1180]) {
      await p.setViewportSize({ width, height: 900 })
      await expect(p.locator('.market-name')).toBeVisible()
      const clipped = await controls.evaluateAll((items) =>
        items.filter((e) => e.clientWidth && e.scrollWidth > e.clientWidth + 1).map((e) => e.textContent),
      )
      expect(clipped, `${language} at ${width}px`).toEqual([])
    }
  }
})

test('语言跨标签页同步，切换时保留用户内容并翻译已有校验提示', async ({ page: p, context }) => {
  await open(p, true)
  const alert = p.locator('.code-info [role=alert]')
  await expect(alert).toContainText('未定义 missing_value')
  const raw = await saved(p)
  const other = await context.newPage()
  await open(other, true)
  await choose(other, '界面语言', 'English')
  await expect(p.locator('html')).toHaveAttribute('lang', 'en-US')
  await expect(alert).toContainText('Line 2 · Undefined name missing_value')
  await expect(p.locator('h1')).toContainText('用户策略 {1}')
  await expect(p.locator('.cm-content')).toContainText('# 我的注释')
  expect(await saved(p)).toEqual(raw)
  await other.evaluate(() => localStorage.removeItem('sdv-language'))
  await expect(p.locator('html')).toHaveAttribute('lang', 'zh-CN')
  await expect(alert).toContainText('未定义 missing_value')
})

test('日期控件与算子搜索使用当前语言，取消后未改变日期', async ({ page: p }) => {
  await open(p)
  const raw = await saved(p)
  await choose(p, '界面语言', 'English')
  await button(p, 'Operators').click()
  await p.getByPlaceholder('Search functions or descriptions').fill('Exponential moving average')
  await expect(p.locator('.operator-list button')).toHaveCount(1)
  await expect(p.locator('.operator-list')).toContainText('ema(')
  await button(p, 'Close').click()
  await choose(p, 'Language', '한국어')
  await button(p, '기간 설정').click()
  const trigger = p.locator('.period-main .period-picker > button')
  await trigger.click()
  const calendar = p.getByRole('dialog', { name: '기본 기간 날짜 범위' })
  await expect(calendar.getByRole('button', { name: '이전 달' })).toBeVisible()
  await calendar.getByRole('button', { name: '2025년', exact: true }).click()
  await calendar.getByRole('button', { name: '적용', exact: true }).click()
  await expect(calendar).toBeHidden()
  await button(p, '취소').click()
  await choose(p, '언어', '日本語')
  await button(p, '期間設定').click()
  await trigger.click()
  const japanese = p.getByRole('dialog', { name: 'メイン期間の日付範囲' })
  await expect(japanese.getByRole('button', { name: '前の月' })).toBeVisible()
  await japanese.getByRole('button', { name: 'キャンセル', exact: true }).click()
  await expect(japanese).toBeHidden()
  await button(p, 'キャンセル').click()
  expect(await saved(p)).toEqual(raw)
})

test('窄屏可切换语言，浏览器拒绝存储时仍能使用', async ({ page: p }) => {
  await p.setViewportSize({ width: 360, height: 800 })
  await p.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() {
        throw new DOMException('denied', 'SecurityError')
      },
    })
  })
  await open(p)
  await choose(p, '界面语言', 'English')
  await expect(p.getByText('Language will apply only to this page.')).toBeVisible()
  await choose(p, 'Language', '한국어')
  await choose(p, '언어', '日本語')
  await expect(p.locator('.code-info')).toContainText('構文チェック済み')
  expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360)
  await p.reload()
  await expect(header(p)).toHaveAccessibleName('界面语言')
})

test('英文快捷操作使用本地语义模型的中文示例，预览译文不修改策略', async ({ page: p }) => {
  await open(p)
  const raw = await saved(p)
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const t = info.templates[2]
  await p.route('**/api/assistant', (r) =>
    r.fulfill({
      json: {
        text: t.description + ' 可在副本中试用，保留原策略。',
        new: true,
        patch: { name: t.name, axes: t.axes, code: t.code },
      },
    }),
  )
  await choose(p, '界面语言', 'English')
  await button(p, 'AI assistant').click()
  const request = p.waitForRequest('**/api/assistant')
  await button(p, 'Create a strategy').click()
  expect((await request).postDataJSON()).toMatchObject({ text: '写一个低波动因子', useModel: false })
  await expect(p.locator('.question')).toHaveText('Write a low-volatility factor')
  await expect(p.locator('.answer')).toContainText('Try this in a copy')
  await expect(p.locator('.patch')).toContainText('Low volatility')
  await expect(p.locator('.patch pre')).toContainText('# Daily return standard deviation')
  expect(await saved(p)).toEqual(raw)
})

async function openWithReport(p: Page, completing = false) {
  const info: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
  const report = {
    id: 'language-report',
    config: {
      ...info.defaults,
      name: 'My run',
      code: 'score = pct_change(close, window)',
      axes: [{ name: 'window', values: [3, 5] }],
    },
    source: info.datasets[0],
    device: '2 卡并行',
    node: '本机 + My node',
    seconds: 1,
    dates: ['2025-01-02', '2025-01-03'],
    baseDate: '2024-12-31',
    benchmark: { gain: [0, 0] },
    rows: [3, 5].map((window, id) => ({
      id,
      params: { window },
      metrics: { total: 0.123456789 + id, sharpe: 2 - id },
      curves: { gain: [0, 0.123456789 + id] },
      periods: { '2025': 0.123, '2025-01': 0.123 },
    })),
  }
  const job = completing
    ? { id: report.id, state: 'running', name: report.config.name, total: 2, done: 1 }
    : null
  if (job) {
    await p.route('**/api/jobs/' + job.id, (r) => r.fulfill({ json: { ...job, state: 'done', done: 2 } }))
    await p.route('**/api/runs', (r) => r.fulfill({ json: [report] }))
  }
  await p.route('**/api/bootstrap', (r) =>
    r.fulfill({ json: { ...info, nodes: [], history: [report], job } }),
  )
  await p.route('**/api/runs/language-report', (r) => r.fulfill({ json: report }))
  await p.goto('/')
}

test('回测完成提示不会遮挡网格结果的表头', async ({ page: p }) => {
  await p.setViewportSize({ width: 1440, height: 850 })
  await openWithReport(p, true)
  const header = p.locator('.reports thead').first()
  const notice = p.locator('.toast-region')
  await expect(header).toBeVisible()
  await expect(notice).toContainText('2 次回测已完成')
  const bar = (await notice.boundingBox())!
  expect(bar.y + bar.height).toBeLessThanOrEqual((await header.boundingBox())!.y)
})

test('窄屏报表只在有隐藏列时提供滚动按钮，并保留可操作的详情列', async ({ page: p }) => {
  await openWithReport(p)
  const grid = p.getByRole('region', { name: '参数组合表现' })
  const next = button(p, '向右滚动表格')
  const prev = button(p, '向左滚动表格')
  await expect(grid).toBeVisible()
  await expect(next).toBeHidden()
  await p.setViewportSize({ width: 360, height: 780 })
  await expect(prev).toBeDisabled()
  await expect(next).toBeEnabled()
  const details = button(p, '详情').first()
  const offset = () => grid.evaluate((el) => el.scrollLeft)
  await details.click()
  expect(await offset()).toBe(0)
  await button(p, '关闭').click()
  await next.click()
  await expect.poll(offset).toBeGreaterThan(0)
  await prev.click()
  await expect.poll(offset).toBe(0)
  await p.setViewportSize({ width: 1440, height: 900 })
  await expect(next).toBeHidden()
})

test('指标说明可单击固定、再次单击或按 Esc 或点外部关闭', async ({ page: p }) => {
  await openWithReport(p)
  const help = button(p, '累计收益说明')
  const tip = p.getByRole('tooltip')
  await help.hover()
  await expect(tip).toBeVisible()
  await help.click()
  await p.mouse.move(2, 100, { steps: 5 })
  await expect(tip).toBeVisible()
  await help.click()
  await expect(tip).toBeHidden()
  await help.click()
  await expect(tip).toBeVisible()
  await p.keyboard.press('Escape')
  await expect(tip).toBeHidden()
  await help.press('Enter')
  await expect(tip).toBeVisible()
  await p.locator('main').click({ position: { x: 2, y: 3 } })
  await expect(tip).toBeHidden()
})

test('翻译报表和 CSV 表头时保留排序、组合、数值和原始列名', async ({ page: p }) => {
  await openWithReport(p)
  await button(p, '查看组合 02').click()
  await button(p, '夏普比率').click()
  const order = p.locator('.grid-table tbody .choose')
  await expect(order).toHaveText(['#02', '#01'])
  const before = await p.locator('.metrics dd').allTextContents()
  const exportRows = async (label: string) => {
    const file = p.waitForEvent('download')
    await button(p, label).click()
    return (await readFile(await (await file).path(), 'utf8')).split('\r\n')
  }
  const [zh, ...original] = await exportRows('导出 CSV')
  expect(zh).toContain('"组合","param__window","total"')
  await choose(p, '界面语言', 'English')
  await expect(p.locator('th[aria-sort]')).toHaveText('Sharpe ratio')
  await expect(order).toHaveText(['#02', '#01'])
  await expect(p.locator('.choose-row')).toContainText('Set #02')
  await expect(p.locator('.metrics dd')).toHaveText(before)
  await expect(p.locator('.reports')).toContainText('2 GPUs in parallel')
  const [en, ...rows] = await exportRows('Export CSV')
  expect(en).toContain('"Set","param__window","total"')
  expect(rows).toEqual(original)
  expect(rows[0]).toContain('0.123456789')
  await p.getByRole('tab', { name: 'Monthly returns' }).click()
  await expect(p.locator('.heatmap')).toContainText('Jan')
  await choose(p, 'Language', '한국어')
  await expect(p.locator('.heatmap')).toContainText('1월')
  await choose(p, '언어', '日本語')
  await expect(p.locator('.heatmap')).toContainText('1月')
  await expect(p.locator('.choose-row')).toContainText('組 #02')
})

test('语言选单打开时背景不可聚焦，取消后焦点返回，语言保持不变', async ({ page: p }) => {
  await open(p)
  const picker = header(p)
  await picker.press('Enter')
  await expect(p.getByRole('option', { name: '简体中文' })).toBeFocused()
  const audit = await new AxeBuilder({ page: p })
    .withRules(['aria-hidden-focus', 'aria-required-children', 'valid-lang'])
    .analyze()
  expect(audit.violations.map((v) => v.id)).toEqual([])
  await p.keyboard.press('Escape')
  await expect(picker).toBeFocused()
  await expect(p.locator('html')).toHaveAttribute('lang', 'zh-CN')
  await p.keyboard.press('Tab')
  await expect(button(p, '切换浅色模式')).toBeFocused()
})

test('服务不可用时可切换语言并重试，不支持的已存语言回退为简体中文', async ({ page: p }) => {
  await p.addInitScript(() => localStorage.setItem('sdv-language', 'unsupported'))
  await p.route('**/api/bootstrap', (r) => r.abort('failed'), { times: 1 })
  await p.goto('/')
  await expect(p.getByText('本机服务连接失败')).toBeVisible()
  await choose(p, '界面语言', 'English')
  await expect(p.locator('.start-page')).toContainText('Not connected to the local Studio service.')
  await button(p, 'Retry').click()
  await expect(header(p)).toHaveAccessibleName('Language')
  await expect(p.locator('.cm-content')).toHaveAttribute('aria-label', 'Factor strategy code')
})
