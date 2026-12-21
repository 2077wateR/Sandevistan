import { test, expect, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { choose } from './controls.ts'
import type { Notebook } from '../src/mining.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
async function ask(p: Page, text: string) {
  const field = p.getByRole('textbox', { name: '向 AI 提问' })
  await field.fill(text)
  await field.press('Enter')
  await expect(field).toHaveValue('')
}
async function mining(p: Page) {
  await p.goto('/')
  await button(p, 'AI 助手').click()
  const box = p.locator('.assistant')
  await expect(box.locator('.assistant-modes')).toHaveCount(0)
  await ask(p, '请用模拟市场研究一个低换手反转策略')
  await expect(box.locator('.research-plan')).toBeVisible()
  await button(p, '调整研究计划').click()
  return box
}

async function audit(p: Page) {
  const result = await new AxeBuilder({ page: p })
    .include('.assistant')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(result.violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([])
}
for (const [locale, theme] of [
  ['zh-CN', 'dark'],
  ['en-US', 'light'],
  ['ja-JP', 'dark'],
  ['ko-KR', 'light'],
]) {
  test('320 像素宽度下对话研究计划和日期名称可访问 ' + locale, async ({ page: p }) => {
    await p.addInitScript(
      ([lang, palette]) => {
        localStorage.setItem('sdv-language', lang)
        localStorage.setItem('sdv-theme', palette)
        localStorage.setItem('sdv-assistant-width', '320')
      },
      [locale, theme],
    )
    const info = await (await p.request.get('/api/bootstrap')).json()
    await p.route('**/api/bootstrap', (route) =>
      route.fulfill({
        json: {
          ...info,
          job: null,
          history: [],
          defaults: { ...info.defaults, dataset: 'demo', start: '2024-01-02', end: '2025-12-31' },
        },
      }),
    )
    await p.goto('/')
    await p
      .getByRole('button', { name: /^AI (助手|assistant|도우미|アシスタント)$/i })
      .first()
      .click()
    await p.locator('.assistant .suggestions button').first().click()
    await p.locator('.research-plan .tool-disclosure button[aria-expanded]').first().click()
    await expect(p.locator('.research-dates time')).toHaveCount(6)
    await expect(p.locator('.assistant')).toHaveCSS('width', '320px')
    expect(await p.locator('.messages').evaluate((el) => el.scrollWidth <= el.clientWidth + 1)).toBe(true)
    await expect(p.locator('.research-plan')).not.toContainText('AlphaGPT')
    await audit(p)
  })
}

test('仅聊天生成计划不提交任务，窄屏可选日期与校验预算，刷新后计划不能执行', async ({ page: p }) => {
  const requests: string[] = []
  p.on('request', (req) => {
    if (req.method() === 'POST') requests.push(new URL(req.url()).pathname)
  })
  await p.addInitScript(() => {
    localStorage.setItem('sdv-assistant-width', '320')
  })
  await p.route('**/api/mining/runtime', (r) =>
    r.fulfill({ json: { ready: false, version: '1.0.0', installing: false, failed: false } }),
  )
  const box = await mining(p)
  await expect(box.getByRole('button', { name: '安装 RD-Agent' })).toBeVisible()
  await expect(box.getByRole('button', { name: '开始研究' })).toBeDisabled()
  await expect(box.locator('.research-dates li')).toHaveCount(3)
  const goal = box.getByRole('textbox', { name: '研究目标' })
  await goal.fill('低换手量价策略')
  await button(p, '调整研究计划').click()
  await expect(box.getByRole('textbox', { name: '向 AI 提问' })).toBeVisible()
  await button(p, '调整研究计划').click()
  await expect(goal).toHaveValue('低换手量价策略')
  await box.locator('.period-picker>button').click()
  const calendar = box.locator('.period-picker [role="dialog"]')
  await expect(calendar).toBeVisible()
  await expect(calendar.locator('[data-side="prev"]')).toBeInViewport({ ratio: 1 })
  expect(
    await calendar.evaluate((el) =>
      [el, el.firstElementChild!, el.querySelector('[role="group"]')!].every(
        (e) => e.scrollWidth <= e.clientWidth + 1,
      ),
    ),
  ).toBe(true)
  await p.keyboard.press('Escape')
  await expect(box).toBeVisible()
  const input = box.getByRole('spinbutton', { name: '迭代轮数' })
  await input.fill('20')
  await input.press('Tab')
  const batch = box.getByRole('spinbutton', { name: '每轮候选' })
  await expect(batch).toHaveAttribute('aria-valuemin', '1')
  await expect(batch).toHaveAttribute('aria-valuemax', '8')
  await batch.fill('0')
  await expect(batch).toHaveAttribute('aria-invalid', 'true')
  await expect(batch).toHaveAccessibleDescription(/1 至 8/)
  await batch.fill('1')
  await batch.press('ArrowDown')
  await expect(batch).toHaveValue('1')
  await batch.fill('8')
  await batch.press('Tab')
  await expect(box.getByText(/最多研究 100/)).toBeVisible()
  const panels = box.locator('.messages,.research-plan,.period-editor,.research-dates,.research-numbers')
  expect(
    await panels.evaluateAll((nodes) =>
      nodes.every((el) => el.clientWidth > 230 && el.scrollWidth <= el.clientWidth + 1),
    ),
  ).toBeTruthy()
  expect(requests.filter((path) => /^\/api\/(jobs|mining($|\/install))/.test(path))).toEqual([])
  await p.reload()
  await button(p, 'AI 助手').click()
  await expect(box.getByText('已保存的建议仅供查看，请重新提问。')).toBeVisible()
  await expect(box.locator('.research-plan')).toHaveCount(0)
})

test('用户 API 驱动真实 RD-Agent 两轮挖掘，后台恢复、导出、回测与复制', async ({ page: p }) => {
  const plugin = await (await p.request.get('/api/mining')).json()
  const devices = await (await p.request.get('/api/devices')).json()
  test.skip(
    !plugin.runtime.ready || !devices.cards.some((g: { available: boolean }) => g.available),
    '需要已安装的 RD-Agent 与本机 CUDA',
  )
  const profile = async () => (await p.request.get('/api/assistant/settings')).json()
  expect((await profile()).source).toBe('none')
  const requests: { path: string; auth: string; model: string; prompt: Record<string, unknown> }[] = []
  const token = 'rd-only-local-test-key'
  let release!: () => void
  const wait = new Promise<void>((resolve) => {
    release = resolve
  })
  const provider = createServer(async (req, res) => {
    let data = ''
    for await (const part of req) data += part
    const api = JSON.parse(data)
    const prompt = JSON.parse(api.messages[1].content)
    requests.push({ path: req.url!, auth: req.headers.authorization!, model: api.model, prompt })
    if (prompt.round === 1) await wait
    const formulas =
      prompt.round === 1
        ? ['-pct_change(close,3)', 'pct_change(close,10)', 'delay(close,-1)']
        : ['-pct_change(close,5)', '-pct_change(close,3)', 'close[0]']
    const content = JSON.stringify({
      hypothesis: '第' + prompt.round + '轮研究假设',
      factors: formulas.map((f, i) => ({
        name: '测试因子 ' + prompt.round + '.' + (i + 1),
        code: 'score = ' + f,
        reason: '验证跨期一致性',
      })),
    })
    res
      .writeHead(200, { 'Content-Type': 'application/json' })
      .end(JSON.stringify({ choices: [{ message: { content } }] }))
  })
  await new Promise<void>((resolve) => provider.listen(0, '127.0.0.1', resolve))
  const address = provider.address()
  if (!address || typeof address === 'string') throw Error('No local test endpoint')
  const endpoint = 'http://127.0.0.1:' + address.port + '/v1'
  let record: Notebook | undefined
  const post = (path: string, data: object) =>
    p.request.post('/api/' + path, { headers: { 'X-Studio': '1' }, data })
  try {
    const box = await mining(p)
    await expect(button(p, '开始研究')).toBeDisabled()
    await box.locator('.research-plan').getByRole('button', { name: 'API 设置' }).click()
    await p.getByLabel('服务地址', { exact: true }).fill(endpoint)
    await p.getByLabel('API 密钥', { exact: true }).fill(token)
    await p.getByLabel('模型 ID', { exact: true }).fill('studio-research-test')
    await button(p, '保存并使用').click()
    await expect(box.getByText('studio-research-test', { exact: true })).toBeVisible()
    await expect(box.locator('.research-plan').getByRole('combobox', { name: '数据集' })).toContainText(
      '模拟市场',
    )
    await box.getByRole('textbox', { name: '研究目标' }).fill('测试量价反转')
    const rounds = box.getByRole('spinbutton', { name: '迭代轮数' })
    await rounds.fill('2')
    await rounds.press('Tab')
    await expect(box.getByText('最多 2 次 API 调用 · 6 个候选')).toBeVisible()
    expect(requests).toHaveLength(0)
    await button(p, '开始研究').click()
    await expect(box.getByRole('progressbar', { name: '研究进度' })).toBeVisible()
    await expect.poll(() => requests.length, { timeout: 45000 }).toBe(1)
    await p.reload()
    await button(p, 'AI 助手').click()
    await expect(box.locator('.assistant-modes')).toHaveCount(0)
    await expect(box.getByRole('button', { name: '取消研究' })).toBeVisible()
    release()
    await expect(box.locator('.tool-card')).toContainText('因子挖掘完成', { timeout: 65000 })
    await expect(box.locator('.tool-metrics dd')).toHaveCount(3)
    await button(p, '查看研究过程与全部候选').click()
    await expect(box.locator('.mining-factor')).toHaveCount(2)
    await audit(p)
    expect(requests).toHaveLength(2)
    expect(requests[0]).toMatchObject({
      path: '/v1/chat/completions',
      auth: 'Bearer ' + token,
      model: 'studio-research-test',
      prompt: { round: 1, goal: '测试量价反转', previous: null },
    })
    expect(requests[1].prompt.previous).toHaveLength(3)
    const download = p.waitForEvent('download')
    await button(p, '导出研究记录').click()
    const text = await readFile(await (await download).path(), 'utf8')
    record = JSON.parse(text) as Notebook
    expect(text).not.toContain(token)
    expect(text).not.toContain(endpoint)
    expect(record.spec.settings.lag).toBe(1)
    expect(JSON.stringify(requests)).not.toContain(record.spec.windows[2].start)
    await choose(p, '研究结果', /第 2 轮/)
    await expect(box.getByText('第2轮研究假设')).toBeVisible()
    await expect(box.getByText('与已研究的因子公式重复')).toBeVisible()
    await choose(p, '研究结果', /入围因子/)
    const report = p.waitForResponse((r) => r.url().includes('/api/runs/') && r.request().method() === 'GET')
    await box.getByRole('button', { name: '查看回测报告' }).first().click()
    const saved = await (await report).json()
    expect(saved.config.start).toBe(record.spec.windows[2].start)
    expect(saved.extraResults).toHaveLength(2)
    expect(saved.mining.studyId).toBe(record.id)
    await expect(box).toHaveCount(0)
    await button(p, 'AI 助手').click()
    await box.getByRole('button', { name: '创建策略副本' }).first().click()
    await expect(box).toHaveCount(0)
    await button(p, 'AI 助手').click()
    const second = record.steps.flatMap((s) => s.rows).find((row) => row.id === record?.shortlist[1])!
    await ask(p, '第二名的留出期表现怎么样？')
    const explanation = box.locator('.exchange').last()
    await expect(explanation.locator('.answer')).toContainText(second.name)
    await expect(explanation.locator('.answer')).toContainText('同期等权基准')
    await expect(explanation.locator('.tool-card')).toContainText(second.name)
    await expect(explanation.locator('.tool-card')).toContainText('#2')
    await expect(explanation.locator('.answer')).toContainText('研究期排名 #2')
    await ask(p, '第一个研究期呢？')
    await expect(explanation.locator('.answer')).toContainText('研究期排名 #2，研究期 1')
    await expect(explanation.locator('.tool-card')).toContainText(record.spec.windows[0].start)
    await expect(explanation.locator('.tool-metrics')).toHaveCount(0)
    await p.reload()
    await button(p, 'AI 助手').click()
    await expect(explanation.locator('.tool-card')).toContainText(second.name)
    await expect(explanation.locator('.tool-card')).toContainText('研究期 1')
    await ask(p, '继续优化它')
    await button(p, '参考策略将一并发送给模型').click()
    await expect(box.locator('.research-plan pre')).toHaveText(second.code)
    await ask(p, '改用第一名，最大回撤限制 15%')
    await button(p, '参考策略将一并发送给模型').click()
    const first = record.steps.flatMap((s) => s.rows).find((row) => row.id === record?.shortlist[0])
    await expect(box.locator('.research-plan pre')).toHaveText(first!.code)
    await expect(box.locator('.research-plan')).toContainText('最大回撤上限 15.00%')
    await button(p, '继续优化').first().click()
    await expect(box.locator('.research-plan')).toContainText('参考策略将一并发送给模型')
    await button(p, '参考策略将一并发送给模型').click()
    await expect(box.locator('.research-plan pre')).toHaveText(first!.code)
    await expect(box.locator('.research-plan')).not.toContainText(String(first?.test?.sharpe))
    expect(requests).toHaveLength(2)
    await button(p, '查看研究过程与全部候选').click()
    await button(p, '删除研究记录').click()
    await button(p, '确认删除').click()
    await expect(box.getByText(/研究记录已删除/)).toBeVisible()
    expect((await p.request.get('/api/runs/' + saved.id)).ok()).toBeTruthy()
  } finally {
    release()
    const saved = await profile()
    if (saved.baseUrl === endpoint) await post('assistant/settings/reset', { version: saved.version })
    if (record)
      for (const row of record.steps.flatMap((s) => s.rows))
        if (row.runId) await post('runs/remove', { id: row.runId })
    provider.closeAllConnections()
    provider.close()
  }
})

test('聊天直接回测，切换聊天不中断，记录不携带执行配置', async ({ page: p }) => {
  const devices = await (await p.request.get('/api/devices')).json()
  test.skip(!devices.cards.some((g: { available: boolean }) => g.available), '需本机 CUDA')
  await p.goto('/')
  await button(p, 'AI 助手').click()
  const box = p.locator('.assistant')
  await ask(p, '如何回测当前策略？')
  await expect(box.locator('.answer')).toContainText('直接说')
  await expect(box.locator('.tool-card')).toHaveCount(0)
  await ask(p, '回测模拟市场 20 日动量策略')
  const card = box.locator('.tool-card')
  await expect(card).toContainText('window = 20')
  const run = p.waitForResponse((r) => r.url().endsWith('/api/jobs') && r.request().method() === 'POST')
  await card.getByRole('button', { name: '运行回测' }).click()
  const job = await (await run).json()
  try {
    expect(job.id).toMatch(/^[a-f0-9]{32}$/)
    await button(p, '新建聊天').click()
    await expect(box.locator('.exchange')).toHaveCount(0)
    await ask(p, '有哪些可用数据集？')
    await expect(card).toContainText('模拟市场')
    await expect(box.locator('.tool-metrics')).toHaveCount(0)
    await button(p, '聊天记录').click()
    await box.locator('.history-open').filter({ hasText: '如何回测当前策略' }).first().click()
    await expect(card.locator('.tool-metrics dd')).toHaveCount(3, { timeout: 45000 })
    await p.reload()
    await button(p, 'AI 助手').click()
    await expect(card.locator('.tool-metrics dd')).toHaveCount(3)
    const stored = await p.evaluate(
      () =>
        new Promise<string>((ok, err) => {
          const req = indexedDB.open('sdv-assistant')
          req.onerror = () => err(req.error)
          req.onsuccess = () => {
            const rows = req.result.transaction('chats').objectStore('chats').getAll()
            rows.onsuccess = () => {
              ok(JSON.stringify(rows.result))
              req.result.close()
            }
          }
        }),
    )
    expect(stored).toContain(job.id)
    expect(stored).not.toMatch(/"config"|"tool"|"confirmHost"|"version"/)
    await ask(p, '继续优化这个策略，最大回撤控制在 15%')
    await expect(box.locator('.research-plan')).toContainText('最大回撤上限 15.00%')
    await expect(box.locator('.research-plan')).toContainText('参考策略将一并发送给模型')
  } finally {
    if (job.id)
      await p.request.post('/api/runs/remove', { headers: { 'X-Studio': '1' }, data: { id: job.id } })
  }
})

test('用追问修改计划，旧计划失效，历史记录可以重新打开', async ({ page: p }) => {
  const sent: string[] = []
  p.on('request', (request) => {
    if (request.method() === 'POST') sent.push(new URL(request.url()).pathname)
  })
  await p.goto('/')
  await button(p, 'AI 助手').click()
  const box = p.locator('.assistant')
  await ask(p, '请用模拟市场研究一个低换手反转策略，按夏普选出2个')
  await expect(box.locator('.research-plan')).toContainText('模拟市场')
  await ask(p, '改成两轮，每轮四个，最大回撤降到12%')
  await expect(box.locator('.research-plan')).toHaveCount(1)
  await expect(box.getByText('上下文已更改，请重新提问')).toBeVisible()
  const plan = box.locator('.research-plan')
  await expect(plan).toContainText('2 轮，每轮 4 个候选，保留 2 个')
  await expect(plan).toContainText('夏普比率')
  await expect(plan).toContainText('最大回撤上限 12.00%')
  await expect(plan).toContainText('模拟市场')
  await button(p, '调整研究计划').click()
  await expect(plan.getByRole('textbox', { name: '研究目标' })).toHaveValue(/低换手反转策略/)
  await button(p, '聊天记录').click()
  await button(p, '查看研究记录').click()
  await expect(box.getByText('暂无研究记录')).toBeVisible()
  expect(sent.filter((s) => s === '/api/mining' || s === '/api/jobs')).toEqual([])
})

test('执行时校验真实输入，点确认前不调用，聊天取消绑定原任务', async ({ page: p }) => {
  const job = {
    kind: 'mining',
    id: 'a'.repeat(32),
    revision: 0,
    name: 'RD-Agent',
    state: 'running',
    calls: 0,
    total: 7,
    done: 0,
    message: '正在启动 RD-Agent',
  }
  const starts: Record<string, unknown>[] = []
  const cancels: Record<string, unknown>[] = []
  await p.route('**/api/bootstrap', async (r) => {
    const data = await (await r.fetch()).json()
    Object.assign(data.ai, {
      model: 'test',
      baseUrl: 'http://127.0.0.1:49159/v1',
      version: 'test',
      error: '',
    })
    return r.fulfill({ json: { ...data, history: [], job: null } })
  })
  await p.route('**/api/devices', (r) =>
    r.fulfill({ json: { cards: [{ name: 'GPU', available: true, uuid: 'local', index: 0 }], error: null } }),
  )
  await p.route('**/api/mining/runtime', (r) =>
    r.fulfill({ json: { ready: true, version: '1.0', installing: false, failed: false } }),
  )
  await p.route('**/api/mining', (r) => {
    starts.push(r.request().postDataJSON())
    return r.fulfill({ json: job })
  })
  await p.route('**/api/jobs/' + job.id, (r) => r.fulfill({ json: job }))
  await p.route('**/api/jobs/cancel', (r) => {
    cancels.push(r.request().postDataJSON())
    job.state = 'cancelled'
    return r.fulfill({ json: job })
  })
  await p.route('**/api/mining/' + job.id, (r) =>
    r.fulfill({ status: 404, json: { error: '未找到所请求的资源或数据集' } }),
  )
  const box = await mining(p)
  const rounds = box.getByRole('spinbutton', { name: '迭代轮数' })
  await rounds.fill('21')
  await button(p, '开始研究').click()
  await expect(rounds).toBeFocused()
  await expect(rounds).toHaveAttribute('aria-invalid', 'true')
  expect(starts).toHaveLength(0)
  await rounds.fill('2')
  await rounds.press('Tab')
  await box.getByRole('checkbox', { name: '限制最大回撤' }).click()
  const cap = box.getByRole('spinbutton', { name: '最大回撤上限（%）' })
  await cap.fill('12.5')
  await cap.press('Tab')
  await expect(box.locator('.plan-summary')).toContainText('12.50%')
  await button(p, '开始研究').click()
  await expect(box.getByRole('progressbar')).toBeVisible()
  expect(starts).toHaveLength(1)
  expect(starts[0]).toMatchObject({
    rounds: 2,
    batch: 3,
    maxDrawdown: 0.125,
    dataset: 'demo',
    version: 'test',
  })
  expect(starts[0]).not.toHaveProperty('devices')
  await ask(p, '取消研究')
  await expect(box.locator('.answer').last()).toHaveText('请确认要停止的任务。')
  expect(cancels).toHaveLength(0)
  await box.locator('.exchange').last().getByRole('button', { name: '取消研究' }).click()
  await expect(box.getByText('没有可取消的任务')).toBeVisible()
  expect(cancels).toEqual([{ id: job.id }])
})
