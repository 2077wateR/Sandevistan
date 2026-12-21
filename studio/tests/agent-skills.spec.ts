import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { createServer } from 'node:http'
import { choose } from './controls.ts'
import type { Notebook } from '../src/mining.ts'

const btn = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const input = (p: Page) => p.getByRole('textbox', { name: '向 AI 提问' })
const latest = (p: Page) => p.locator('.assistant .exchange').last()
async function ask(p: Page, text: string) {
  const done = p.waitForResponse((r) => r.url().endsWith('/api/assistant') && r.request().method() === 'POST')
  await input(p).fill(text)
  await input(p).press('Enter')
  const response = await done
  expect(response.ok(), await response.text()).toBeTruthy()
  await expect(latest(p).locator('.answer')).toBeVisible()
  return response.json()
}
const post = (p: Page, path: string, data: object) =>
  p.request.post('/api/' + path, { headers: { 'X-Studio': '1' }, data })
const settings = async (p: Page) => (await p.request.get('/api/assistant/settings')).json()

test('问候和技能入口无需报告，点击技能只填入草稿，窄屏可键盘操作', async ({ page: p }) => {
  await p.setViewportSize({ width: 320, height: 720 })
  await p.goto('/')
  await btn(p, 'AI 助手').click()
  const result = await ask(p, '你好')
  expect(result.text).toContain('你好！')
  expect(result.target).toBeUndefined()
  await expect(latest(p)).not.toContainText('还没有可供分析的报告')
  await input(p).fill('已有想法')
  await btn(p, '/skills').press('Enter')
  await expect(btn(p, '/rd-agent')).toBeVisible()
  await expect(input(p)).toHaveValue('已有想法')
  await btn(p, '/rd-agent').click()
  await p.keyboard.press('Escape')
  await expect(input(p)).toHaveValue('已有想法')
  await input(p).fill('')
  await btn(p, '/rd-agent').press('Enter')
  await expect(input(p)).toBeFocused()
  await expect(input(p)).toHaveValue(/^\/rd-agent 研究/)
  await expect(p.locator('.research-plan')).toHaveCount(0)
  await expect(p.locator('.exchange')).toHaveCount(2)
  await expect(btn(p, '/workspace')).toBeVisible()
  await expect(btn(p, '/backtest')).toBeVisible()
  const audit = await new AxeBuilder({ page: p })
    .include('.assistant')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
    .analyze()
  expect(audit.violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([])
  const fits = await p
    .locator('.assistant,.tool-card,.assistant .composer,.assistant .chat-context')
    .evaluateAll((els) => els.every((el) => el.scrollWidth <= el.clientWidth + 1))
  expect(fits).toBe(true)
  await p.reload()
  await btn(p, 'AI 助手').click()
  await btn(p, '/workspace').click()
  await expect(input(p)).toHaveValue('/workspace 查看当前策略')
  await btn(p, '发送').click()
  await expect(latest(p).locator('.answer')).toContainText('工作台当前的策略')
  await ask(p, '前面只是讨论，先别回测')
  await expect(latest(p).locator('.answer')).toContainText('先不启动任务')
  await expect(latest(p).locator('.tool-card')).toHaveCount(0)
})

test('技能计划异步展开时持续跟随底部，用户上翻后保留阅读位置', async ({ page: p }) => {
  await p.setViewportSize({ width: 1360, height: 940 })
  await p.goto('/')
  await btn(p, 'AI 助手').click()
  await ask(p, '你好')
  await btn(p, '/skills').click()
  await btn(p, '/rd-agent').click()
  const log = p.getByRole('log', { name: '助手对话' })
  const gap = () => log.evaluate((el) => el.scrollHeight - el.scrollTop - el.clientHeight)
  await ask(p, '/rd-agent 研究模拟市场近两年的短期反转策略，做一轮，每轮两个，保留一个')
  await expect(btn(p, '开始研究')).toBeVisible()
  await expect.poll(gap).toBeLessThan(2)
  await log.evaluate((el) => el.scrollTo(0, 0))
  await expect(btn(p, '回到最新消息')).toBeVisible()
  await p.setViewportSize({ width: 1040, height: 720 })
  await expect.poll(() => log.evaluate((el) => el.scrollTop)).toBe(0)
  await btn(p, '回到最新消息').click()
  await expect.poll(gap).toBeLessThan(2)
})

type Message = { role: string; content: string; tool_call_id?: string }
type Payload = { model: string; messages: Message[]; tools?: { function: { name: string } }[] }
const name = 'local-harness-test'
const token = 'sdv-harness-mock-secret'
const hypothesis = '在模拟市场研究 5 日反转，按 Rank IC 排名'
const idea = '先聊聊模拟市场的短期反转信号，先不回测。'
const reply = '可以先试 5 日反转，再检查交易成本。'
const follow = '按刚才的思路来，做一轮，每轮两个，保留一个'
function tool(id: string, fn: string, args: object) {
  return {
    content: null,
    tool_calls: [{ type: 'function', id, function: { name: fn, arguments: JSON.stringify(args) } }],
  }
}
function model(payload: Payload) {
  const last = payload.messages.at(-1)!
  const prompt = JSON.parse(last.content)
  if (prompt.round)
    return {
      content: JSON.stringify({
        hypothesis: '短期收益反转',
        factors: [
          { name: '五日反转', code: 'score = -pct_change(close, 5)', reason: '验证近期反转' },
          { name: '七日反转', code: 'score = -pct_change(close, 7)', reason: '对照更长窗口' },
        ],
      }),
    }
  if (last.role === 'tool' && last.tool_call_id === 'rules') {
    return tool('plan', 'run_research', { goal: hypothesis, fromTurn: 2, objective: 'rank_ic_mean' })
  }
  if (last.role === 'tool' && last.tool_call_id === 'draft')
    return { content: '已查看当前公式，包含成交量。' }
  if (prompt.question === '你好') return { content: '你好，今天想研究什么？' }
  if (prompt.question === idea) return { content: reply }
  if (prompt.question === follow) return tool('rules', 'read_skill', { name: 'rd-agent' })
  if (prompt.question === '解释编辑器里的公式') return tool('draft', 'inspect_workbench', {})
  return { content: '可以继续聊。' }
}

async function withModel(p: Page, run: (calls: Payload[], endpoint: string) => Promise<void>) {
  const initial = await settings(p)
  expect(initial.source).toBe('none')
  const calls: Payload[] = []
  const provider = createServer(async (req, res) => {
    if (req.url !== '/v1/chat/completions' || req.headers.authorization !== 'Bearer ' + token) {
      res.writeHead(401).end()
      return
    }
    let body = ''
    for await (const part of req) body += part
    const payload = JSON.parse(body) as Payload
    calls.push(payload)
    res
      .writeHead(200, { 'Content-Type': 'application/json' })
      .end(JSON.stringify({ choices: [{ message: model(payload) }] }))
  })
  await new Promise<void>((ok) => provider.listen(0, '127.0.0.1', ok))
  const addr = provider.address()
  if (!addr || typeof addr === 'string') throw Error('No test port')
  const baseUrl = 'http://127.0.0.1:' + addr.port + '/v1'
  try {
    const saved = await post(p, 'assistant/settings', {
      version: initial.version,
      baseUrl,
      model: name,
      key: token,
    })
    expect(saved.ok()).toBe(true)
    await p.goto('/')
    await btn(p, 'AI 助手').click()
    await choose(p, 'AI 模型', /^API ·/)
    await run(calls, baseUrl)
    expect(JSON.stringify(calls)).not.toContain(token)
  } finally {
    const active = await settings(p)
    if (active.baseUrl === baseUrl) await post(p, 'assistant/settings/reset', { version: active.version })
    provider.closeAllConnections()
    provider.close()
  }
}

test('普通对话跨刷新衔接，按需读取工作台，新聊天、本机消息和其他配置保持隔离', async ({ page: p }) => {
  await withModel(p, async (calls, baseUrl) => {
    const greeting = await ask(p, '你好')
    expect(greeting).toMatchObject({
      text: '你好，今天想研究什么？',
      trace: { historyTurns: 0, modelCalls: 1 },
    })
    expect(calls[0].tools).toBeUndefined()
    expect(calls[0].messages).toHaveLength(2)
    await p.reload()
    await btn(p, 'AI 助手').click()
    await expect(p.getByLabel('AI 模型', { exact: true })).toContainText('API · ' + name)
    const explained = await ask(p, '解释编辑器里的公式')
    expect(explained.trace).toMatchObject({ inspected: true, historyTurns: 1, modelCalls: 2 })
    expect(calls[1].messages[2]).toEqual({ role: 'assistant', content: greeting.text })
    expect(JSON.stringify(calls[1])).not.toContain('rolling_mean(volume')
    expect(JSON.parse(calls[2].messages.at(-1)!.content).strategy.code).toContain('rolling_mean(volume')
    await latest(p)
      .getByRole('button', { name: /思考过程/ })
      .click()
    await latest(p)
      .getByRole('button', { name: /模型请求/ })
      .click()
    await expect(latest(p)).toContainText('已查看工作台')
    await btn(p, '新建聊天').click()
    expect((await ask(p, '今天聊什么')).trace.historyTurns).toBe(0)
    await choose(p, 'AI 模型', /本地.*模型/)
    await ask(p, '谢谢')
    await choose(p, 'AI 模型', /^API ·/)
    expect((await ask(p, '请接着说')).trace.historyTurns).toBe(0)
    for (let i = 0; i < 7; i++) await ask(p, '第' + i + '个自然问题')
    expect(calls.at(-1)!.messages).toHaveLength(14)
    expect(JSON.parse(calls.at(-1)!.messages[1].content)).toEqual({ question: '第0个自然问题' })
    const current = await settings(p)
    expect(
      (
        await post(p, 'assistant/settings', { version: current.version, baseUrl, model: name, key: token })
      ).ok(),
    ).toBe(true)
    await p.reload()
    await btn(p, 'AI 助手').click()
    await expect(p.getByLabel('AI 模型', { exact: true })).toContainText(/本地.*模型/)
    await choose(p, 'AI 模型', /^API ·/)
    const fresh = await ask(p, '换个主题')
    expect(fresh.trace.historyTurns).toBe(0)
    expect(calls.at(-1)!.messages).toHaveLength(2)
  })
})

test('讨论想法后由模型读取技能并提议研究，用户确认后才进入真实 RD-Agent 与 GPU 回测', async ({ page: p }) => {
  const plugin = await (await p.request.get('/api/mining')).json()
  const hw = await (await p.request.get('/api/devices')).json()
  const available = plugin.runtime.ready && hw.cards.some((card: { available: boolean }) => card.available)
  const writes: string[] = []
  p.on('request', (r) => {
    if (r.method() === 'POST' && /\/api\/(mining|jobs)$/.test(r.url())) writes.push(r.url())
  })
  await withModel(p, async (calls) => {
    await ask(p, '你好')
    expect((await ask(p, idea)).text).toBe(reply)
    await expect(p.locator('.tool-card')).toHaveCount(0)
    const plan = await ask(p, follow)
    expect(plan.trace).toMatchObject({ skill: 'rd-agent', modelCalls: 2, historyTurns: 2 })
    expect(plan.tool.draft).toMatchObject({
      goal: hypothesis,
      rounds: 1,
      batch: 2,
      keep: 1,
      settings: { dataset: 'demo' },
    })
    expect(calls).toHaveLength(4)
    const read = calls[3].messages.at(-1)!
    expect(read).toMatchObject({ role: 'tool', tool_call_id: 'rules' })
    expect(JSON.parse(read.content).instructions).toContain('holdout')
    expect(calls[2].messages[4]).toEqual({ role: 'assistant', content: reply })
    const card = p.locator('.research-plan')
    await expect(card.locator('.research-goal')).toHaveText(hypothesis)
    await expect(card.getByText('回测按以下设置执行', { exact: true })).toBeVisible()
    await expect(card).toContainText('最多 1 次 API 调用')
    expect(writes).toEqual([])
    if (!available) return
    const started = p.waitForResponse(
      (r) => r.url().endsWith('/api/mining') && r.request().method() === 'POST',
    )
    await btn(p, '开始研究').click()
    const job = await (await started).json()
    expect(job.id).toMatch(/^[a-f0-9]{32}$/)
    try {
      await expect(latest(p).locator('.tool-card')).toContainText('因子挖掘完成', { timeout: 60000 })
      expect(writes).toHaveLength(1)
      expect(calls).toHaveLength(5)
      const task = JSON.parse(calls[4].messages[1].content)
      expect(task).toMatchObject({ goal: hypothesis, round: 1, count: 2 })
      expect(JSON.stringify(task)).not.toContain(idea)
      const record = (await (await p.request.get('/api/mining/' + job.id)).json()) as Notebook
      expect(record.spec.engine).toBe('rdagent')
      expect(record.shortlist).toHaveLength(1)
      expect(record.steps.flatMap((s) => s.rows).filter((r) => r.runId)).toHaveLength(1)
      await ask(p, '第一名的留出期表现怎么样？')
      await expect(latest(p).locator('.answer')).toContainText('研究期排名 #1')
      expect(calls).toHaveLength(5)
    } finally {
      const saved = (await (await p.request.get('/api/mining/' + job.id)).json()) as Notebook
      if (saved.state !== 'running') {
        await post(p, 'mining/remove', { id: job.id })
        for (const row of saved.steps.flatMap((s) => s.rows))
          if (row.runId) await post(p, 'runs/remove', { id: row.runId })
      }
    }
  })
})
