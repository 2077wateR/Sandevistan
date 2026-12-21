import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const input = (p: Page) => p.getByRole('textbox', { name: '向 AI 提问' })
const log = (p: Page) => p.getByRole('log', { name: '助手对话' })
const history = (p: Page) => p.getByRole('region', { name: '聊天记录' })
const question = (p: Page, name: string) => history(p).locator('li').filter({ hasText: name })

async function open(p: Page) {
  await p.goto('/')
  await button(p, 'AI 助手').click()
  await expect(input(p)).toBeFocused()
}

async function send(p: Page, text: string) {
  await input(p).fill(text)
  await input(p).press('Enter')
}

function gate() {
  let release!: () => void
  const wait = new Promise<void>((resolve) => {
    release = resolve
  })
  return { wait, release }
}

test('思考过程显示实际步骤和用时，支持键盘展开、复制回复和代码、编辑问题', async ({ page: p }) => {
  await p.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: async (value: string) => {
          document.documentElement.dataset.copied = value
        },
      },
    })
  })
  const code = Array.from({ length: 15 }, (_, index) => '# ' + index).join('\n') + '\nscore = close'
  const reply = '检查完成。'
  const ready = gate()
  await p.route('**/api/assistant', async (route) => {
    await ready.wait
    await route.fulfill({
      json: { text: reply, patch: { code }, trace: { contextMs: 3, answerMs: 52, validationMs: 8 } },
    })
  })
  await open(p)
  const request = p.waitForRequest('**/api/assistant')
  await send(p, '请检查策略')
  expect((await request).postDataJSON().includeTrace).toBe(true)
  const trace = log(p).locator('[data-prism-fragment="thought-for-4s"]')
  await expect(trace).toHaveAttribute('aria-expanded', 'true')
  await expect(log(p).getByText('正在分析…')).toBeVisible()
  await expect(button(p, '停止等待')).toBeEnabled()
  await expect(button(p, 'API 设置')).toBeDisabled()
  await expect(log(p).locator('[data-prism-id="PUI-5235"]')).toHaveCount(2)
  ready.release()
  await expect(log(p).locator('.answer')).toHaveText(reply)
  await expect(trace).toHaveAttribute('aria-expanded', 'false')
  await trace.press('Enter')
  await expect(log(p).locator('[data-prism-id="PUI-5235"]')).toHaveCount(3)
  const check = log(p).getByRole('button', { name: /校验修改建议/ })
  await expect(check).toContainText('8毫秒')
  await check.press('Space')
  await expect(log(p).getByText(/已校验 1 项修改/)).toBeVisible()
  await trace.press('Space')
  await expect(check).toBeHidden()
  await button(p, '复制回复').click()
  await expect(p.locator('html')).toHaveAttribute('data-copied', reply)
  await button(p, '展开全部 16 行').click()
  await expect(button(p, '收起代码')).toBeVisible()
  await button(p, '复制代码').click()
  await expect(p.locator('html')).toHaveAttribute('data-copied', code)
  await button(p, '重新编辑问题').click()
  await expect(input(p)).toBeFocused()
  await expect(input(p)).toHaveValue('请检查策略')
})

test('有草稿时重新编辑需要明确确认，宽抽屉的历史栏可以单独收起', async ({ page: p }) => {
  await p.route('**/api/assistant', (r) => r.fulfill({ json: { text: '示例回复' } }))
  await open(p)
  await send(p, '原问题')
  await expect(log(p).locator('.answer')).toBeVisible()
  await input(p).fill('保留的草稿')
  const edit = button(p, '重新编辑问题')
  await edit.click()
  await expect(button(p, '保留草稿')).toBeFocused()
  const confirm = p.getByRole('dialog', { name: '替换当前草稿' })
  await p.mouse.click(10, 10)
  await p.keyboard.press('Escape')
  await expect(confirm).toBeVisible()
  await confirm.getByRole('button', { name: '关闭', exact: true }).click()
  await expect(confirm).toBeHidden()
  await expect(input(p)).toHaveValue('保留的草稿')
  await edit.click()
  await button(p, '替换当前草稿').click()
  await expect(input(p)).toHaveValue('原问题')
  await expect(input(p)).toBeFocused()
  const handle = p.getByRole('separator', { name: 'AI 助手宽度' })
  await handle.press('Home')
  await button(p, '聊天记录').click()
  await expect(history(p)).toBeVisible()
  await expect(input(p)).toBeVisible()
  await button(p, '收起记录').click()
  await expect(history(p)).toBeHidden()
  await p.setViewportSize({ width: 430, height: 800 })
  await expect(handle).toHaveAttribute('aria-valuenow', '429')
  expect((await handle.boundingBox())!.width).toBeGreaterThanOrEqual(24)
  await handle.press('ArrowRight')
  await expect(handle).toHaveAttribute('aria-valuenow', '413')
  await button(p, '聊天记录').click()
  await button(p, '返回对话').click()
  await expect(input(p)).toHaveValue('原问题')
})

test('检查中的步骤收到回复后保留焦点，剪贴板被拒绝时可在弹窗内复制', async ({ page: p }) => {
  await p.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: async () => {
          throw new DOMException('denied', 'NotAllowedError')
        },
      },
    })
    document.execCommand = (cmd) => {
      const field = document.activeElement
      if (cmd !== 'copy' || !(field instanceof HTMLTextAreaElement) || !field.closest('dialog[open]'))
        return false
      document.documentElement.dataset.copied = field.value.slice(field.selectionStart, field.selectionEnd)
      return true
    }
  })
  const ready = gate()
  await p.route('**/api/assistant', async (route) => {
    await ready.wait
    await route.fulfill({ json: { text: '分析完成', trace: { contextMs: 2, answerMs: 60 } } })
  })
  await open(p)
  await send(p, '分析一下')
  const step = log(p).getByRole('button', { name: /本机分析/ })
  await step.press('Enter')
  await expect(log(p).getByText(/正在等待回复/)).toBeVisible()
  ready.release()
  await expect(log(p).getByText(/已生成回复/)).toBeVisible()
  await expect(step).toBeFocused()
  await button(p, '复制回复').press('Enter')
  await expect(p.locator('html')).toHaveAttribute('data-copied', '分析完成')
  await expect(button(p, '复制回复')).toBeFocused()
})

test('新建聊天、搜索消息、重命名、刷新和确认删除，只恢复可查看的历史建议', async ({ page: p }) => {
  const calls: Record<string, unknown>[] = []
  await p.route('**/api/assistant', async (route) => {
    const data = route.request().postDataJSON()
    calls.push(data)
    await route.fulfill({
      json:
        data.text === '检查仓位'
          ? { text: '调整为十只股票', patch: { topK: 10 }, internal: 'discard-me' }
          : { text: '只解释当前策略' },
    })
  })
  await open(p)
  await expect(p.locator('[data-prism-id="PUI-5217"] .new-chat')).toBeVisible()
  await send(p, '检查仓位')
  await expect(button(p, '应用修改')).toBeEnabled()
  await expect(log(p).locator('.patch-value')).toContainText('→')
  await expect(log(p).locator('.patch-value strong')).toHaveText('10')
  await input(p).fill('草稿一')
  await button(p, '新建聊天').click()
  await expect(input(p)).toBeFocused()
  await expect(input(p)).toHaveValue('')
  await expect(log(p).locator('.exchange')).toHaveCount(0)
  await expect(button(p, '检查仓位')).toBeVisible()
  await send(p, '第二个话题')
  await expect(log(p).locator('.answer')).toHaveText('只解释当前策略')
  expect(JSON.stringify(calls[1])).not.toContain('检查仓位')
  await button(p, '聊天记录').click()
  const search = p.getByRole('searchbox', { name: '搜索聊天' })
  await expect(search).toBeFocused()
  await expect(history(p).locator('li')).toHaveCount(2)
  await search.fill('找不到的词')
  await expect(history(p).getByText('没有匹配的聊天')).toBeVisible()
  await button(p, '清空搜索').click()
  await expect(search).toBeFocused()
  await search.fill('十只')
  await expect(history(p).locator('li')).toHaveCount(1)
  await button(p, '重命名聊天').click()
  const title = p.getByRole('textbox', { name: '聊天标题' })
  await expect(title).toBeFocused()
  await title.fill('  ')
  await expect(button(p, '保存')).toBeDisabled()
  await title.fill('仓位复盘')
  await title.press('Enter')
  await question(p, '仓位复盘').locator('.history-open').click()
  await expect(input(p)).toHaveValue('草稿一')
  await expect(log(p).locator('.answer')).toHaveText('调整为十只股票')
  await expect(button(p, '应用修改')).toBeEnabled()
  const saved = await p.evaluate(
    async () =>
      new Promise<string>((resolve, reject) => {
        const req = indexedDB.open('sdv-assistant')
        req.onerror = () => reject(req.error)
        req.onsuccess = () => {
          const read = req.result.transaction('chats').objectStore('chats').getAll()
          read.onsuccess = () => {
            req.result.close()
            resolve(JSON.stringify(read.result))
          }
        }
      }),
  )
  expect(saved).toContain('仓位复盘')
  expect(saved).not.toContain('草稿一')
  expect(saved).not.toContain('"config"')
  expect(saved).not.toContain('discard-me')
  await open(p)
  await expect(log(p).locator('.answer')).toHaveText('调整为十只股票')
  await expect(button(p, '应用修改')).toHaveCount(0)
  await expect(log(p).getByText(/已保存的建议仅供查看/)).toBeVisible()
  await expect(log(p).locator('.patch-value')).not.toContainText('→')
  await button(p, '聊天记录').click()
  const row = question(p, '仓位复盘')
  await row.getByRole('button', { name: '删除聊天' }).click()
  const confirm = p.getByRole('dialog', { name: '删除聊天' })
  await expect(confirm).toContainText('仓位复盘')
  await confirm.getByRole('button', { name: '关闭', exact: true }).click()
  await expect(confirm).toHaveCount(0)
  await expect(row).toBeVisible()
  await row.getByRole('button', { name: '删除聊天' }).click()
  await button(p, '确认删除').click()
  await expect(row).toHaveCount(0)
  await expect(history(p).locator('li')).toHaveCount(1)
  await open(p)
  await button(p, '聊天记录').click()
  await expect(history(p).locator('li')).toHaveCount(1)
  await question(p, '第二个话题').locator('.history-open').click()
  await expect(log(p).locator('.answer')).toHaveText('只解释当前策略')
  expect(calls).toHaveLength(2)
})

test('新聊天可以独立发送，关闭抽屉不丢失异步回复或另一会话的草稿', async ({ page: p }) => {
  const first = gate()
  await p.route('**/api/assistant', async (route) => {
    const data = route.request().postDataJSON()
    if (data.text === '第一条请求') await first.wait
    await route.fulfill({ json: { text: '回复' + data.text } })
  })
  await open(p)
  await send(p, '第一条请求')
  await expect(button(p, '停止等待')).toBeVisible()
  await button(p, '新建聊天').click()
  await send(p, '第二条请求')
  await expect(log(p).locator('.answer')).toHaveText('回复第二条请求')
  await input(p).fill('继续提问的内容')
  await button(p, '聊天记录').click()
  await expect(question(p, '第一条请求').getByRole('button', { name: '删除聊天' })).toBeDisabled()
  await button(p, '聊天记录').click()
  await expect(input(p)).toBeFocused()
  await button(p, '关闭').click()
  await expect(log(p)).toHaveCount(0)
  const done = p.waitForResponse('**/api/assistant')
  first.release()
  await done
  await button(p, 'AI 助手').click()
  await expect(input(p)).toHaveValue('继续提问的内容')
  await expect(log(p).locator('.answer')).toHaveText('回复第二条请求')
  await button(p, '聊天记录').click()
  await question(p, '第一条请求').locator('.history-open').click()
  await expect(log(p).locator('.answer')).toHaveText('回复第一条请求')
  await expect(input(p)).toHaveValue('')
  await expect(log(p).locator('.exchange')).toHaveCount(1)
})

test('中止等待、请求报错、刷新时中断都不会让会话锁死', async ({ page: p }) => {
  const block = gate()
  await p.route('**/api/assistant', async (route) => {
    const q = route.request().postDataJSON().text
    if (q === '会失败') return route.fulfill({ status: 400, json: { error: '测试失败' } })
    if (q === '下一条') return route.fulfill({ json: { text: '新的回复' } })
    await block.wait
    await route.fulfill({ json: { text: '迟到的回复' } })
  })
  await open(p)
  await send(p, '取消等待')
  await button(p, '停止等待').click()
  await expect(log(p).getByText('已停止等待')).toBeVisible()
  await send(p, '会失败')
  await expect(log(p).locator('.error-text')).toHaveText('测试失败')
  await send(p, '刷新前')
  await expect(button(p, '停止等待')).toBeVisible()
  await open(p)
  await expect(log(p).getByText('上次请求已中断')).toBeVisible()
  block.release()
  await send(p, '下一条')
  await expect(log(p).locator('.answer')).toHaveText('新的回复')
  await expect(log(p).getByText('迟到的回复')).toHaveCount(0)
})

test('禁用持久化存储后可以在本页聊天、查找和切换', async ({ page: p }) => {
  await p.addInitScript(() =>
    Object.defineProperty(window, 'indexedDB', {
      get() {
        throw new DOMException('blocked', 'SecurityError')
      },
    }),
  )
  await p.route('**/api/assistant', (route) => route.fulfill({ json: { text: '本页内容' } }))
  await open(p)
  await expect(p.getByText(/无法访问聊天记录/)).toBeVisible()
  await send(p, '第一条')
  await expect(log(p).locator('.answer')).toHaveText('本页内容')
  await button(p, '新建聊天').click()
  await button(p, '第一条').click()
  await expect(log(p).locator('.answer')).toHaveText('本页内容')
})

test('损坏的本地预览不会阻止查看记录或继续提问', async ({ page: p }) => {
  await p.route('**/api/assistant', (r) => r.fulfill({ json: { text: '新回答' } }))
  await open(p)
  await p.evaluate(
    () =>
      new Promise<void>((resolve, reject) => {
        const req = indexedDB.open('sdv-assistant', 1)
        req.onerror = () => reject(req.error)
        req.onsuccess = () => {
          const tx = req.result.transaction('chats', 'readwrite')
          tx.onabort = () => reject(tx.error)
          tx.oncomplete = () => {
            req.result.close()
            resolve()
          }
          const turn = { ask: '原问题', strategy: '策略', rangeIndex: 0, started: Date.now() }
          const record = {
            id: 'saved',
            updated: Date.now(),
            turns: [
              { ...turn, id: 'bad', reply: { text: '原回答', patch: { axes: [{}] } } },
              { ...turn, id: 'old', config: {}, reply: { text: '旧建议', target: 'run' } },
            ],
          }
          tx.objectStore('chats').put(record)
          tx.objectStore('chats').put({ ...record, id: 'bad-date', updated: 1e20 })
          sessionStorage.setItem('sdv-assistant-chat', record.id)
        }
      }),
  )
  await open(p)
  await expect(log(p).locator('.answer')).toHaveText(['原回答', '旧建议'])
  await expect(log(p).locator('.proposal-action, .patch')).toHaveCount(0)
  await button(p, '聊天记录').click()
  await expect(history(p).locator('li')).toHaveCount(1)
  await button(p, '返回对话').click()
  await send(p, '再问一个问题')
  await expect(log(p).locator('.answer').last()).toHaveText('新回答')
})

test('320 像素下可使用历史和思考过程，浅色模式支持键盘及减少动画', async ({ page: p }) => {
  await p.addInitScript(() => {
    localStorage.setItem('sdv-assistant-width', '320')
    localStorage.setItem('sdv-theme', 'light')
  })
  await p.emulateMedia({ reducedMotion: 'reduce', colorScheme: 'light' })
  await p.route('**/api/assistant', (route) =>
    route.fulfill({ json: { text: '解释策略'.repeat(50), trace: { contextMs: 5, answerMs: 14 } } }),
  )
  await open(p)
  await send(p, '这个长问题'.repeat(48))
  const dialog = p.locator('.assistant')
  await expect(dialog.locator('.answer')).toBeVisible()
  await dialog.getByRole('button', { name: /思考过程/ }).press('Enter')
  await dialog.getByRole('button', { name: /已准备策略上下文/ }).press('Enter')
  const audit = async () => {
    expect(
      await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight),
    ).toBe(true)
    const { violations } = await new AxeBuilder({ page: p })
      .include('dialog')
      .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
      .analyze()
    expect(violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
  }
  await audit()
  await button(p, '聊天记录').press('Enter')
  await expect(history(p).locator('li')).toHaveCount(1)
  await audit()
  await button(p, '重命名聊天').click()
  await p
    .getByRole('dialog', { name: '重命名聊天' })
    .getByRole('button', { name: '关闭', exact: true })
    .click()
  await expect(button(p, '重命名聊天')).toBeFocused()
  await button(p, '聊天记录').click()
  await expect(input(p)).toBeFocused()
})

test('宽窗口并排查看聊天列表和当前消息，左右拖动后自动切换为单栏', async ({ page: p }) => {
  await p.addInitScript(() => localStorage.setItem('sdv-assistant-width', '910'))
  await p.route('**/api/assistant', (r) =>
    r.fulfill({ json: { text: '回答 · ' + r.request().postDataJSON().text } }),
  )
  await open(p)
  await send(p, '第一个聊天')
  await expect(log(p).locator('.answer')).toHaveText('回答 · 第一个聊天')
  await button(p, '新建聊天').click()
  await send(p, '另一个聊天')
  await expect(log(p).locator('.answer')).toHaveText('回答 · 另一个聊天')
  await input(p).fill('切换时保留')
  await button(p, '聊天记录').click()
  await expect(log(p)).toBeVisible()
  await expect(history(p)).toBeVisible()
  await question(p, '第一个聊天').locator('.history-open').click()
  await expect(log(p).locator('.answer')).toHaveText('回答 · 第一个聊天')
  await expect(input(p)).toBeFocused()
  await expect(history(p)).toBeVisible()
  const handle = p.getByRole('separator', { name: 'AI 助手宽度' })
  const location = (await handle.boundingBox())!
  await p.mouse.move(location.x, 350)
  await p.mouse.down()
  await p.mouse.move(location.x + 450, 350, { steps: 8 })
  await p.mouse.up()
  await expect(log(p)).toBeHidden()
  await question(p, '另一个聊天').locator('.history-open').click()
  await expect(input(p)).toHaveValue('切换时保留')
  await expect(history(p)).toHaveCount(0)
})

test.describe('手机对话', () => {
  test.use({ viewport: { width: 390, height: 780 }, hasTouch: true })

  test('触屏新建聊天、切换草稿、查看代码和复制图标', async ({ page: p }) => {
    await p.route('**/api/assistant', (route) =>
      route.fulfill({ json: { text: '动量策略', patch: { code: 'score = close' }, new: true } }),
    )
    await open(p)
    const create = button(p, '新建聊天')
    await expect(create.getByText('新建聊天')).toBeVisible()
    await input(p).fill('还没发出的草稿')
    await create.tap()
    await expect(input(p)).toHaveValue('')
    await input(p).fill('生成动量策略')
    await button(p, '发送').tap()
    await expect(button(p, '复制代码').locator('svg')).toBeVisible()
    await button(p, '聊天记录').tap()
    await question(p, '还没发出的草稿').locator('.history-open').tap()
    await expect(input(p)).toHaveValue('还没发出的草稿')
  })
})
