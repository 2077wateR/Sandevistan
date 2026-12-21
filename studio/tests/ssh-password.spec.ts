import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import type { Bootstrap, NodeConfig } from '../src/model.ts'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
const remote = 'test@password-node.invalid'
const secret = '  only-in-test-密  '

test('密码登录仅在保存节点时提交密码，检测和回测仍需确认', async ({ page }) => {
  const probes: unknown[] = []
  const jobs: unknown[] = []
  const saves: Record<string, unknown>[] = []
  const gpu = {
    name: '测试 GPU',
    index: 1,
    uuid: '11111111-1111-1111-1111-111111111111',
    usePackage: true,
    available: true,
    capability: '8.6',
  }
  page.on('request', (request) => {
    if (request.url().endsWith('/api/nodes')) saves.push(request.postDataJSON())
  })
  // The profile store is real but neither remote action reaches SSH.
  await page.route('**/api/devices', (r) =>
    r.fulfill({ json: { cards: [{ ...gpu, usePackage: false, index: 0 }], cuda: '12.8', error: null } }),
  )
  await page.route('**/api/nodes/probe', (route) => {
    probes.push(route.request().postDataJSON())
    return route.fulfill({ json: [gpu] })
  })
  await page.route('**/api/jobs', (route) => {
    jobs.push(route.request().postDataJSON())
    return route.fulfill({ status: 400, json: { error: '测试已拦截任务' } })
  })
  await page.goto('/#devices')
  await button(page, '添加远程 GPU').click()
  await page.getByLabel('节点名称').fill('测试密码节点')
  await page.getByLabel('SSH 主机').fill(remote)
  await expect(page.getByRole('group', { name: '回测环境' })).toHaveCount(0)
  await expect(page.getByRole('radio', { name: /自动准备|已有项目/ })).toHaveCount(0)
  await expect(page.getByRole('radio', { name: 'Linux' })).toBeChecked()
  await expect(page.getByLabel('远端项目目录')).toHaveCount(0)
  const password = page.getByLabel('SSH 密码', { exact: true })
  const keyMode = page.getByRole('radio', { name: 'SSH 密钥' })
  await expect(keyMode).toBeChecked()
  await expect(password).toHaveCount(0)
  await keyMode.press('ArrowRight')
  await expect(page.getByRole('radio', { name: '密码登录' })).toBeChecked()
  const remember = page.getByRole('checkbox', { name: '在本机记住密码' })
  await expect(remember).toBeChecked()
  await remember.press('Space')
  await expect(remember).not.toBeChecked()
  await expect(page.getByRole('dialog')).toContainText('仅本次使用')
  await button(page, '保存节点').click()
  await expect(password).toBeFocused()
  expect(saves).toEqual([])
  await password.fill(secret)
  await expect(password).toHaveAttribute('type', 'password')
  await button(page, '显示密码').click()
  await expect(password).toHaveAttribute('type', 'text')
  await button(page, '隐藏密码').click()
  await expect(password).toHaveAttribute('type', 'password')
  await button(page, '保存节点').click()
  const item = page.locator('.remote-node').filter({ hasText: remote })
  await expect(item).toContainText('密码登录')
  expect(saves).toEqual([
    {
      name: '测试密码节点',
      host: remote,
      port: 22,
      root: '',
      autoPrepare: true,
      auth: 'password',
      rememberPassword: false,
      password: secret,
    },
  ])
  await page.reload()
  await expect(item).toBeVisible()
  const state: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const node = state.nodes.find((n) => n.host === remote)!
  const version = 'a'.repeat(64)
  await page.route('**/api/market-sync?dataset=*', (r) =>
    r.fulfill({
      json: {
        source: state.datasets.find((d) => d.id === state.defaults.dataset),
        copies: { [node.id]: { state: 'ready', version } },
        task: null,
      },
    }),
  )
  expect(node.hasPassword).toBe(true)
  expect(node).not.toHaveProperty('password')
  expect(JSON.stringify(state)).not.toContain(secret.trim())
  await button(page, '编辑节点').click()
  await expect(password).toHaveValue('')
  await expect(password).toHaveAttribute('placeholder', /留空/)
  await expect(remember).not.toBeChecked()
  await button(page, '保存节点').click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(saves[1]).not.toHaveProperty('password')
  expect(probes).toEqual([])
  await button(page, '检测显卡').click()
  await expect(page.getByRole('dialog')).toContainText(remote)
  await expect(page.getByRole('dialog')).toContainText('检测不会创建运行包')
  expect(probes).toEqual([])
  await button(page, '连接并检测').click()
  await expect(item.locator('.gpu-card')).toBeVisible()
  await expect(item.getByText('正在加载检测详情…')).toHaveCount(0)
  await expect(item.locator('.probe-notice')).toHaveCount(0)
  await page.getByRole('checkbox', { name: /本机.*GPU 0/ }).uncheck()
  await item.getByRole('checkbox').check()
  expect(probes).toEqual([{ id: node.id, confirmHost: remote, confirmPort: 22 }])
  await page.getByRole('link', { name: '策略工作台', exact: true }).click()
  await button(page, '运行回测').click()
  await expect(page.getByRole('dialog')).toContainText(remote)
  await expect(page.getByRole('dialog')).toContainText('~/.cache/sandevistan/studio')
  await expect(page.getByRole('dialog')).toContainText('读取远端副本')
  await expect(page.getByRole('dialog')).not.toContainText('远端同名数据集')
  await button(page, '取消').click()
  expect(jobs).toEqual([])
  await button(page, '运行回测').click()
  await button(page, '确认运行').click()
  await expect(page.getByText('测试已拦截任务')).toBeVisible()
  expect(jobs[0]).toMatchObject({
    node: node.id,
    confirmHost: remote,
    confirmPort: 22,
    uuid: gpu.uuid,
    confirmPackage: state.defaults.dataset,
    confirmReplica: version,
  })
  expect(JSON.stringify(jobs)).not.toContain(secret.trim())
  await page.getByRole('link', { name: '计算资源', exact: true }).click()
  await page.route('**/api/nodes/probe', (route) =>
    route.fulfill({ json: [{ ...gpu, probeWarning: 'NVML 不可用' }] }),
  )
  await button(page, '检测显卡').click()
  await button(page, '连接并检测').click()
  await expect(item.locator('.probe-notice')).toContainText('实时监控暂不可用')
  await expect(item.locator('.probe-notice')).toContainText('NVML 不可用')
  await expect(item).not.toContainText('检测未写入文件')
  await button(page, '编辑节点').click()
  await password.fill('replacement')
  await button(page, '保存节点').click()
  await expect(item.locator('.gpu-card')).toHaveCount(0)
  await button(page, '编辑节点').click()
  await password.fill('abandoned')
  await page.getByLabel('端口').fill('2222')
  await expect(password).toHaveValue('')
  await expect(password).toHaveAttribute('required', '')
  await expect(page.getByRole('dialog')).toContainText('重新填写密码')
  await button(page, '保存节点').click()
  await expect(password).toBeFocused()
  await button(page, '关闭').click()
  await expect(button(page, '编辑节点')).toBeFocused()
  await button(page, '编辑节点').click()
  await password.fill('discard')
  await keyMode.check()
  await expect(page.getByRole('dialog')).toContainText('清除此节点的密码')
  await button(page, '保存节点').click()
  await expect(item).toContainText('SSH 密钥')
  expect(saves.at(-1)).not.toHaveProperty('password')
  const browserData = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage]))
  expect(browserData).not.toContain(secret.trim())
  expect(browserData).not.toContain('replacement')
  await button(page, '移除节点').click()
  await button(page, '确认移除').click()
  await expect(item).toHaveCount(0)
})

for (const [scenario, root, autoPrepare] of [
  ['Linux 默认目录', '/opt/Sandevistan', true],
  ['Windows 项目路径', 'D:\\Quant Research\\Sandevistan', false],
] as const) {
  test(`编辑旧节点保留${scenario}及原运行方式`, async ({ page }) => {
    const node: NodeConfig = {
      id: 'legacy',
      host: 'test@old-node.invalid',
      name: '旧节点',
      root,
      port: 22,
      auth: 'key',
      hasPassword: false,
    }
    await page.route('**/api/bootstrap', async (route) => {
      const state = await (await route.fetch()).json()
      await route.fulfill({ json: { ...state, nodes: [node] } })
    })
    const saves: unknown[] = []
    await page.route('**/api/nodes', (route) => {
      const data = route.request().postDataJSON()
      saves.push(data)
      return route.fulfill({ json: [{ ...node, ...data }] })
    })
    await page.goto('/#devices')
    await button(page, '编辑节点').click()
    const dialog = page.getByRole('dialog')
    await expect(dialog.getByRole('radio', { name: /自动准备|已有项目/ })).toHaveCount(0)
    if (autoPrepare) {
      await expect(dialog.getByRole('radio', { name: 'Linux' })).toBeChecked()
      await expect(dialog.getByLabel('远端项目目录')).toHaveCount(0)
      await expect(dialog).toContainText(root)
    } else {
      await expect(dialog.getByLabel('远端项目目录')).toHaveValue(root)
      await expect(dialog.getByRole('group', { name: '远端系统' })).toHaveCount(0)
    }
    await dialog.getByLabel('节点名称').fill('更名后')
    await button(page, '保存节点').click()
    await expect(dialog).toHaveCount(0)
    expect(saves).toEqual([expect.objectContaining({ id: node.id, name: '更名后', root, autoPrepare })])
  })
}

test('服务重启后可在手机上补填密码，取消不提交', async ({ page }) => {
  const cold: NodeConfig = {
    id: 'cold',
    host: remote,
    name: '待补填',
    root: '/opt/Sandevistan',
    port: 2222,
    auth: 'password',
    hasPassword: false,
  }
  const sent: string[] = []
  await page.route('**/api/bootstrap', async (r) => {
    const state = await (await r.fetch()).json()
    return r.fulfill({ json: { ...state, nodes: [cold] } })
  })
  await page.route('**/api/nodes**', (r) => {
    sent.push(r.request().url())
    return r.abort()
  })
  await page.setViewportSize({ width: 320, height: 640 })
  await page.goto('/#devices')
  await expect(button(page, '检测显卡')).toHaveCount(0)
  await button(page, '填写密码').click()
  const password = page.getByLabel('SSH 密码', { exact: true })
  await expect(password).toBeFocused()
  await expect(password).toHaveAttribute('required', '')
  const body = page.locator('dialog .modal-body')
  expect(await body.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  await password.fill(secret)
  const axe = await new AxeBuilder({ page })
    .include('dialog')
    .withTags(['wcag2a', 'wcag2aa', 'wcag22aa'])
    .analyze()
  expect(axe.violations.map((v) => v.id)).toEqual([])
  await button(page, '取消').click()
  await button(page, '填写密码').click()
  await expect(password).toHaveValue('')
  expect(sent).toEqual([])
})

test('SSH 已连接时分别提示 CUDA 识别结果、监控和项目目录问题', async ({ page }) => {
  const node: NodeConfig = {
    id: 'no-nvml',
    autoPrepare: false,
    host: remote,
    name: '测试节点',
    root: '/opt/Sandevistan',
    port: 2222,
    auth: 'password',
    hasPassword: true,
  }
  let requests = 0
  await page.route('**/api/bootstrap', async (r) => {
    const state = await (await r.fetch()).json()
    return r.fulfill({ json: { ...state, nodes: [node] } })
  })
  await page.route('**/api/nodes/probe', (r) => {
    requests++
    return r.fulfill({
      json: [
        {
          name: 'NVIDIA GeForce RTX 3060 Ti',
          uuid: '11111111-1111-1111-1111-111111111111',
          index: 0,
          total: 7834,
          capability: '8.6',
          probeWarning: '远端 NVIDIA 驱动与 NVML 库版本不匹配。已通过 CUDA 识别显卡。',
          projectIssue: requests === 1 ? '找不到远端目录 /opt/Sandevistan，请编辑节点。' : undefined,
          available: requests > 1,
        },
      ],
    })
  })
  await page.goto('/#devices')
  const item = page.locator('.remote-node')
  await button(page, '检测显卡').click()
  await expect(page.getByRole('dialog')).toContainText('Python 3')
  await expect(page.getByRole('dialog')).toContainText(node.root)
  expect(requests).toBe(0)
  await button(page, '连接并检测').click()
  await expect(item).toContainText('SSH 已连接')
  await expect(item).toContainText('3060 Ti')
  await expect(item).toContainText('显存总量')
  await expect(item.locator('meter')).toHaveCount(0)
  await expect(item).toContainText('回测环境尚未就绪')
  await expect(item).toContainText('找不到远端目录')
  await expect(item).toContainText('NVML')
  const select = item.getByRole('checkbox')
  await expect(item.getByRole('button', { name: /仅使用此卡/ })).toHaveCount(0)
  await expect(select).toBeDisabled()
  await page.setViewportSize({ width: 320, height: 660 })
  expect(await item.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
  const axe = await new AxeBuilder({ page })
    .include('.remote-node')
    .withTags(['wcag2a', 'wcag2aa', 'wcag22aa'])
    .analyze()
  expect(axe.violations.map((v) => v.id)).toEqual([])
  await button(page, '检测显卡').click()
  await button(page, '连接并检测').click()
  await expect(select).toBeEnabled()
  await expect(item).not.toContainText('找不到远端目录')
  await expect(item).toContainText('NVML')
  expect(requests).toBe(2)
})
