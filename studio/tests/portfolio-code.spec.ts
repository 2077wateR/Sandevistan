import { expect, test } from '@playwright/test'

test('策略代码决定组合，回测配置保留成交设置', async ({ page }) => {
  await page.goto('/')
  const editor = page.getByLabel('因子策略代码')
  await expect(editor).toContainText('portfolio = long_short')
  const settings = page.getByRole('button', { name: '回测配置' })
  await settings.click()
  const dialog = page.getByRole('dialog', { name: '回测配置' })
  await expect(dialog.getByText('组合构建')).toHaveCount(0)
  await expect(dialog.getByLabel('持仓数量')).toHaveCount(0)
  await expect(dialog.getByText('做多比例', { exact: false })).toHaveCount(0)
  await expect(dialog.getByText('调仓周期', { exact: false })).toHaveCount(0)
  await expect(dialog.getByText('信号成交时间')).toBeVisible()
  await dialog.getByRole('button', { name: '应用配置' }).click()
  await expect(dialog).toBeHidden()
  await expect(settings).toBeFocused()

  await page.getByTitle('切换策略').click()
  await page.getByRole('button', { name: '新建策略' }).click()
  await page.getByLabel('策略名称').fill('代码选股测试')
  await page.getByRole('button', { name: '创建策略' }).click()
  await editor.fill('score = close\nportfolio = long_top_k(score, k=0, rebalance_every=5)')
  await expect(page.getByText('第 2 行 · k 应为 1 至 10000 之间的整数')).toBeVisible()
  const validated = page.waitForResponse(
    (response) =>
      response.url().endsWith('/api/validate') && response.request().postDataJSON().code.includes('k=10'),
  )
  await editor.fill('score = close\nportfolio = long_top_k(score, k=10, rebalance_every=5)')
  const result = await validated
  expect(result.ok(), await result.text()).toBeTruthy()
  expect((await result.json()).strategy).toMatchObject({ mode: 'top_k', topK: 10, rebalance: 5 })
  await expect(page.getByText('语法通过')).toBeVisible()

  await editor.fill('buy = close > open\nsell = close < open')
  await expect(page.getByRole('heading', { name: '条件交易', exact: true })).toBeVisible()
  await expect(page.getByText('语法通过')).toBeVisible()

  await page.setViewportSize({ width: 390, height: 844 })
  await settings.click()
  await expect(dialog.getByText('信号成交时间')).toBeVisible()
  await expect(dialog.getByText('组合构建')).toHaveCount(0)
})

test('旧策略打开时把持仓比例和调仓周期带进代码', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem(
      'sdv-studio-1',
      JSON.stringify({
        id: 'legacy',
        list: [
          {
            id: 'legacy',
            updated: 0,
            config: {
              name: '旧多空策略',
              code: 'close / open',
              axes: [],
              dataset: 'demo',
              start: '2025-03-03',
              end: '2025-04-30',
              mode: 'long_short',
              longPct: 7.13,
              shortPct: 15.25,
              rebalance: 9,
              topK: 50,
              feeBps: 3,
              lag: 1,
            },
          },
        ],
      }),
    )
  })
  await page.goto('/')
  await expect(page.getByLabel('因子策略代码')).toContainText(
    'portfolio = long_short(long_pct=0.0713, short_pct=0.1525, rebalance_every=9)',
  )
  await expect(page.getByText('语法通过')).toBeVisible()
})
