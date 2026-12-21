import { test, expect, type Page } from '@playwright/test'
import { choose } from './controls.ts'
import type { Devices, Run } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const long = (p: Page) => p.getByRole('spinbutton', { name: '做多比例（%）', exact: true })
const short = (p: Page) => p.getByRole('spinbutton', { name: '做空比例（%）', exact: true })

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await expect(page.getByText('语法通过')).toBeVisible()
  await button(page, '回测配置').click()
})

test('多空比例可分别输入，校验精度、范围和总和，切换模式和取消不丢失设置', async ({ page: p }) => {
  await expect(long(p)).toHaveValue('20')
  await expect(short(p)).toHaveValue('20')
  for (const value of ['0', '', '-2', '5.123', '100', 'NaN']) {
    await long(p).fill(value)
    await button(p, '应用配置').click()
    await expect(long(p)).toHaveAttribute('aria-invalid', 'true')
    await expect(long(p)).toHaveValue(value)
  }
  await long(p).fill('74.31')
  await short(p).fill('25.7')
  await button(p, '应用配置').click()
  await expect(p.getByText('做多和做空比例之和不能超过 100%', { exact: true })).toBeFocused()
  await short(p).fill('25.68')
  await short(p).press('ArrowUp')
  await expect(short(p)).toHaveValue('25.69')
  await choose(p, '组合构建', 'Top K 多头')
  await expect(long(p)).toHaveCount(0)
  await expect(p.getByRole('spinbutton', { name: '持仓数量' })).toBeVisible()
  await choose(p, '组合构建', '按比例多空')
  await expect(long(p)).toHaveValue('74.31')
  await button(p, '应用配置').click()
  await expect(p.getByRole('dialog')).toBeHidden()
  await p.reload()
  await button(p, '回测配置').click()
  await expect(long(p)).toHaveValue('74.31')
  await expect(short(p)).toHaveValue('25.69')
  await p.setViewportSize({ width: 375, height: 740 })
  await short(p).fill('5')
  await expect(p.locator('.ratio-fields')).toContainText('做空后 5%')
  expect(
    await p.locator('.modal-body').evaluate((el) => el.scrollWidth - el.clientWidth),
  ).toBeLessThanOrEqual(1)
  await button(p, '取消').click()
  await button(p, '回测配置').click()
  await expect(short(p)).toHaveValue('25.69')
})

test('非对称比例传入 CUDA 网格并展示在组合详情和策略库', async ({ page: p }) => {
  const devices = (await (await p.request.get('/api/devices')).json()) as Devices
  test.skip(!devices.cards.some((c) => c.available), '需要兼容的 CUDA GPU')
  await long(p).fill('12.5')
  await short(p).fill('7.25')
  await button(p, '应用配置').click()
  await expect(p.getByText('语法通过')).toBeVisible()
  const response = p.waitForResponse((r) => r.url().includes('/api/runs/') && r.ok(), { timeout: 90000 })
  await button(p, '运行回测').click()
  const run = (await (await response).json()) as Run
  expect(run.config).toMatchObject({ mode: 'long_short', longPct: 12.5, shortPct: 7.25 })
  await button(p, '详情').first().click()
  await expect(p.getByRole('dialog')).toContainText('做多前 12.5% · 做空后 7.25%')
  await button(p, '关闭').click()
  await p.getByRole('link', { name: '策略库', exact: true }).click()
  await expect(p.getByText('做多前 12.5% · 做空后 7.25%').first()).toBeVisible()
})
