import { expect, test } from '@playwright/test'
import type { Dataset } from '../src/model.ts'

test.use({ reducedMotion: 'reduce' })

test('三个市场共用选股状态，数据集独立显示，周末截止日期不参与回测', async ({ page }) => {
  const base: Dataset = {
    id: 'daily',
    name: 'A 股全市场',
    count: 1,
    days: 3,
    start: '2026-12-16',
    end: '2026-12-18',
    fields: ['close', 'returns'],
  }
  const old = {
    ...base,
    id: 'csv-' + '1'.repeat(20),
    name: '美股日线 · 12-21 批次',
    provider: 'Twelve Data',
    rows: 3,
  }
  const us = {
    ...base,
    id: 'csv-' + '2'.repeat(20),
    name: '美股日线',
    group: 'US',
    provider: 'combined',
    count: 2,
    asOf: '2026-12-19',
    supersedes: [old.id],
  }
  const target = {
    ...base,
    id: 'csv-' + '3'.repeat(20),
    name: '科技股观察池',
    custom: true,
    revision: 'r',
    draft: true,
    count: 0,
    rows: 0,
  }
  const stock = (group: string, code: string, source: string) => ({
    group,
    code,
    source,
    start: base.start,
    end: base.end,
  })
  await page.route('**/api/bootstrap', async (route) => {
    const response = await route.fetch()
    await route.fulfill({
      response,
      json: { ...(await response.json()), datasets: [base, old, us], draftDatasets: [target] },
    })
  })
  let calls = 0
  await page.route('**/api/stocks', (route) => {
    calls++
    return route.fulfill({
      json: {
        items: [
          stock('CN', '000001.SZ', base.id),
          stock('US', 'ABC', old.id),
          { ...stock('US', 'ABC', us.id), aliases: ['OLDXYZ'] },
          stock('ETF', 'ASHR', us.id),
        ],
        unavailable: [],
      },
    })
  })
  await page.goto('/#database')
  const nav = page.getByRole('complementary', { name: '行情数据集' })
  await expect(nav.getByRole('heading')).toHaveText(['个股库', '数据集'])
  await expect(nav.getByRole('radio')).toHaveCount(3)
  await expect(nav.locator('label strong')).toHaveText(['A 股', '港股', '美股'])
  await expect(nav.locator('label .db-source-count')).toHaveText(['1', '0', '2'])
  await expect(nav.locator('.db-source')).toHaveCount(1)
  await expect(nav).not.toContainText(/本机行情|Twelve Data|历史版本|12-21|模拟市场/)
  const choice = (name: string) => nav.getByRole('radio', { name, exact: true })
  const pick = (code: string) => page.getByRole('checkbox', { name: '选择 ' + code })
  await expect(choice('A 股')).toBeChecked()
  await pick('000001.SZ').check()
  await page.getByRole('searchbox').fill('000001')
  await choice('A 股').press('ArrowRight')
  await expect(choice('港股')).toBeChecked()
  await expect(page.getByText('港股暂无行情')).toBeVisible()
  await expect(page.getByRole('searchbox')).toHaveValue('')
  await choice('港股').press('ArrowRight')
  await expect(choice('美股')).toBeChecked()
  await expect(page.getByRole('heading', { name: '美股日线' })).toBeVisible()
  await expect(page.getByText('截至 2026-12-19，最近交易日 2026-12-18')).toHaveCount(0)
  await expect(page.locator('tbody .db-market')).toHaveText(['美股', '美股'])
  await page.getByRole('searchbox').fill('oldxyz')
  await expect(page.locator('tbody .db-symbol strong')).toHaveText('ABC')
  await expect(page.locator('tbody')).toContainText('曾用代码 OLDXYZ')
  await pick('ABC').press('Space')
  await expect(page.locator('.db-selection')).toContainText('已选 2 只个股')
  await page.setViewportSize({ width: 320, height: 820 })
  await expect(pick('ABC')).toBeChecked()
  await expect(nav.getByRole('combobox')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
  await page.getByRole('button', { name: '添加到数据集' }).click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toContainText('000001.SZ')
  await expect(dialog).toContainText('ABC')
  await expect(dialog.getByRole('combobox')).toContainText('科技股观察池')
  await page.keyboard.press('Escape')
  await expect(dialog).toBeVisible()
  await dialog.getByRole('button', { name: '取消' }).press('Enter')
  await expect(page.getByRole('button', { name: '添加到数据集' })).toBeFocused()
  await nav.getByRole('combobox').click()
  await page.getByRole('option', { name: /科技股观察池/ }).click()
  await expect(page.getByText('数据集还没有个股')).toBeVisible()
  await page.getByRole('button', { name: '添加个股', exact: true }).click()
  await expect(choice('美股')).toBeFocused()
  await choice('A 股').check()
  await expect(page.getByRole('heading', { name: /为“科技股观察池”添加个股/ })).toBeVisible()
  await expect(pick('000001.SZ')).not.toBeChecked()
  await choice('美股').check()
  await page.getByRole('button', { name: '返回数据集' }).click()
  await expect(page.getByText('数据集还没有个股')).toBeVisible()
  await choice('美股').check()
  expect(calls).toBe(1)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.getByRole('button', { name: '用于回测' }).click()
  await expect(page.locator('.market-btn')).toHaveAttribute('title', '美股日线')
  await expect(page.locator('.market-btn').getByText('美股日线', { exact: true })).toBeVisible()
  await expect(page.locator('.date-btn')).toContainText('2026-12-18')
  await page.getByRole('combobox', { name: '选择股票池' }).click()
  await expect(page.getByRole('option', { name: /美股日线/ })).toHaveCount(1)
  await expect(page.getByRole('listbox')).not.toContainText('12-21')
})
