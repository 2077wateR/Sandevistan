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
  await expect(nav.locator('.db-source')).toHaveCount(4)
  await expect(nav.getByRole('button', { name: /A 股全市场/ })).toBeVisible()
  await expect(nav.getByRole('button', { name: /美股日线 · 12-21 批次/ })).toBeVisible()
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

test('个股库显示全历史走势，取消删除保留选择，确认后刷新仍从个股库移除', async ({ page, request }) => {
  const uploaded = await request.post('/api/datasets', {
    headers: {
      'Content-Type': 'text/csv',
      'X-Studio': '1',
      'X-Filename': 'Library test prices',
      'X-Market': 'US',
      'X-Format': 'csv',
    },
    data: [
      'date,code,close',
      '2023-12-18,QZXRA,100',
      '2024-01-05,QZXRA,95',
      '2024-12-18,QZXRA,80',
      '2026-12-17,QZXRB,50',
      '2026-12-18,QZXRB,60',
    ].join('\n'),
  })
  expect(uploaded.ok()).toBeTruthy()
  const dataset = await uploaded.json()
  try {
    await page.goto('/#database')
    const nav = page.getByRole('complementary', { name: '行情数据集' })
    const american = nav.getByRole('radio', { name: '美股', exact: true })
    await nav.getByRole('button', { name: /Library test prices/ }).click()
    const datasetPanel = page.getByRole('region', { name: 'Library test prices', exact: true })
    await expect(datasetPanel.getByRole('columnheader', { name: '走势', exact: true })).toBeVisible()
    await expect(datasetPanel.getByRole('columnheader', { name: '近 60 日走势' })).toHaveCount(0)
    await expect(
      datasetPanel.getByRole('img', { name: 'QZXRA 的收盘价走势（2023-12-18 至 2024-12-18）' }),
    ).toBeVisible()
    await expect(datasetPanel.getByRole('columnheader', { name: '日涨跌幅' })).toBeVisible()
    await page.setViewportSize({ width: 360, height: 820 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360)
    await expect(datasetPanel.getByRole('columnheader', { name: '走势', exact: true })).toBeVisible()
    await page.setViewportSize({ width: 1440, height: 940 })
    await american.check()
    const library = page.getByRole('region', { name: '个股库' })
    const rows = library.locator('tbody tr')
    await expect(library.getByRole('columnheader', { name: '走势', exact: true })).toBeVisible()
    await expect(library.getByRole('columnheader', { name: /近一年走势|一年跌幅/ })).toHaveCount(0)
    await expect(
      rows.nth(0).getByRole('img', { name: 'QZXRA 的收盘价走势（2023-12-18 至 2024-12-18）' }),
    ).toBeVisible()
    await expect(
      rows.nth(1).getByRole('img', { name: 'QZXRB 的收盘价走势（2026-12-17 至 2026-12-18）' }),
    ).toBeVisible()

    await page.setViewportSize({ width: 360, height: 820 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360)
    await expect(library.getByRole('columnheader', { name: '走势', exact: true })).toBeVisible()
    await page.setViewportSize({ width: 1440, height: 940 })
    const remove = library.getByRole('button', { name: '删除个股' })
    await expect(remove).toBeDisabled()
    await library.getByRole('checkbox', { name: '选择 QZXRA' }).check()
    await remove.click()
    const dialog = page.getByRole('dialog', { name: '删除个股' })
    await expect(dialog.getByRole('button', { name: '取消' })).toBeFocused()
    await expect(dialog.locator('code')).toHaveText('QZXRA')
    await dialog.getByRole('button', { name: '取消' }).click()
    await expect(remove).toBeFocused()
    await expect(rows).toHaveCount(2)
    await remove.click()
    await dialog.getByRole('button', { name: '确认删除' }).click()
    await expect(dialog).toHaveCount(0)
    await expect(library.getByRole('searchbox')).toBeFocused()
    await expect(rows).toHaveCount(1)
    await expect(rows).toContainText('QZXRB')
    await page.reload()
    await american.check()
    await expect(rows).toHaveCount(1)
    await expect(rows).toContainText('QZXRB')
    const original = await request.get('/api/datasets/' + dataset.id + '.json')
    expect((await original.json()).map((item: { code: string }) => item.code)).toEqual(['QZXRA', 'QZXRB'])
  } finally {
    const removed = await request.post('/api/datasets/remove', {
      headers: { 'X-Studio': '1' },
      data: { id: dataset.id },
    })
    expect(removed.ok()).toBeTruthy()
  }
})
