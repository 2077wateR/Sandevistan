import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import type { Dataset } from '../src/model.ts'

const btn = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const prices = Array.from({ length: 72 }, (_, i) => {
  const day = new Date(Date.UTC(2024, 0, i + 1)).toISOString().slice(0, 10)
  return [day + ',AAA,' + (10 + i / 4) + ',' + i, day + ',BBB,100,0'].join('\n')
})
const buffer = Buffer.from(['date,code,close,volume', ...prices].join('\n'))

test.use({ hasTouch: true })

async function checkPageMarker(p: Page, index: number) {
  const nav = p.getByRole('navigation', { name: '日线分页' })
  await expect(nav.getByRole('button', { name: '第 ' + index + ' 页', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
  // A chart jump can replace all five page buttons before the old ones finish animating.
  expect(await nav.locator('button[aria-current="page"]').count()).toBe(1)
  await expect
    .poll(() =>
      nav.evaluate((el) => {
        const marker = el.querySelector('span[aria-hidden]')!.getBoundingClientRect()
        const active = el.querySelector('button[aria-current]')!.getBoundingClientRect()
        const buttons = el.querySelectorAll('button')
        return Math.max(
          Math.abs(marker.x - active.x),
          Math.abs(marker.y - active.y),
          Math.abs(buttons[0].offsetTop - buttons[buttons.length - 1].offsetTop),
        )
      }),
    )
    .toBeLessThan(1)
}

test('数据库紧邻策略库，CSV 可搜索、定位、导出和用于回测', async ({ page: p }) => {
  await p.emulateMedia({ reducedMotion: 'reduce' })
  await p.goto('/#library')
  await expect(p.locator('#navigation a[href="#library"] + a')).toHaveText('数据库')
  await p.getByRole('link', { name: '数据库' }).click()
  await expect(p.getByRole('heading', { name: '数据库' })).toBeVisible()
  const response = p.waitForResponse(
    (r) => r.url().endsWith('/api/datasets') && r.request().method() === 'POST',
  )
  await btn(p, '添加 CSV').click()
  await expect(p.getByRole('dialog')).toContainText('必填字段')
  await p.getByLabel('选择本机 CSV').setInputFiles({ name: '专用行情.csv', mimeType: 'text/csv', buffer })
  await btn(p, '提交导入').click()
  const d: Dataset = await (await response).json()
  try {
    const rows = p.locator('.db-instruments tbody tr')
    await expect(rows).toHaveCount(2)
    await expect(p.locator('.db-main-head')).not.toContainText(/条日线|个交易日|2024-/)
    await expect(p.getByRole('columnheader', { name: '最新日期' })).toHaveCount(0)
    await expect(rows.first().locator('.db-range')).toHaveText('2024-01-01 - 2024-03-12')
    const query = p.getByRole('searchbox', { name: '搜索标的' })
    await query.fill('unknown')
    await expect(p.getByText('没有匹配的标的')).toBeVisible()
    await btn(p, '显示全部标的').click()
    await query.fill('a Aa')
    await expect(rows).toHaveCount(1)
    const open = btn(p, '查看 AAA 日线')
    await open.press('Enter')
    const modal = p.getByRole('dialog')
    await expect(modal).toContainText('72 条日线')
    const mostRecent = modal.locator('tbody tr').first()
    await expect(mostRecent).toContainText('2024-03-12')
    await btn(p, '下一页').click()
    await expect(mostRecent).toContainText('2024-03-02')
    await p.setViewportSize({ width: 320, height: 756 })
    const chart = modal.getByRole('slider')
    await chart.press('Home')
    await chart.press('Enter')
    await expect(modal.locator('tr[aria-current="date"]')).toContainText('2024-01-01')
    await expect(modal.locator('.db-pager')).toContainText('8 / 8')
    await checkPageMarker(p, 8)
    await modal.getByRole('radio', { name: '近 60 日' }).tap()
    await expect(modal.locator('.db-pager')).toContainText('1 / 6')
    await checkPageMarker(p, 1)
    await p.setViewportSize({ width: 1440, height: 940 })
    const individual = p.waitForEvent('download')
    await btn(p, '导出全部日线').click()
    const csv = await readFile(await (await individual).path(), 'utf8')
    expect(csv.split('\r\n')).toHaveLength(73)
    expect(csv).toContain('"2024-01-01","AAA","10","0"')
    await btn(p, '关闭').click()
    await expect(open).toBeFocused()
    const all = p.waitForEvent('download')
    await btn(p, '导出 CSV').click()
    const text = await readFile(await (await all).path(), 'utf8')
    expect(text.split('\r\n')).toHaveLength(145)
    expect(text).toContain('"2024-03-12","BBB","100","0"')
    await btn(p, '用于回测').click()
    await expect(p.locator('.market-btn')).toContainText(d.name)
    await expect(p.locator('.date-btn')).toContainText(d.start)
    await expect(p.locator('.date-btn')).toContainText(d.end)
    await p.reload()
    await expect(p.locator('.market-btn')).toContainText(d.name)
    await p.getByRole('link', { name: '数据库' }).click()
    await expect(p.locator('.db-used')).toHaveText('当前策略')
    await expect(rows).toHaveCount(2)
    await btn(p, '返回工作台').click()
    await expect(p.locator('.market-btn')).toContainText(d.name)
  } finally {
    const removed = await p.request.post('/api/datasets/remove', {
      data: { id: d.id },
      headers: { 'X-Studio': '1' },
    })
    expect(removed.ok()).toBe(true)
  }
})

test('窄屏主导航和行情分组能切换，失败的明细请求可重试', async ({ page: p }) => {
  const source: Dataset = {
    id: 'csv-' + 'a'.repeat(20),
    name: '亚洲市场 ETF',
    format: 'csv',
    count: 2,
    rows: 4,
    start: '2025-01-02',
    end: '2025-01-06',
    days: 3,
    fields: ['close', 'returns'],
  }
  await p.route('**/api/bootstrap', async (route) => {
    const response = await route.fetch()
    const data = await response.json()
    data.datasets.push(source)
    await route.fulfill({ response, json: data })
  })
  let failed = false
  await p.route('**/api/datasets/' + source.id + '.json', async (route) => {
    if (!failed) {
      failed = true
      return route.fulfill({ status: 404, json: { error: '暂时不可用' } })
    }
    const bars = ['02', '03', '06'].map((day, i) => ['2025-01-' + day, null, null, null, 15 + i, null, null])
    await route.fulfill({
      json: [
        { code: 'ZZ', label: '韩国股票', market: '韩国', bars: bars.slice(0, 2) },
        {
          code: 'XX',
          label: '科创板 · 科创 50',
          market: '中国 A 股',
          note: '2025-01-03 起提供日线。',
          bars: bars.slice(1),
        },
      ],
    })
  })
  await p.setViewportSize({ width: 390, height: 844 })
  await p.goto('/')
  await btn(p, '导航菜单').click()
  await p.getByRole('link', { name: '数据库' }).click()
  await p.getByRole('combobox', { name: '行情数据集' }).click()
  await p.getByRole('option', { name: /亚洲市场 ETF/ }).click()
  await expect(p.getByText('行情明细加载失败')).toBeVisible()
  await btn(p, '重新加载').click()
  await expect(p.locator('.db-instruments tbody tr')).toHaveCount(2)
  await expect(p.locator('.db-main-head')).not.toContainText(/条日线|个交易日|2025-/)
  await expect(p.locator('.db-main')).not.toContainText(/数据说明|起提供日线/)
  await expect(p.locator('th.db-market + th')).toHaveText('数据时间段')
  const ranges = p.locator('td.db-market + td.db-range')
  await expect(ranges).toHaveText(['2025-01-02 - 2025-01-03', '2025-01-03 - 2025-01-06'])
  const search = p.getByRole('searchbox')
  await search.fill('中国A股')
  await expect(p.locator('.db-symbol strong')).toHaveText('XX')
  await search.fill('科创板')
  await expect(ranges.locator('time').first()).toHaveAttribute('datetime', '2025-01-03')
  await expect(ranges.locator('time').last()).toHaveAttribute('datetime', '2025-01-06')
  await btn(p, '查看 XX 日线').tap()
  await expect(p.getByRole('dialog')).toContainText('2025-01-03')
  await expect(p.getByRole('dialog')).not.toContainText('起提供日线')
  await btn(p, '关闭').tap()
  await btn(p, '清空搜索').click()
  for (const width of [320, 390, 768, 836, 971, 1081, 1440]) {
    await p.setViewportSize({ width, height: 844 })
    expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBe(width)
    await expect(p.getByRole('columnheader', { name: '市场' })).toBeVisible()
    await expect(ranges.last().locator('time').first()).toBeInViewport({ ratio: 1 })
    await expect(ranges.last().locator('time').last()).toBeInViewport({ ratio: 1 })
  }
  await expect(p.getByRole('button', { name: /模拟市场/ })).toHaveCount(0)
  await p.getByRole('radio', { name: '港股' }).check()
  await expect(p.locator('.db-main')).toContainText('港股暂无行情')
  await p.getByRole('button', { name: /亚洲市场 ETF/ }).click()
  await expect(p.locator('.db-instruments tbody tr')).toHaveCount(2)
})
