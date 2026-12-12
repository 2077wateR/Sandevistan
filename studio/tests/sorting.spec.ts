import { expect, test } from '@playwright/test'
import type { Bootstrap } from '../src/model.ts'

test('网格结果和因子分析的表头可从降序恢复双箭头和默认排名', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const values = [2, 3, 4, 5]
  const report = {
    id: 'sorting-test',
    config: {
      ...info.defaults,
      code: 'score = -pct_change(close, window)',
      axes: [{ name: 'window', values }],
    },
    source: info.datasets[0],
    device: 'GPU',
    seconds: 1,
    dates: ['2025-01-02', '2025-01-03'],
    benchmark: { gain: [0, 0] },
    rows: values.map((window, id) => ({
      id,
      params: { window },
      metrics: {
        sharpe: [2, null, -1, 3][id],
        ic_mean: [0.1, 0.3, 0.4, 0.1][id],
        total: [0.01, 0.03, -0.02, 0.02][id],
      },
      curves: { gain: [0, 0] },
    })),
  }
  await page.route('**/api/bootstrap', (route) => route.fulfill({ json: { ...info, history: [report] } }))
  await page.route('**/api/runs/sorting-test', (route) => route.fulfill({ json: report }))
  await page.goto('/')

  const grid = page.locator('.grid-table')
  const rows = grid.locator('.choose')
  const sorted = grid.locator('th[aria-sort]')
  const param = grid.getByRole('button', { name: 'window', exact: true })
  const ranking = ['#04', '#01', '#03', '#02']
  await expect(rows).toHaveText(ranking)
  await expect(sorted).toHaveCount(0)
  await expect(param.locator('.lucide-arrow-up-down')).toBeVisible()
  await param.click()
  await expect(param.locator('.lucide-arrow-up')).toBeVisible()
  await expect(sorted).toHaveAttribute('aria-sort', 'ascending')
  await expect(rows).toHaveText(['#01', '#02', '#03', '#04'])
  await param.click()
  await expect(param.locator('.lucide-arrow-down')).toBeVisible()
  await expect(sorted).toHaveAttribute('aria-sort', 'descending')
  await expect(param).toHaveAccessibleDescription('恢复默认排序')
  await expect(rows).toHaveText(['#04', '#03', '#02', '#01'])
  await param.click()
  await expect(param.locator('.lucide-arrow-up-down')).toBeVisible()
  await expect(sorted).toHaveCount(0)
  await expect(rows).toHaveText(ranking)

  await grid.getByRole('button', { name: '查看组合 01' }).click()
  await page.getByRole('button', { name: '筛选', exact: true }).click()
  await page.getByLabel('仅正收益').check()
  await page.getByRole('tab', { name: '因子分析' }).click()
  const filteredRanking = ['#02', '#01', '#04']
  await expect(rows).toHaveText(filteredRanking)
  const ic = grid.getByRole('button', { name: '平均 IC', exact: true })
  await ic.press('Enter')
  await expect(rows).toHaveText(['#01', '#04', '#02'])
  const combo = grid.getByRole('button', { name: '组合', exact: true })
  await combo.press('Space')
  await expect(ic.locator('.lucide-arrow-up-down')).toBeVisible()
  await expect(sorted).toHaveAttribute('aria-sort', 'ascending')
  await combo.press('Enter')
  await expect(rows).toHaveText(['#04', '#02', '#01'])
  await combo.press('Space')
  await expect(combo).toBeFocused()
  await expect(combo.locator('.lucide-arrow-up-down')).toBeVisible()
  await expect(sorted).toHaveCount(0)
  await expect(rows).toHaveText(filteredRanking)
  await expect(grid.locator('.choose[aria-pressed=true]')).toHaveText('#01')
})
