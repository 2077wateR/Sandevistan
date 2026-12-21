import { choose } from './controls.ts'
import { expect, test } from '@playwright/test'
import type { Bootstrap } from '../src/model.ts'

test('参数热图以零为界，按显示值区分正负、零与缺失', async ({ page }) => {
  // An isolated report ensures both signs are covered even when all real returns are positive.
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const values = [-1, 0, 3, null]
  const config = {
    ...info.defaults,
    code: 'score = -pct_change(close, window)',
    axes: [{ name: 'window', values: [2, 3, 4, 5] }],
  }
  const report = {
    id: 'heat-test',
    config,
    source: info.datasets[0],
    seconds: 1,
    device: 'GPU',
    dates: ['2025-01-02', '2025-01-03'],
    benchmark: { gain: [0, 0] },
    rows: values.map((sharpe, id) => ({
      id,
      params: { window: id + 2 },
      metrics: {
        sharpe,
        total: (id + 1) / 100,
        max_drawdown: (id + 1) / 100,
        ic_mean: -0.01,
        icir: null,
        calmar: 0,
      },
      curves: { gain: [0, (id + 1) / 100] },
    })),
  }
  await page.route('**/api/bootstrap', (route) => route.fulfill({ json: { ...info, history: [report] } }))
  await page.route('**/api/runs/heat-test', (route) => route.fulfill({ json: report }))
  await page.goto('/')
  await expect(page.locator('.metrics')).toBeVisible()
  await page.getByRole('tab', { name: '参数热图' }).click()
  const buttons = page.locator('.sensitivity button')
  const colors = () =>
    buttons.evaluateAll((nodes) => nodes.map((node) => getComputedStyle(node, '::before').backgroundColor))
  const fills = () =>
    buttons.evaluateAll((nodes) => {
      // Resolve color-mix() to sRGB regardless of how the browser serializes CSS colors.
      const ctx = document.createElement('canvas').getContext('2d')!
      return nodes.map((node) => {
        ctx.fillStyle = getComputedStyle(node).backgroundColor
        ctx.fillRect(0, 0, 1, 1)
        const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data
        return Math.min(g, b) - r
      })
    })
  const red = 'rgb(255, 0, 60)'
  const cyan = 'rgb(0, 240, 255)'
  for (const theme of ['dark', 'light']) {
    if (theme === 'light') await page.getByRole('button', { name: '切换浅色模式' }).click()
    await choose(page, '指标', '夏普比率')
    await expect(buttons).toHaveText(['#01-1.00', '#020.00', '#03+3.00', '#04—'])
    await expect(page.locator('.heat-key span')).toHaveText(['-1.00', '+3.00'])
    await expect(page.locator('.heat-key b')).toHaveAttribute('style', /25%/)
    const [negative, zero, positive, missing] = await colors()
    expect(negative).toBe(red)
    expect(positive).toBe(cyan)
    expect([red, cyan]).not.toContain(zero)
    expect(zero).not.toBe(missing)
    const [loss, , gain] = await fills()
    expect(loss).toBeLessThan(0)
    expect(gain).toBeGreaterThan(0)
    await choose(page, '指标', '累计收益')
    expect(await colors()).toEqual(Array(4).fill(cyan))
    const gains = await fills()
    expect(gains[3]).toBeGreaterThan(gains[0])
    await expect(page.locator('.heat-key span')).toHaveText(['+1.00%', '+4.00%'])
    await choose(page, '指标', '最大回撤')
    expect(await colors()).toEqual(Array(4).fill(red))
    const losses = await fills()
    expect(losses[3]).toBeLessThan(losses[0])
    await expect(page.locator('.heat-key span')).toHaveText(['-4.00%', '-1.00%'])
    await expect(page.locator('.heat-key b')).toHaveCount(0)
    await choose(page, '指标', '平均 IC')
    expect(await colors()).toEqual(Array(4).fill(red))
    await expect(page.locator('.heat-key')).toHaveCount(0)
    await choose(page, '指标', '卡玛比率')
    expect(await colors()).toEqual(Array(4).fill(zero))
    await choose(page, '指标', 'ICIR')
    await expect(page.locator('.heat-key')).toHaveCount(0)
    expect(await colors()).toEqual(Array(4).fill(missing))
  }
})
