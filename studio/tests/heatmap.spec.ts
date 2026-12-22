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

test('热图使用轴滑块逐个浏览参数值，拖动结束才读取结果', async ({ page }) => {
  const info: Bootstrap = await (await page.request.get('/api/bootstrap')).json()
  const axis = (name: string, first: number, length: number) => ({
    name,
    values: Array.from({ length }, (_, i) => first + i),
  })
  const x = axis('window', 2, 25)
  const y = axis('lag', 30, 20)
  const brief = (id: number) => ({
    id,
    params: { window: x.values[Math.floor(id / y.values.length)], lag: y.values[id % y.values.length] },
    metrics: { sharpe: id / 100, total: id / 1000 },
  })
  const count = x.values.length * y.values.length
  const report = {
    id: 'heat-sliders',
    config: {
      ...info.defaults,
      code: 'score = pct_change(close, window) - pct_change(close, lag)',
      axes: [x, y],
    },
    source: info.datasets[0],
    seconds: 1,
    device: 'GPU',
    dates: ['2025-01-02', '2025-01-03'],
    benchmark: null,
    stream: true,
    state: 'done',
    paged: true,
    count,
    counts: [count],
    bestId: 0,
    rows: [],
  }
  const reads: number[][] = []
  await page.route('**/api/bootstrap', (route) =>
    route.fulfill({ json: { ...info, history: [report], job: null } }),
  )
  await page.route('**/api/runs/heat-sliders', (route) => route.fulfill({ json: report }))
  await page.route('**/api/runs/page', (route) =>
    route.fulfill({ json: { rows: [brief(0)], count, offset: 0 } }),
  )
  await page.route('**/api/runs/row', (route) => {
    const { index } = route.request().postDataJSON()
    return route.fulfill({ json: { ...brief(index), curves: { gain: [0, index / 1000] } } })
  })
  await page.route('**/api/runs/selection', (route) => {
    const { ids }: { ids: number[] } = route.request().postDataJSON()
    reads.push(ids)
    return route.fulfill({ json: [ids.map(brief)] })
  })
  await page.goto('/')
  await expect(page.locator('.metrics')).toBeVisible()
  await page.getByRole('tab', { name: '参数热图' }).click()

  const horizontal = page.getByRole('slider', { name: '浏览横轴 window' })
  const vertical = page.getByRole('slider', { name: '浏览纵轴 lag' })
  const matrix = page.locator('.sensitivity')
  const firstColumn = matrix.locator('thead th').nth(1)
  const firstRow = matrix.locator('tbody th').first()
  const cells = matrix.locator('tbody button')
  await expect(page.getByRole('navigation', { name: '报表分页' })).toHaveCount(0)
  await expect(horizontal).toHaveAttribute('aria-valuetext', '2 – 17')
  await expect(vertical).toHaveAttribute('aria-valuetext', '30 – 45')
  await expect(cells).toHaveCount(256)

  await horizontal.press('ArrowRight')
  await expect(horizontal).toBeFocused()
  await expect(horizontal).toHaveAttribute('aria-valuetext', '3 – 18')
  await expect(firstColumn).toHaveText('3')
  await expect(cells).toHaveCount(256)
  await vertical.press('End')
  await expect(vertical).toHaveAttribute('aria-valuetext', '34 – 49')
  await expect(firstRow).toHaveText('34')
  await expect(cells).toHaveCount(256)
  expect(reads.at(-1)?.[0]).toBe(24)

  await horizontal.press('Home')
  await expect(cells).toHaveCount(256)
  await expect(horizontal).toHaveAttribute('aria-valuenow', '0')
  await horizontal.scrollIntoViewIfNeeded()
  const slider = (await horizontal.boundingBox())!
  const rail = (await page.locator('.heat-axis-sliders > div').first().boundingBox())!
  const point = { x: slider.x + slider.width / 2, y: slider.y + slider.height / 2 }
  const beforeDrag = reads.length
  await page.mouse.move(point.x, point.y)
  await page.mouse.down()
  await page.mouse.move(rail.x + rail.width - 10, point.y, { steps: 8 })
  await expect(horizontal).toHaveAttribute('aria-valuetext', '11 – 26')
  expect(reads.length).toBe(beforeDrag)
  await page.mouse.up()
  await expect(firstColumn).toHaveText('11')
  await expect(cells).toHaveCount(256)
  expect(reads.length).toBe(beforeDrag + 1)
  expect(reads.at(-1)?.[0]).toBe(184)

  await cells.first().click()
  await expect(page.locator('.performance .plot')).toHaveAttribute('aria-valuetext', /\+18\.40%/)
})
