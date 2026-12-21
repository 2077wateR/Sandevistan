import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import AxeBuilder from '@axe-core/playwright'
import { choose } from './controls.ts'
import type { Bootstrap, Dataset } from '../src/model.ts'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
const box = (p: Page, name: string) => p.getByRole('checkbox', { name, exact: true })
const dialog = (p: Page) => p.getByRole('dialog')
const sourceData = Buffer.from(
  'date,code,close,volume,market,name\n' +
    Array.from({ length: 32 }, (_, n) =>
      [1, 2, 3, 4, 5, 6]
        .map((i) =>
          ['2025-02-0' + i, 'ZZ' + String(n).padStart(2, '0'), 10 + n + i, 100, 'US', 'Sample ' + n].join(
            ',',
          ),
        )
        .join('\n'),
    ).join('\n'),
)

async function cleanup(p: Page, keys: Set<string>) {
  for (const id of keys) {
    const result = await p.request.post('/api/datasets/remove', {
      data: { id },
      headers: { 'X-Studio': '1' },
    })
    expect(result.ok()).toBe(true)
  }
}
async function save(p: Page, action: string, keys: Set<string>) {
  const posted = p.waitForResponse('**/api/datasets/save')
  await button(p, action).click()
  const response = await posted
  expect(response.ok()).toBe(true)
  const ds: Dataset = await response.json()
  keys.add(ds.id)
  await expect(dialog(p)).toHaveCount(0)
  return ds
}
async function accessible(p: Page) {
  const results = await new AxeBuilder({ page: p })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
    .analyze()
  expect(results.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
}
test.use({ reducedMotion: 'reduce' })

test('CSV 和 Parquet 先说明字段、选择文件、确认提交，出错不关闭', async ({ page: p }) => {
  const keys = new Set<string>()
  const uploads: string[] = []
  p.on('request', (r) => {
    if (r.url().endsWith('/api/datasets') && r.method() === 'POST') uploads.push(r.headers()['x-format'])
  })
  await p.goto('/#database')
  try {
    for (const kind of ['CSV', 'Parquet']) {
      const open = button(p, '添加 ' + kind)
      await open.click()
      const modal = dialog(p)
      for (const field of [
        'date',
        'code',
        'close',
        'open',
        'high',
        'low',
        'volume',
        'amount',
        'name',
        'market',
        'YYYY-MM-DD',
        '16 MiB',
      ]) {
        await expect(modal).toContainText(field)
      }
      await expect(modal.locator('[data-focus]')).toBeFocused()
      const file = p.getByLabel('选择本机 ' + kind, { exact: true }).and(p.locator('input[type=file]'))
      const sample = p.waitForEvent('download')
      await modal.getByRole('link', { name: '下载格式示例' }).click()
      const path = await (await sample).path()
      const buffer = await readFile(path)
      expect(buffer.subarray(0, 4).toString()).toBe(kind === 'CSV' ? 'date' : 'PAR1')
      const name = '窗口样例.' + kind.toLowerCase()
      const size = uploads.length
      await file.setInputFiles({ name, buffer, mimeType: 'application/octet-stream' })
      await expect(p.getByLabel('数据集名称')).toHaveValue('窗口样例')
      await button(p, '关闭').click()
      await expect(open).toBeFocused()
      expect(uploads).toHaveLength(size)
      await open.click()
      await button(p, '提交导入').click()
      await expect(modal.getByRole('alert')).toContainText('请选择非空')
      await file.setInputFiles({ name, buffer: Buffer.from('bad'), mimeType: 'application/octet-stream' })
      await button(p, '提交导入').click()
      await expect(modal.getByRole('alert')).toContainText(kind)
      await file.setInputFiles({ name, buffer, mimeType: 'application/octet-stream' })
      await p.getByLabel('数据集名称').fill('样例 ' + kind)
      await choose(p, '市场分类', 'A 股')
      const sent = p.waitForResponse('**/api/datasets')
      await button(p, '提交导入').click()
      const response = await sent
      expect(response.ok()).toBe(true)
      const data: Dataset = await response.json()
      keys.add(data.id)
      expect(data.name).toBe('样例 ' + kind)
      expect(data.format).toBe(kind.toLowerCase())
      expect(data.rows).toBe(6)
      expect(data.group).toBe('CN')
      await expect(modal).toHaveCount(0)
      await expect(p.locator('.db-main-head')).toContainText(data.name)
      await expect(p.locator('.db-instruments tbody tr')).toHaveCount(2)
      await expect(p.locator('.db-instruments tbody .db-market')).toHaveText(['A 股', 'A 股'])
    }
    expect(uploads).toEqual(['csv', 'csv', 'parquet', 'parquet'])
  } finally {
    await cleanup(p, keys)
  }
})

test('个股库跨页选股，空集、添加、重命名、移除、用于回测和删除互不影响', async ({ page: p }) => {
  const keys = new Set<string>()
  const res = await p.request.post('/api/datasets', {
    data: sourceData,
    headers: { 'X-Studio': '1', 'X-Filename': 'Browser-Sample' },
  })
  expect(res.ok()).toBe(true)
  const source: Dataset = await res.json()
  keys.add(source.id)
  try {
    await p.goto('/#database')
    const create = button(p, '新建数据集')
    await create.click()
    await expect(p.getByLabel('数据集名称')).toBeFocused()
    await p.getByLabel('数据集名称').fill('成长观察')
    const empty = await save(p, '创建数据集', keys)
    expect(empty.count).toBe(0)
    await expect(p.getByText('数据集还没有个股')).toBeVisible()
    await expect(button(p, '用于回测')).toHaveCount(0)
    await p.reload()
    await p.locator('.db-source').filter({ hasText: '成长观察' }).click()
    await button(p, '添加个股').click()
    await p.getByRole('radio', { name: '美股' }).check()
    await expect(p.getByRole('combobox', { name: '行情来源' })).toHaveCount(0)
    await box(p, '选择 ZZ00').press('Space')
    await expect(box(p, '全选本页可选个股')).toHaveAttribute('aria-checked', 'mixed')
    await button(p, '下一页').click()
    await box(p, '选择 ZZ29').check()
    await p.getByRole('searchbox').fill('Sample 17')
    await box(p, '选择 ZZ17').check()
    await expect(p.getByText('已选 3 只个股', { exact: false })).toBeVisible()
    await button(p, '查看 ZZ17 日线').press('Enter')
    await expect(dialog(p)).toContainText('6 条日线')
    await button(p, '关闭').click()
    await expect(button(p, '查看 ZZ17 日线')).toBeFocused()
    await button(p, '添加到数据集').click()
    for (const code of ['ZZ00', 'ZZ17', 'ZZ29']) await expect(dialog(p)).toContainText(code)
    const full = await save(p, '确认添加', keys)
    expect(full.id).toBe(empty.id)
    expect(full.count).toBe(3)
    expect(full.draft).toBeFalsy()
    await expect(p.locator('.db-instruments tbody tr')).toHaveCount(3)
    await button(p, '重命名').click()
    await p.getByLabel('数据集名称').fill('我的组合')
    const renamed = await save(p, '保存', keys)
    expect(renamed.name).toBe('我的组合')
    await button(p, '添加个股').click()
    await p.getByRole('searchbox').fill('ZZ17')
    await expect(box(p, '选择 ZZ17')).toBeDisabled()
    await button(p, '返回数据集').click()
    await box(p, '选择 ZZ29').check()
    await button(p, '移除个股').click()
    await expect(button(p, '取消')).toBeFocused()
    await button(p, '关闭').click()
    await expect(button(p, '移除个股')).toBeFocused()
    await button(p, '移除个股').click()
    const reduced = await save(p, '确认移除', keys)
    expect(reduced.count).toBe(2)
    await expect(p.locator('.db-instruments tbody tr')).toHaveCount(2)
    await button(p, '用于回测').click()
    await expect(p.locator('.market-btn')).toContainText('我的组合')
    await p.reload()
    await expect(p.locator('.market-btn')).toContainText('我的组合')
    await p.getByRole('link', { name: '数据库' }).click()
    await button(p, '删除数据集').click()
    await expect(dialog(p)).toContainText('个股库和其他数据集不受影响')
    await button(p, '确认删除').click()
    await expect(dialog(p)).toHaveCount(0)
    keys.delete(reduced.id)
    const after: Bootstrap = await (await p.request.get('/api/bootstrap')).json()
    expect(after.datasets.some((d) => d.id === reduced.id)).toBe(false)
    expect(after.datasets.find((d) => d.id === source.id)?.count).toBe(32)
  } finally {
    await cleanup(p, keys)
  }
})

test('单股从库中创建数据集，窄屏、键盘、浅色和上传窗口无障碍', async ({ page: p }) => {
  const keys = new Set<string>()
  try {
    const one = await p.request.post('/api/datasets', {
      data: Buffer.from('date,code,close\n2025-08-01,00700.HK,500\n'),
      headers: { 'X-Studio': '1', 'X-Filename': 'IndexHK' },
    })
    expect(one.ok()).toBe(true)
    const origin: Dataset = await one.json()
    keys.add(origin.id)
    await p.goto('/#database')
    await p.getByRole('radio', { name: '港股' }).check()
    await expect(p.getByRole('combobox', { name: '行情来源' })).toHaveCount(0)
    await box(p, '选择 00700.HK').check()
    await accessible(p)
    for (const width of [320, 390, 768, 1080, 1440]) {
      await p.setViewportSize({ width, height: 820 })
      expect(await p.evaluate(() => document.documentElement.scrollWidth)).toBe(width)
      await expect(box(p, '选择 00700.HK')).toBeInViewport({ ratio: 1 })
    }
    await button(p, '添加到数据集').click()
    await p.getByLabel('数据集名称').fill('单股池')
    const single = await save(p, '确认添加', keys)
    expect(single.draft).toBe(true)
    await expect(button(p, '用于回测')).toHaveCount(0)
    await p.setViewportSize({ width: 320, height: 760 })
    await p.locator('html').evaluate((e) => e.setAttribute('data-theme', 'light'))
    await button(p, '添加 Parquet').click()
    await expect(button(p, '提交导入')).toBeInViewport({ ratio: 1 })
    expect(await dialog(p).evaluate((d) => d.scrollWidth - d.clientWidth)).toBe(0)
    await accessible(p)
    await button(p, '关闭').click()
    await expect(button(p, '添加 Parquet')).toBeFocused()
  } finally {
    await cleanup(p, keys)
  }
})

test('文件选择与拖放均需确认，切换文件保留编辑过的名称', async ({ page: p }) => {
  const keys = new Set<string>()
  try {
    await p.goto('/#database')
    // Give Chromium time to install interception before the Enter key opens the native picker.
    const fileChooser = p.waitForEvent('filechooser')
    await button(p, '添加 Parquet').click()
    const modal = dialog(p)
    await expect(modal.getByRole('button', { name: /选择本机 Parquet/ })).toBeFocused()
    await p.keyboard.press('Enter')
    const chooser = await fileChooser
    await chooser.setFiles({ name: 'wrong.csv', buffer: sourceData, mimeType: 'text/csv' })
    await expect(modal.getByRole('alert')).toContainText('Parquet')
    await p.getByLabel('数据集名称').fill('拖放样例')
    await modal.locator('.db-drop').evaluate(async (el) => {
      const response = await fetch('/api/datasets/example.parquet')
      const dataTransfer = new DataTransfer()
      dataTransfer.items.add(new File([await response.blob()], 'case.PARQUEST'))
      for (const type of ['dragenter', 'dragover', 'drop']) {
        el.dispatchEvent(new DragEvent(type, { dataTransfer, bubbles: true, cancelable: true }))
      }
    })
    await expect(modal).toContainText('case.PARQUEST')
    await expect(modal.getByRole('alert')).toHaveCount(0)
    await expect(p.getByLabel('数据集名称')).toHaveValue('拖放样例')
    await expect(p.locator('.db-source').filter({ hasText: '拖放样例' })).toHaveCount(0)
    const response = p.waitForResponse('**/api/datasets')
    await button(p, '提交导入').click()
    const ds: Dataset = await (await response).json()
    keys.add(ds.id)
    expect(ds.name).toBe('拖放样例')
    expect(ds.format).toBe('parquet')
    await expect(p.locator('.db-main-head')).toContainText('拖放样例')
  } finally {
    await cleanup(p, keys)
  }
})

test('旧窗口无法删除另一个窗口刚更新的数据集', async ({ page: p }) => {
  const keys = new Set<string>()
  try {
    await p.goto('/#database')
    await button(p, '新建数据集').click()
    await p.getByLabel('数据集名称').fill('原来的名称')
    const ds = await save(p, '创建数据集', keys)
    await button(p, '删除数据集').click()
    const res = await p.request.post('/api/datasets/save', {
      headers: { 'X-Studio': '1' },
      data: { id: ds.id, revision: ds.revision, name: '更新后的名称' },
    })
    expect(res.ok()).toBe(true)
    await button(p, '确认删除').click()
    await expect(dialog(p).getByRole('alert')).toContainText('数据集已被修改')
    await p.reload()
    await expect(p.locator('.db-source').filter({ hasText: '更新后的名称' })).toHaveCount(1)
  } finally {
    await cleanup(p, keys)
  }
})
