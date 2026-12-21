import { test } from 'node:test'
import assert from 'node:assert/strict'
import { availableDatasets, datasetSelection, type Dataset } from '../src/model.ts'
import { libraryIndex, marketGroups, searchInstruments, userDatasets, type Stock } from '../src/marketData.ts'

const base = {
  id: 'daily',
  name: 'A 股全市场',
  count: 1,
  days: 3,
  start: '2026-12-16',
  end: '2026-12-18',
  fields: ['close', 'returns'],
} satisfies Dataset
const old = { ...base, id: 'old', name: '美股日线 · 12-21 批次', provider: 'Twelve Data', end: '2026-12-11' }
const feed: Dataset = {
  ...base,
  id: 'us',
  name: '美股日线',
  group: 'US',
  asOf: '2026-12-19',
  provider: 'combined',
  supersedes: ['old'],
  count: 2,
}
const upload = { ...base, id: 'file', name: 'CSV', format: 'csv' as const }
const empty = { ...base, id: 'draft', name: 'Watchlist', count: 0, custom: true, draft: true }
const demo = { ...base, id: 'demo', name: '模拟市场' }
const row = (code: string, group: Stock['group'], d: Dataset): Stock => ({
  code,
  group,
  source: d.id,
  start: d.start,
  end: d.end,
})

test('only user collections appear below three permanent markets', () => {
  const datasets = [base, old, feed, demo, empty, upload]
  assert.deepEqual(
    marketGroups().map((g) => g.value),
    ['CN', 'HK', 'US'],
  )
  assert.deepEqual(userDatasets(datasets), [upload, empty])
  const index = libraryIndex(
    [
      row('600000.SH', 'CN', base),
      row('AAPL', 'US', old),
      row('AAPL', 'US', feed),
      row('AAPL', 'US', upload),
      row('ASHR', 'ETF', feed),
      row('X', 'CN', demo),
      row('Y', 'US', empty),
    ],
    datasets,
  )
  assert.deepEqual(
    index.CN.stocks.map((s) => s.code),
    ['600000.SH'],
  )
  assert.deepEqual(index.HK.stocks, [])
  assert.deepEqual(
    index.US.stocks.map((s) => [s.code, s.group, s.source]),
    [
      ['AAPL', 'US', 'us'],
      ['ASHR', 'US', 'us'],
    ],
  )
  assert.deepEqual(index.US.choices, [feed, upload])
})

test('exact matches for former and current symbols precede company name matches', () => {
  const items = Array.from({ length: 30 }, (_, i) => ({ ...row('A' + i, 'US', feed), name: 'Financial' }))
  const renamed = { ...row('FISV', 'US', feed), name: 'Fiserv', aliases: ['FI'] }
  for (const term of ['fi', 'F I', 'FISV']) {
    const result = searchInstruments([...items, renamed], term, () => feed)
    assert.equal(result[0], renamed)
    assert.equal(result.length, term === 'FISV' ? 1 : 31)
  }
})

test('superseded inputs remain addressable without adding a weekend bar or retargeting a saved run', () => {
  const datasets = [old, feed, empty]
  assert.deepEqual(availableDatasets(datasets), [feed, empty])
  assert.deepEqual(availableDatasets(datasets, old.id), datasets)
  assert.deepEqual(availableDatasets([old]), [old])
  assert.deepEqual(
    availableDatasets([old, { ...feed, draft: true }]).map((d) => d.id),
    ['old', 'us'],
  )
  assert.equal(datasetSelection(feed, 20).end, '2026-12-18')
  assert.equal(datasetSelection(old, 20).end, '2026-12-11')
  assert.equal(feed.asOf, '2026-12-19')
})
