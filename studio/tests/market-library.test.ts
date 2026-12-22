import { test } from 'node:test'
import assert from 'node:assert/strict'
import { availableDatasets, datasetSelection, type Dataset } from '../src/model.ts'
import {
  instrumentTrend,
  marketDatasetCatalog,
  libraryIndex,
  marketGroups,
  searchInstruments,
  trendCalendar,
  userDatasets,
  type Bar,
  type Stock,
} from '../src/marketData.ts'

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

test('the dataset catalog includes built-in and older snapshots alongside user collections', () => {
  const datasets = [base, old, feed, demo, empty, upload]
  assert.deepEqual(
    marketGroups().map((g) => g.value),
    ['CN', 'HK', 'US'],
  )
  assert.deepEqual(userDatasets(datasets), [upload, empty])
  const catalog = marketDatasetCatalog(datasets)
  assert.deepEqual(new Set(catalog), new Set(datasets))
  assert.equal(catalog.at(-1), old)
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

test('dataset trends span the first and last eligible close and preserve gaps with bounded samples', () => {
  const days = Array.from({ length: 130 }, (_, i) =>
    new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
  )
  const bar = (i: number, close: number, volume = 1): Bar => [days[i], null, null, null, close, volume, null]
  const quotes = { code: 'A', bars: [bar(0, 50), bar(65, 60), bar(80, 95, 0), bar(129, 25)] }
  const calendar = trendCalendar([quotes, { code: 'B', bars: days.map((_, i) => bar(i, 10)) }])
  const result = instrumentTrend(quotes, calendar, true)
  assert.ok(result)
  assert.equal(result.start, days[0])
  assert.equal(result.end, days.at(-1))
  assert.equal(result.values.length, 64)
  assert.equal(result.values[0], 50)
  assert.equal(result.values.at(-1), 25)
  assert.deepEqual(
    result.values.filter((p) => p !== null),
    [50, 60, 25],
  )
  assert.deepEqual(instrumentTrend({ ...quotes, blocked: [days[0], days[80], days[129]] }, calendar, false), {
    start: days[65],
    end: days[65],
    values: [60],
  })
  assert.equal(instrumentTrend({ code: 'C', bars: [bar(80, 10, 0)] }, calendar, true), null)
})
