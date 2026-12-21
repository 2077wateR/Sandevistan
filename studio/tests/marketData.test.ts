import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  userDatasets,
  marketCsv,
  marketLabel,
  matches,
  stockList,
  type Stock,
  type Instrument,
} from '../src/marketData.ts'
import { setLanguage } from '../src/i18n.ts'
import {
  availableDatasets,
  datasetSelection,
  isStale,
  type Dataset,
  type Config,
  type RunView,
} from '../src/model.ts'
import { datasetLabel } from '../src/display.ts'

const source: Dataset = {
  id: 'sample',
  name: '测试',
  start: '2024-01-02',
  end: '2024-01-04',
  count: 2,
  days: 3,
  fields: ['close', 'volume', 'returns'],
}
const item: Instrument = {
  code: 'AAA',
  name: 'Sample ETF',
  market: '中国 A 股',
  label: '样例',
  benchmark: 'CSI 300',
  bars: [
    ['2024-01-02', null, null, null, 1.0012345, 100, null],
    ['2024-01-04', null, null, null, 1.01, 0, null],
  ],
}

test('search across codes, names, markets and benchmarks ignores spacing and case', () => {
  for (const term of ['aAa', '样例', '中国a股', 'sampleetf', 'csi300']) assert.ok(matches(item, term))
  assert.equal(matches(item, 'BBB'), false)
})

test('provider markets support local and original names without rewriting CSV labels', () => {
  const provider = { ...source, provider: 'Twelve Data' }
  try {
    for (const [language, label] of [
      ['en-US', 'United States'],
      ['ko-KR', '미국'],
      ['ja-JP', '米国'],
    ] as const) {
      setLanguage(language)
      const instrument = { ...item, market: '美国' }
      assert.equal(marketLabel(instrument, provider), label)
      assert.ok(matches(instrument, label, provider))
      assert.ok(matches(instrument, '美国', provider))
      assert.equal(marketLabel(instrument, source), '美国')
      assert.equal(marketLabel({ ...item, market: 'Other raw market' }, provider), 'Other raw market')
    }
  } finally {
    setLanguage('zh-CN')
  }
})

test('expanded baskets keep the original IDs available without archiving unrelated data', () => {
  const original = { ...source, id: 'old', provider: 'Twelve Data', name: '亚洲市场 ETF', count: 4 }
  const expanded = { ...original, id: 'expanded', count: 6 }
  const china = { ...original, id: 'china', name: 'A 股 ETF' }
  const otherPeriod = { ...original, id: 'other', start: '2023-12-20' }
  const data = [original, source, china, expanded, otherPeriod]
  assert.deepEqual(userDatasets(data), [source])
  assert.deepEqual(availableDatasets(data), data)
  const combined = { ...expanded, supersedes: [original.id] }
  const published = [original, source, china, combined, otherPeriod]
  assert.deepEqual(availableDatasets(published), [source, china, combined, otherPeriod])
  assert.deepEqual(availableDatasets(published, original.id), published)
  assert.equal(data[0], original)
})

test('market CSV is chronological, preserves precision and gaps, and escapes formulas', () => {
  const other: Instrument = { code: '=test', bars: [['2024-01-03', null, null, null, 1, 3, null]] }
  assert.deepEqual(marketCsv(source, [item, other]).split('\r\n'), [
    '\ufeff"date","code","close","volume"',
    '"2024-01-02","AAA","1.0012345","100"',
    '"2024-01-03","\'=test","1","3"',
    '"2024-01-04","AAA","1.01","0"',
  ])
})

test('choosing new data resets comparison ranges and caps holdings at the universe size', () => {
  assert.deepEqual(datasetSelection(source, 50), {
    dataset: source.id,
    start: source.start,
    end: source.end,
    extraRanges: undefined,
    topK: 2,
  })
  assert.equal(datasetSelection(source, 1).topK, 1)
})

test('snapshot labels disambiguate equal names, counts and matching ID suffixes', () => {
  const first = { ...source, id: 'csv-1234567890abcdef0000' }
  const larger = { ...first, id: 'csv-2234567890abcdef1111', count: 3 }
  const sameSize = { ...first, id: 'csv-3234567890abcdef2222' }
  const collision = { ...first, id: 'csv-4234567890abcdef0000' }
  assert.equal(datasetLabel(first, [first]), source.name)
  assert.match(datasetLabel(first, [first, larger]), /2 个标的$/)
  assert.match(datasetLabel(first, [first, sameSize]), /#cdef0000$/)
  const all = [first, larger, sameSize, collision]
  assert.equal(new Set(all.map((data) => datasetLabel(data, all))).size, all.length)
  assert.equal(first.name, source.name)
})

test('stock library resolves versions per market and lets the source filter override the default', () => {
  const stock: Stock = { code: 'ABC', group: 'US', source: source.id, start: source.start, end: source.end }
  const large = { ...source, id: 'large', count: 2000 }
  const hk = { ...stock, source: large.id, group: 'HK' as const }
  const bigger = { ...stock, source: large.id }
  const older = { ...bigger, end: '2024-01-03' }
  const longer = { ...stock, start: '2023-01-02' }
  const sources = new Map([source, large].map((d) => [d.id, d]))
  assert.deepEqual(stockList([older, stock], sources, ''), [stock])
  assert.deepEqual(stockList([stock, bigger], sources, ''), [bigger])
  assert.deepEqual(stockList([longer, bigger], sources, ''), [longer])
  assert.deepEqual(stockList([longer, hk], sources, ''), [longer, hk])
  assert.deepEqual(stockList([longer, bigger], sources, large.id), [bigger])
  assert.deepEqual(stockList([stock], sources, 'missing'), [])
  assert.equal(marketLabel(stock, { ...source, group: 'CN' }), 'A 股')
})

test('updating or removing a custom dataset invalidates previous results without changing the strategy ID', () => {
  const config = { dataset: source.id, code: 'score = close' } as Config
  const saved = { ...source, custom: true, revision: 'a' }
  const run = { config, source: saved } as RunView
  assert.equal(isStale(config, run, saved), false)
  assert.equal(isStale(config, run, { ...saved, revision: 'b' }), true)
  assert.equal(isStale(config, run), true)
})
