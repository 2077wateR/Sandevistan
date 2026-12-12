import assert from 'node:assert/strict'
import { test } from 'node:test'
import { marketCollections, marketCsv, matches, type Instrument } from '../src/marketData.ts'
import { datasetSelection, type Dataset } from '../src/model.ts'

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

test('expanded baskets keep the original IDs available without archiving unrelated data', () => {
  const original = { ...source, provider: 'Twelve Data', name: '亚洲市场 ETF', count: 4 }
  const expanded = { ...original, id: 'expanded', count: 6 }
  const china = { ...original, id: 'china', name: 'A 股 ETF' }
  const otherPeriod = { ...original, id: 'other', start: '2023-12-20' }
  const data = [original, source, china, expanded, otherPeriod]
  const { active, previous } = marketCollections(data)
  assert.deepEqual(active, [expanded, china, otherPeriod])
  assert.deepEqual(previous, [original])
  assert.equal(data[0], original)
  assert.deepEqual(marketCollections([original]).active, [original])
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
