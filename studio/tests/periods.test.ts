import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  type Config,
  type Metrics,
  type PeriodResult,
  type Run,
  dataIssue,
  dateWindows,
  isStale,
  maxRanges,
  periodView,
  periodsCsv,
  rangeIssue,
  readStrategy,
  splitRange,
  strategyText,
} from '../src/model.ts'

const first = { start: '2024-02-29', end: '2024-03-31' }
const second = { start: '2024-04-01', end: '2024-06-19' }
const source = {
  id: 'demo',
  name: '模拟',
  count: 20,
  fields: ['close'],
  start: '2023-12-01',
  end: '2025-01-10',
  days: 290,
}
const config: Config = {
  name: '按季比较',
  dataset: source.id,
  start: first.start,
  end: second.end,
  code: 'score = close * k',
  axes: [{ name: 'k', values: [1, 2] }],
  mode: 'top_k',
  topK: 5,
  feeBps: 2,
  lag: 1,
  rebalance: 3,
}

test('calendar splits clip partial years and quarters without moving leap days', () => {
  assert.deepEqual(splitRange(config, 'quarter'), [first, second])
  assert.deepEqual(splitRange(source, 'year'), [
    { start: source.start, end: '2023-12-31' },
    { start: '2024-01-01', end: '2024-12-31' },
    { start: '2025-01-01', end: source.end },
  ])
  assert.deepEqual(splitRange({ start: '2023-09-29', end: '2024-01-02' }, 'quarter'), [
    { start: '2023-09-29', end: '2023-09-30' },
    { start: '2023-10-01', end: '2023-12-31' },
    { start: '2024-01-01', end: '2024-01-02' },
  ])
})

test('a comparison can overlap or precede the main period, with bounds and duplicates checked', () => {
  const prior = { start: '2023-12-01', end: '2024-01-09' }
  const cfg = { ...config, extraRanges: [first, prior] }
  assert.equal(rangeIssue(cfg, source), '')
  assert.deepEqual(dateWindows(cfg), [{ start: config.start, end: config.end }, first, prior])
  assert.match(rangeIssue({ ...config, extraRanges: [first, first] }), /时段 3与时段 2重复/)
  assert.match(rangeIssue({ ...config, extraRanges: [config] }), /与主时段重复/)
  assert.match(rangeIssue({ ...config, extraRanges: [{ ...first, end: '' }] }), /补全时段 2/)
  assert.match(rangeIssue({ ...config, extraRanges: [{ ...first, end: first.start }] }), /早于/)
  assert.match(rangeIssue({ ...config, extraRanges: [{ ...prior, start: '2023-11-29' }] }, source), /超出/)
  assert.match(rangeIssue({ ...config, extraRanges: Array(maxRanges).fill(first) }), /最多/)
  const checked = { count: 2, fields: ['close'], warmup: 0, rangeIssue: '时段 3 交易日太少' }
  assert.equal(dataIssue(cfg, source, checked, false), checked.rangeIssue)
})

test('old strategies stay single-period and extra ranges keep their order through export, import and edits', () => {
  assert.deepEqual(readStrategy(strategyText(config)), config)
  const multi = { ...config, extraRanges: [first, second] }
  assert.deepEqual(readStrategy(strategyText(multi)), multi)
  const file = JSON.parse(strategyText(multi))
  file.config.extraRanges[0].rows = ['untrusted']
  assert.deepEqual(readStrategy(JSON.stringify(file)), multi)
  file.config.extraRanges = [null]
  assert.throws(() => readStrategy(JSON.stringify(file)), /时段/)
  const previous = { config: multi } as Run
  assert.equal(isStale(config, previous), true)
  assert.equal(isStale({ ...config, extraRanges: [second, first] }, previous), true)
  assert.equal(
    isStale({ ...config, extraRanges: [{ end: first.end, start: first.start }, second] }, previous),
    false,
  )
  assert.equal(isStale({ ...config, extraRanges: [] }, { config } as Run), false)
})

test('the selected report and CSV use each period’s actual dates and full-precision metrics', () => {
  const part = (day: string, total: number): PeriodResult => ({
    dates: [day, '2024-06-18'],
    baseDate: '2024-04-02',
    benchmark: { gain: [], draw: [], daily: [] },
    rows: [0, 1].map((id) => ({
      id,
      params: { k: id + 1 },
      metrics: { total: id ? null : total } as Metrics,
      curves: { gain: [], draw: [], daily: [], ic: [], rankIc: [], turnover: [] },
      periods: {},
    })),
  })
  const run = {
    config: { ...config, extraRanges: [second] },
    ...part('2024-04-05', 0.2),
    extraResults: [{ ...second, ...part('2024-04-03', -0.1234567890123) }],
  } as Run
  assert.equal(periodView(run, 0), run)
  assert.equal(periodView(run, 1).dates[0], '2024-04-03')
  assert.equal(periodView(run, 1).config, run.config)
  assert.equal(isStale(run.config, periodView(run, 1)), false)
  const lines = periodsCsv(run).split('\r\n')
  assert.equal(lines.length, 5)
  assert.ok(lines[0].startsWith('\ufeff"时段"'))
  assert.match(lines[0], /"param__k","total"/)
  assert.match(lines[2], /^"主时段".*"2","2","",/)
  assert.match(
    lines[3],
    /^"时段 2","2024-04-01","2024-06-19","2024-04-02","2024-06-18","2","1","1","-0.1234567890123",/,
  )
})
