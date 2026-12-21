import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  countGrid,
  parseValues,
  rangeValues,
  csvText,
  metric,
  isStale,
  dataIssue,
  type Config,
  type Run,
} from '../src/model.ts'

test('grids count complete Cartesian products and preserve decimal steps', () => {
  assert.equal(countGrid([]), 1)
  const axes = [
    { name: 'w', values: parseValues('5, 10， 20') },
    { name: 'weight', values: rangeValues('0.1', '0.4', '0.1') },
  ]
  assert.deepEqual(axes[1].values, [0.1, 0.2, 0.3, 0.4])
  assert.equal(countGrid(axes), 12)
  assert.deepEqual(parseValues('-2，.5  1e-3'), [-2, 0.5, 0.001])
})
test('invalid grids fail before saving', () => {
  for (const text of ['', '3,3', '1, x', 'NaN', '1e1000', '2,0x10']) assert.throws(() => parseValues(text))
  for (const args of [
    ['0', '255', '0'],
    ['1', '20', '-1'],
    ['5', '3', '1'],
    ['0', '256', '1'],
  ])
    assert.throws(() => rangeValues(args[0], args[1], args[2]))
})
test('display rounds only at presentation; drawdown is rendered as a loss', () => {
  assert.equal(metric('max_drawdown', 0.125), '-12.50%')
  assert.equal(metric('annual_return', 0), '0.00%')
  assert.equal(metric('ic_mean', null), '—')
  assert.equal(metric('sharpe', 0), '0.00')
})
test('CSV keeps raw values, includes a BOM, and quotes textual formulas safely', () => {
  const csv = csvText([
    ['=cmd', -0.123456789123, null, 'a"b'],
    ['字段', 'hello,world'],
  ])
  assert.equal(csv, '\ufeff"\'=cmd","-0.123456789123","","a""b"\r\n"字段","hello,world"')
})
test('draft changes invalidate a report while renaming leaves the numbers valid', () => {
  const config = { name: '策略', code: 'score = close' } as Config
  const previous = { config } as Run
  assert.equal(isStale({ ...config, name: '新名字' }, previous), false)
  assert.equal(isStale({ ...config, code: 'score = open' }, previous), true)
})

test('missing data, unavailable fields and imported data on remote are blocked in advance', () => {
  const cfg = {
    dataset: 'csv-1',
    mode: 'long_short',
    lag: 1,
    start: '2025-01-03',
    end: '2025-01-07',
  } as Config
  const data = {
    id: 'csv-1',
    name: '本地',
    count: 3,
    days: 3,
    start: cfg.start,
    end: cfg.end,
    fields: ['close'],
  }
  const result = { warmup: 5, fields: ['close'], count: 1 }
  assert.match(dataIssue(cfg, data, result, false), /9 个交易日/)
  assert.match(dataIssue(cfg, data, { ...result, fields: ['close', 'volume'] }, false), /volume/)
  assert.match(dataIssue(cfg, undefined, result, false), /不可用/)
  assert.match(dataIssue(cfg, data, result, true), /CSV/)
  assert.match(dataIssue(cfg, data, result, true, true), /CSV/)
  const builtin = { ...cfg, dataset: 'demo' }
  assert.equal(dataIssue(builtin, undefined, result, true), '')
  assert.match(dataIssue(builtin, undefined, result, true, true), /不可用/)
  assert.match(dataIssue(builtin, data, result, true, true), /9 个交易日/)
  assert.match(dataIssue(builtin, { ...data, count: 8193 }, result, true, true), /8192/)
  assert.equal(dataIssue(cfg, { ...data, days: 20 }, result, false), '')
})
