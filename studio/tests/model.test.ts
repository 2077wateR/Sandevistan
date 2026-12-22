import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  countGrid,
  parseValues,
  rangeValues,
  csvText,
  metric,
  isStale,
  readStrategy,
  strategyText,
  selectionIssue,
  portfolioLabel,
  dataIssue,
  distinctCards,
  jobPayload,
  type Choice,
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
test('a streamed grid counts only the axes and respects the server axis budget', () => {
  const values = rangeValues('1', '100', '1', 4096)
  const weights = rangeValues('0.1', '0.9', '0.01', 4096)
  assert.equal(weights.at(-1), 0.9)
  assert.equal(
    countGrid([
      { name: 'window', values },
      { name: 'period', values },
      { name: 'weight', values: weights },
    ]),
    810000,
  )
  assert.equal(rangeValues('1', '4096', '1', 4096).length, 4096)
  assert.throws(() => rangeValues('1', '4097', '1', 4096))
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
test('the benchmark setting survives strategy export and controls report freshness', () => {
  const legacy = { name: '旧策略', axes: [] } as unknown as Config
  const disabled = { ...legacy, useBenchmark: false }
  assert.equal(readStrategy(strategyText(disabled)).useBenchmark, false)
  assert.equal(isStale({ ...legacy, useBenchmark: true }, { config: legacy } as Run), false)
  assert.equal(isStale(disabled, { config: legacy } as Run), true)
  const invalid = JSON.parse(strategyText(disabled))
  invalid.config.useBenchmark = 'false'
  assert.throws(() => readStrategy(JSON.stringify(invalid)), /对照基准/)
})

test('missing and explicit zero rates are equivalent for new reports and differ from older automatic rates', () => {
  const config = { name: '策略', axes: [] } as unknown as Config
  const zero = { ...config, riskFreeCurve: 'zero' } as const
  const auto = { ...config, riskFreeCurve: 'auto' } as const
  const report = { config, riskFree: { annualRate: 0, reason: 'zero' } } as Run
  const legacy = {
    config,
    riskFree: { annualRate: 0.02, currency: 'CNY', date: '2025-01-02', tenor: '1M' },
  } as Run
  assert.equal(readStrategy(strategyText(zero)).riskFreeCurve, 'zero')
  assert.equal(readStrategy(strategyText(auto)).riskFreeCurve, 'zero')
  assert.equal(isStale(zero, report), false)
  assert.equal(isStale(auto, report), false)
  assert.equal(isStale(zero, { ...report, config: auto }), false)
  assert.equal(isStale(config, legacy), true)
  assert.equal(isStale(auto, legacy), false)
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
  assert.match(dataIssue(builtin, undefined, result, true, false, true), /不可用/)
  assert.match(dataIssue(builtin, undefined, result, true, true), /不可用/)
  assert.match(dataIssue(builtin, data, result, true, true), /9 个交易日/)
  assert.match(dataIssue(builtin, { ...data, count: 8193 }, result, true, true), /8192/)
  assert.equal(dataIssue(cfg, { ...data, days: 20 }, result, false), '')
})

test('multi-GPU requests always use auto, independent of cache consent, single targets stay compatible', () => {
  const local: Choice = { gpu: { name: 'GPU', index: 0, uuid: 'Abc', available: true, capability: '8.0' } }
  const alias: Choice = {
    gpu: { ...local.gpu, uuid: 'abc' },
    node: {
      id: 'lab',
      name: 'Lab',
      host: 'lab.invalid',
      port: 22,
      root: '',
      auth: 'key',
      hasPassword: false,
    },
  }
  const second = { gpu: { ...local.gpu, index: 1, uuid: 'def' } }
  const cfg = { dataset: 'demo' } as Config
  assert.deepEqual(distinctCards([local, second, alias]), [local, second])
  assert.deepEqual(distinctCards([alias, local, second]), [alias, second])
  assert.throws(() => jobPayload(cfg, [local, alias]))
  assert.deepEqual(jobPayload(cfg, [local]), { config: cfg, ordinal: 0, uuid: 'Abc' })
  assert.deepEqual(jobPayload(cfg, [local], { cache: true }), jobPayload(cfg, [local]))
  assert.deepEqual(jobPayload(cfg, [second, local]), {
    config: cfg,
    scheduling: 'auto',
    devices: [
      { ordinal: 1, uuid: 'def' },
      { ordinal: 0, uuid: 'Abc' },
    ],
  })
  const options = { cache: true }
  const packaged = { ...alias, gpu: { ...alias.gpu, uuid: 'xyz', usePackage: true } }
  const remote = { node: 'lab', ordinal: 0, uuid: 'xyz', confirmHost: 'lab.invalid', confirmPort: 22 }
  assert.deepEqual(jobPayload(cfg, [packaged]), { config: cfg, ...remote, confirmPackage: 'demo' })
  assert.deepEqual(jobPayload(cfg, [packaged], options), {
    config: cfg,
    ...remote,
    confirmPackage: 'demo',
    confirmCache: 'demo',
  })
  assert.deepEqual(jobPayload(cfg, [local, packaged], options), {
    config: cfg,
    scheduling: 'auto',
    devices: [
      { ordinal: 0, uuid: 'Abc' },
      { ...remote, confirmPackage: 'demo', confirmCache: 'demo' },
    ],
  })
  const installed = { ...packaged, gpu: { ...packaged.gpu, usePackage: false } }
  for (const selected of [
    [local, packaged],
    [local, installed],
    [alias, packaged],
    [second, local],
  ]) {
    const request = jobPayload(cfg, selected)
    assert.ok('scheduling' in request && request.scheduling === 'auto')
    assert.ok(request.devices.every((d) => !('confirmCache' in d)))
  }
  assert.deepEqual(jobPayload(cfg, [local, installed], options), jobPayload(cfg, [local, installed]))
  assert.deepEqual(jobPayload(cfg, [second, local], options), jobPayload(cfg, [second, local]))
})

test('custom tail percentages round-trip, invalidate only relevant reports and reject overlap', () => {
  const legacy = {
    name: '旧策略',
    code: 'close',
    axes: [],
    start: '2024-01-01',
    end: '2024-12-31',
    dataset: 'demo',
    mode: 'long_short',
    feeBps: 3,
    lag: 1,
    rebalance: 5,
    topK: 10,
  } as Config
  const custom = { ...legacy, longPct: 12.5, shortPct: 7.25 }
  assert.equal(portfolioLabel(legacy), '做多前 20% · 做空后 20%')
  assert.equal(portfolioLabel(custom), '做多前 12.5% · 做空后 7.25%')
  assert.deepEqual(readStrategy(strategyText(custom)), custom)
  assert.deepEqual(readStrategy(strategyText(legacy)), legacy)
  assert.equal(isStale({ ...legacy, longPct: 20, shortPct: 20 }, { config: legacy } as Run), false)
  assert.equal(isStale({ ...legacy, longPct: 12.5 }, { config: legacy } as Run), true)
  assert.equal(isStale({ ...legacy, shortPct: 7.25 }, { config: legacy } as Run), true)
  const top = { ...legacy, mode: 'top_k' } as Config
  assert.equal(isStale({ ...top, shortPct: 12 }, { config: top } as Run), false)
  assert.equal(selectionIssue({ longPct: 67.33, shortPct: 32.67 }), '')
  assert.throws(() => readStrategy(strategyText({ ...custom, shortPct: 87.51 })), /100%/)
  for (const longPct of [null, NaN, '20', -1, 0.001, 100, 29.555]) {
    const doc = JSON.parse(strategyText(custom))
    doc.config.longPct = longPct
    assert.throws(() => readStrategy(JSON.stringify(doc)), /做多/)
  }
})
