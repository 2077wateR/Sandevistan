import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import { setLanguage } from '../src/i18n.ts'
import {
  metric,
  portfolioLabel,
  readStrategy,
  reportFields,
  reportLabel,
  strategyDatasets,
  strategyText,
  type Bootstrap,
  type Config,
} from '../src/model.ts'
import { strategyName, templateCode } from '../src/display.ts'
import { serviceText } from '../src/serviceText.ts'

afterEach(() => {
  setLanguage('zh-CN')
})
const cfg: Config = {
  name: 'MACD 金叉死叉',
  code: '# MACD 柱值\nhist = macd(close, 12, 26, 9)\nbuy = cross_up(hist, 0)\nsell = cross_down(hist, 0)\nstop_loss = loss',
  axes: [{ name: 'loss', values: [0, 0.05] }],
  mode: 'signals',
  topK: 10,
  rebalance: 1,
  feeBps: 3,
  lag: 1,
  dataset: 'demo',
  start: '2024-01-01',
  end: '2025-12-31',
}
test('entry and exit strategies preserve their mode, parameters, fees and code in JSON', () => {
  assert.deepEqual(readStrategy(strategyText(cfg)), cfg)
  assert.equal(portfolioLabel(cfg), '条件交易')
  assert.equal(metric('trade_count', 100), '100')
  assert.equal(metric('trade_win_rate', 0.201), '20.10%')
  assert.equal(metric('avg_hold_days', 1.25), '1.25')
  assert.equal(metric('payoff_ratio', null), '—')
  assert.equal(reportLabel('win_rate', 'signals'), '日胜率')
  assert.equal(reportFields('signals').length, 13)
  assert.equal(reportFields('signals').includes('ic_mean'), false)
  assert.equal(reportFields('signals').includes('avg_hold_days'), true)
  for (const mode of ['top_k', 'long_short'] as const) {
    assert.equal(reportFields(mode).length, 18)
    assert.equal(reportFields(mode).includes('trade_count'), false)
    assert.equal(reportFields(mode).includes('rank_valid_days'), true)
  }
})
test('signal editor exposes single stocks with sufficient prices only', () => {
  const a = { id: 'a', days: 12, count: 1, draft: true, fields: ['close'] }
  const info = {
    datasets: [{ id: 'others' }],
    draftDatasets: [a, { ...a, days: 2 }, { ...a, count: 0 }, { ...a, fields: [] }],
  } as unknown as Bootstrap
  assert.deepEqual(
    strategyDatasets(info, 'signals').map((d) => d.id),
    ['others', 'a'],
  )
  assert.deepEqual(strategyDatasets(info, 'top_k'), info.datasets)
})
test('signal labels, diagnostics and comments localize independently of the saved formula', () => {
  setLanguage('en-US')
  assert.equal(strategyName(cfg), 'MACD crossover')
  assert.equal(portfolioLabel(cfg), 'Signal trading')
  assert.match(serviceText('第 7 行 · 条件交易请分别输出 buy 和 sell，无需 score'), /buy and sell/)
  const displayed = templateCode(cfg.code, [{ ...cfg, mode: 'signals', description: '' }])
  assert.equal(displayed.split('\n').slice(1).join('\n'), cfg.code.split('\n').slice(1).join('\n'))
  assert.equal(displayed.split('\n')[0], '# MACD histogram')
})
