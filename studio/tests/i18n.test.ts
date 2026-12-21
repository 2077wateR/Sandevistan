import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import { datasetName, nodeName, strategyName, templateCode } from '../src/display.ts'
import { getLocale, languages, setLanguage, tr } from '../src/i18n.ts'
import { messages } from '../src/messages.ts'
import { metricLabels, rangeLabel, type Dataset } from '../src/model.ts'
import { serviceMessages } from '../src/serviceMessages.ts'
import { localAnswer, serviceText } from '../src/serviceText.ts'

afterEach(() => {
  setLanguage('zh-CN')
})

test('every translation preserves the source parameters and contains finished text', () => {
  const slots = (s: string) => [...new Set([...s.matchAll(/\{(\d+)(?::s)?\}/g)].map((m) => m[1]))].sort()
  for (const catalog of [messages, serviceMessages]) {
    for (const [source, translations] of Object.entries(catalog)) {
      assert.equal(translations.length, languages.length - 1)
      for (const [index, text] of translations.entries()) {
        assert.ok(text.trim(), source)
        assert.deepEqual(slots(text), slots(source), source)
        if (index < 2) assert.doesNotMatch(text, /\p{Script=Han}/u, source)
      }
    }
  }
})

test('switching updates live labels, handles plurals and never interprets user text twice', () => {
  assert.equal(getLocale(), 'zh-CN')
  setLanguage('en-US')
  assert.equal(tr('{0} 组参数', 1), '1 parameter set')
  assert.equal(tr('{0} 组参数', 2), '2 parameter sets')
  assert.equal(tr('{0} · 副本', 'α {0} $&'), 'α {0} $& · Copy')
  assert.equal(rangeLabel(0), 'Main period')
  setLanguage('ko-KR')
  assert.equal(rangeLabel(0), '기본 기간')
  setLanguage('ja-JP')
  assert.equal(metricLabels.annual_return, '年率リターン')
  setLanguage('not-a-locale')
  assert.equal(getLocale(), 'zh-CN')
  assert.equal(tr('策略工作台'), '策略工作台')
})

test('only built-in labels and comments are localized, with unchanged executable lines', () => {
  const strategy = { name: '低波动策略', code: '# 日收益标准差\nscore = close', description: '', axes: [] }
  const data: Dataset = {
    id: 'demo',
    name: '模拟市场',
    fields: ['close'],
    start: '2023-04-01',
    end: '2023-05-01',
    count: 2,
    days: 21,
  }
  const custom = strategy.code + '\n# 自分の注釈 {1}'
  setLanguage('en-US')
  assert.equal(datasetName(data), 'Simulated market')
  assert.equal(datasetName({ ...data, id: 'csv-custom' }), '模拟市场')
  assert.equal(strategyName(strategy), 'Low volatility')
  assert.equal(strategyName({ ...strategy, name: '用户策略' }), '用户策略')
  assert.equal(templateCode(strategy.code, [strategy]), '# Daily return standard deviation\nscore = close')
  assert.equal(templateCode(custom, [strategy]), custom)
  assert.equal(nodeName('本机 + 用户节点'), 'Local + 用户节点')
  setLanguage('zh-CN')
  assert.equal(templateCode(strategy.code, [strategy]), strategy.code)
})

test('each API message matches its full template and preserves inserted values', () => {
  const sample = (s: string) =>
    s.replace(/\{(\d+)(:s)?\}/g, (_, n, plural) => (plural ? 's' : String(42 + Number(n))))
  for (const [index, lang] of languages.slice(1).entries()) {
    setLanguage(lang.value)
    for (const [source, translations] of Object.entries(serviceMessages)) {
      assert.equal(serviceText(sample(source)), sample(translations[index]), source)
    }
  }
})

test('nested diagnostics, progress and local suggestions use the selected language', () => {
  setLanguage('en-US')
  assert.equal(
    serviceText('第 2 行 · 未定义 foo，请先赋值或在参数网格中添加'),
    'Line 2 · Undefined name foo. Assign it first or add it to the grid.',
  )
  assert.equal(serviceText('时段 2/3 · 正在对齐行情'), 'Period 2/3 · Aligning market data')
  assert.equal(serviceText('请选择完整的时段 2 的起止日期'), 'Period 2 · Select both start and end dates.')
  assert.equal(serviceText('外部消息 {0}'), '外部消息 {0}')
  assert.equal(serviceText('constructor'), 'constructor')
  assert.match(serviceText('找不到远端目录 /本机/{0}，请编辑节点并填写实际项目路径。'), /\/本机\/\{0\}/)
  const report =
    '《我的组合》组合 #2，2024-01-01 至 2025-01-01，共 250 个结算日。\n累计收益 1.23%，同期等权基准 1.10%。年化收益 1.24%，夏普比率 无有效值。'
  assert.equal(
    localAnswer(report),
    '“我的组合” · Set #2 · 2024-01-01 to 2025-01-01 · 250 settlement days.\nCumulative return 1.23% vs. 1.10% for the equal-weight benchmark. Annualized return 1.24%, Sharpe ratio N/A.',
  )
  assert.equal(localAnswer('abs · 绝对值'), 'abs · Absolute value')
  setLanguage('ko-KR')
  assert.equal(serviceText('CSV 最多支持 20 万行'), 'CSV 파일은 최대 200,000행까지 지원합니다.')
  setLanguage('ja-JP')
  assert.equal(serviceText('正在启动 GPU 进程'), 'GPU プロセスを起動中')
})
