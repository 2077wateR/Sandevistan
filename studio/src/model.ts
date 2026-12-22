import { tr, locale, listSeparator } from './i18n.ts'
import { strategyName } from './display.ts'
import { serviceText } from './serviceText.ts'
export type Axis = { name: string; values: number[] }
type StrategySource = {
  name: string
  code: string
  axes: Axis[]
}
type RegisteredStrategy = { strategyId: string; runtimePeriods: boolean; warmupBars: number }
export type Template = StrategySource & { description: string; mode?: 'signals' }
export type LibraryStrategy = StrategySource & RegisteredStrategy & { description: string }
export type DateWindow = { start: string; end: string }
export type RiskFreeCurve = DateWindow & { id: `curve-${string}`; name: string }
export const defaultRiskFreeCurve = 'zero'
export type RiskFreeCurveId = typeof defaultRiskFreeCurve | 'auto' | 'CNY' | 'USD' | RiskFreeCurve['id']
export function configuredRiskFreeCurve(curve?: RiskFreeCurveId) {
  return curve === 'auto' ? defaultRiskFreeCurve : (curve ?? defaultRiskFreeCurve)
}
export type Config = StrategySource &
  Partial<RegisteredStrategy> &
  DateWindow & {
    dataset: string
    extraRanges?: DateWindow[]
    mode: 'top_k' | 'long_short' | 'signals'
    longPct?: number
    shortPct?: number
    lag: 0 | 1
    topK: number
    feeBps: number
    rebalance: number
    useBenchmark?: boolean
    riskFreeCurve?: RiskFreeCurveId
  }
// Strategies and reports saved before configurable cutoffs used the outer fifths.
export const defaultTailPct = 20
type Selection = Pick<Config, 'longPct' | 'shortPct'>
type Execution = Selection & Pick<Config, 'mode' | 'topK' | 'rebalance'>

export function editableStrategy(config: Config): Config {
  if (
    config.strategyId ||
    (config.mode !== 'top_k' && config.mode !== 'long_short') ||
    typeof config.code !== 'string' ||
    !config.code.trim() ||
    /(?:^|;)[ \t]*portfolio\s*=/m.test(config.code) ||
    config.axes.some((axis) => axis.name === 'portfolio') ||
    config.code.split('\n').length >= 32
  )
    return config
  const args =
    config.mode === 'top_k'
      ? `long_top_k(k=${config.topK}`
      : `long_short(long_pct=${((config.longPct ?? defaultTailPct) / 100).toFixed(4)}, short_pct=${((config.shortPct ?? defaultTailPct) / 100).toFixed(4)}`
  const code = `${config.code.trimEnd()}\n\nportfolio = ${args}, rebalance_every=${config.rebalance})`
  return code.length <= 4096 ? { ...config, code } : config
}

export function changeStrategy(config: Config, changes: Partial<Config>): Config {
  const next = { ...config, ...changes }
  if (config.strategyId && !changes.strategyId && (next.code !== config.code || next.mode === 'signals'))
    return { ...next, strategyId: undefined, runtimePeriods: undefined, warmupBars: undefined }
  return next
}

export function portfolioLabel(cfg: Selection & Pick<Config, 'mode' | 'topK'>) {
  if (cfg.mode === 'signals') return tr('条件交易')
  return cfg.mode === 'top_k'
    ? 'Top ' + cfg.topK
    : tr('做多前 {0}% · 做空后 {1}%', cfg.longPct ?? defaultTailPct, cfg.shortPct ?? defaultTailPct)
}
export function selectionIssue({ longPct = defaultTailPct, shortPct = defaultTailPct }: Selection) {
  if (
    [longPct, shortPct].some(
      (n) => !Number.isFinite(n) || n < 0.01 || n > 99.99 || Number(n.toFixed(2)) !== n,
    )
  )
    return serviceText('做多和做空比例均须在 0.01% 至 99.99% 之间，最多两位小数')
  return Math.round(longPct * 100) + Math.round(shortPct * 100) > 10000
    ? serviceText('做多和做空比例之和不能超过 100%')
    : ''
}
export type MarketGroup = 'CN' | 'US' | 'HK' | 'ETF' | 'other'
export type Dataset = {
  group?: MarketGroup
  id: string
  name: string
  start: string
  end: string
  count: number
  days: number
  fields: string[]
  rows?: number
  provider?: string
  asOf?: string
  supersedes?: string[]
  format?: 'csv' | 'parquet'
  custom?: boolean
  draft?: boolean
  revision?: string
}
// Pinned strategies continue to use their exact input instead of silently
// switching to the new universe or trading calendar.
export function availableDatasets(datasets: Dataset[], selected?: string) {
  const replaced = new Set(datasets.flatMap((d) => (d.provider && !d.draft ? (d.supersedes ?? []) : [])))
  return datasets.filter((d) => !d.provider || !replaced.has(d.id) || d.id === selected)
}
export const singleInstrument = (d: Dataset) => d.count === 1 && d.days >= 3 && d.fields.includes('close')
export const usableDataset = (d: Dataset, mode: Config['mode']) =>
  !d.draft || (mode === 'signals' && singleInstrument(d))
export function strategyDatasets(info: Bootstrap, mode: Config['mode']) {
  return mode === 'signals'
    ? [...info.datasets, ...(info.draftDatasets ?? []).filter(singleInstrument)]
    : info.datasets
}
export function datasetSelection(d: Dataset, topK: number): Partial<Config> {
  return { dataset: d.id, start: d.start, end: d.end, extraRanges: undefined, topK: Math.min(topK, d.count) }
}
export type GPU = {
  index: number
  name: string
  uuid: string
  available: boolean
  total?: number
  used?: number
  temperature?: number
  utilization?: number
  driver?: string
  capability: string
  monitorId?: string
  probeWarning?: string
  projectIssue?: string
  usePackage?: boolean
}
export type NodeConfig = {
  id: string
  name: string
  host: string
  port: number
  root: string
  autoPrepare?: boolean
  platform?: 'linux' | 'windows'
  auth: 'key' | 'password'
  rememberPassword?: boolean
  hasPassword: boolean
}
export const needsPassword = (node: NodeConfig) => node.auth === 'password' && !node.hasPassword
export const autoPrepare = (node: NodeConfig) =>
  node.autoPrepare ?? (!node.root || node.root === '/opt/Sandevistan')
export const nodePlatform = (node: NodeConfig) =>
  node.platform ?? (/^[a-z]:[\\/]/i.test(node.root) ? 'windows' : 'linux')
export const platformName = (node: NodeConfig) => (nodePlatform(node) === 'windows' ? 'Windows' : 'Linux')
export const confirmPlatform = (node: NodeConfig) =>
  autoPrepare(node) && nodePlatform(node) === 'windows' ? { confirmPlatform: 'windows' } : {}
export type Devices = { cards: GPU[]; cuda: string | null; error: string | null }
export type Choice = { gpu: GPU; node?: NodeConfig }
// Jobs started by other clients can still report either scheduling policy.
type MultiPolicy = 'auto' | 'guided'
export const policyName = (mode: MultiPolicy) => (mode === 'auto' ? tr('智能多卡') : tr('强制多卡'))
export type DeviceWork = {
  node: string | null
  ordinal: number
  done: number
  total: number
  phase?: 'starting' | 'probe' | 'running' | 'retired' | 'idle'
  probeCount?: number
  probeSeconds?: number
  readySeconds?: number
  samples?: number
  rate?: number
}
export function deviceSpeed(d: DeviceWork) {
  if (d.phase === 'starting') return serviceText('正在校验或创建远端运行包')
  if (d.phase === 'probe') return tr('首批实测中 · {0} 组', d.probeCount ?? 0)
  if (d.rate === undefined) return ''
  const speed = tr('{0} 组/秒', d.rate.toLocaleString(locale, { maximumFractionDigits: d.rate < 1 ? 3 : 1 }))
  return d.phase === 'retired' ? speed + ' · ' + tr('已停止派发') : speed
}
export type TransferStats = {
  sent: number
  received: number
  panelBytes: number
  panelUploaded: number
  kernelBytes: number
  kernelUploaded: number
  cacheRequested: boolean
  cacheEnabled: boolean
  hits: number
  patches: number
  misses: number
  unsaved: number
  residentBytes?: number
  residentPrograms?: number
  dailyBytes?: number
  dailyVersion?: string
  remoteFactors?: number
  localFactors?: number
}
type Routing = {
  mode?: MultiPolicy
  live?: boolean
  probe?: number
  dispatch?: 'guided' | 'single'
  reason: string
  selected: number
  used: number
  remote: number
  measured: number
}
export type DeviceResult = DeviceWork & {
  device: string
  seconds: number
  packageReused?: boolean
  transfer?: TransferStats
}
export type Job = {
  kind?: 'mining'
  startedAt?: number
  revision?: number
  calls?: number
  id: string
  name: string
  done: number
  total: number
  message: string
  state: 'running' | 'cancelled' | 'done' | 'error' | 'paused'
  stream?: boolean
  pausing?: boolean
  restored?: number
  counts?: number[]
  devices?: (DeviceWork & { message: string })[]
  scheduling?: Routing
}
export type Metric = number | null
export const metricLabels = {
  get total() {
    return tr('累计收益')
  },
  get annual_return() {
    return tr('年化收益')
  },
  get sharpe() {
    return tr('夏普比率')
  },
  get max_drawdown() {
    return tr('最大回撤')
  },
  get win_rate() {
    return tr('胜率')
  },
  get annual_vol() {
    return tr('年化波动率')
  },
  get calmar() {
    return tr('卡玛比率')
  },
  get avg_turnover() {
    return tr('日均换手率')
  },
  get trade_count() {
    return tr('平仓笔数')
  },
  get trade_win_rate() {
    return tr('交易胜率')
  },
  get payoff_ratio() {
    return tr('盈亏比')
  },
  get avg_hold_days() {
    return tr('平均持仓天数')
  },
  get open_positions() {
    return tr('期末持仓数')
  },
  get ic_mean() {
    return tr('平均 IC')
  },
  icir: 'ICIR',
  get ic_std() {
    return tr('IC 标准差')
  },
  get ic_win_rate() {
    return tr('IC 胜率')
  },
  get valid_days() {
    return tr('有效天数')
  },
  rank_ic_mean: 'Rank IC',
  rank_icir: 'Rank ICIR',
  get rank_ic_std() {
    return tr('Rank IC 标准差')
  },
  get rank_ic_win_rate() {
    return tr('Rank IC 胜率')
  },
  get rank_valid_days() {
    return tr('有效排名天数')
  },
}
export type Field = keyof typeof metricLabels
export type Metrics = Record<Field, Metric>
export const signalFields: Field[] = [
  'trade_count',
  'trade_win_rate',
  'payoff_ratio',
  'avg_hold_days',
  'open_positions',
]
export const signalGrid: Field[] = ['total', 'annual_return', 'sharpe', 'max_drawdown', ...signalFields]
export function reportFields(mode: Config['mode']) {
  const fields = Object.keys(metricLabels) as Field[]
  if (mode !== 'signals') return fields.filter((k) => !signalFields.includes(k))
  return fields.filter((k) => !k.includes('ic') && !['valid_days', 'rank_valid_days'].includes(k))
}
export function reportLabel(field: Field, mode: Config['mode']) {
  return field === 'win_rate' && mode === 'signals' ? tr('日胜率') : metricLabels[field]
}
export type Mode = 'gain' | 'draw' | 'daily' | 'ic' | 'rankIc' | 'turnover'
export type Brief = {
  id: number
  params: Record<string, number>
  metrics: Metrics
  preview?: Metric[]
}
export type Row = Brief & {
  curves: Record<Mode, Metric[]>
  periods: Record<string, number>
}
type ReportBase = {
  stream?: boolean
  state?: 'paused' | 'running' | 'done'
  paged?: boolean
  done?: number
  total?: number
  counts?: number[]
  restored?: number
  count?: number
  bestId?: number | null
  mining?: {
    engine?: string
    studyId: string
    factor: string
    objective: Field
    rank: number
    passed: boolean
  }
  id: string
  time: string
  seconds: number
  config: Config
  source: Dataset
  node: string | null
  device: string
  devices?: DeviceResult[]
  scheduling?: Routing
  transfer?: TransferStats
}
export type Summary = ReportBase & { best: Metrics; params: Record<string, number>; count: number }
export type PeriodResult<R extends Brief = Row> = {
  dates: string[]
  baseDate: string
  benchmark: Record<'gain' | 'draw' | 'daily', number[]> | null
  riskFree?:
    | { annualRate: number; currency: 'CNY' | 'USD'; date: string; tenor: string }
    | { annualRate: number; curveName: string; date: string; tenor?: string }
    | { annualRate: 0; reason: 'zero' }
    | { annualRate: 0; reason: 'market' | 'coverage'; curveName?: string; currency?: 'CNY' | 'USD' }
  rows: R[]
}
export type Run<R extends Brief = Row> = ReportBase &
  PeriodResult<R> & {
    ordinal: number
    extraResults?: (DateWindow & PeriodResult<R>)[]
  }
export type RunView = Run<Row | Brief>
export type AiOptions = {
  local: boolean
  source: 'none' | 'env' | 'saved'
  baseUrl: string
  model: string
  hasKey: boolean
  hasEnv: boolean
  version: string
  error: string
}
export type Bootstrap = {
  defaults: Config
  nodes: NodeConfig[]
  templates: Template[]
  worldAlpha?: LibraryStrategy[]
  datasets: Dataset[]
  draftDatasets?: Dataset[]
  riskFreeCurves?: RiskFreeCurve[]
  fields: string[]
  functions: Record<string, [string, string]>
  limit: number
  streamLimit?: number
  axisLimit?: number
  history: Summary[]
  job: Job | null
  ai: AiOptions
}
export type Check = {
  count: number
  warmup: number
  fields: string[]
  strategy?: Execution
  rangeIssue?: string
  rangeDays?: number[]
}
export type Saved = { id: string; config: Config; updated: number; runId?: string; star?: boolean }
export type Page = 'work' | 'library' | 'database' | 'history' | 'devices'
export type DialogName =
  | 'settings'
  | 'dates'
  | 'grid'
  | 'operators'
  | 'templates'
  | 'name'
  | 'new'
  | 'editor'
  | 'chart'
  | 'ai'
  | 'node'
  | 'run'
  | 'help'
  | 'pick'
  | 'more'
  | 'devices'
  | 'data'
export type Tab = 'grid' | 'ranges' | 'heat' | 'ic' | 'trades' | 'months' | 'days'
export type Proposal = {
  text: string
  tool?: import('./mining.ts').ChatTool
  trace?: {
    contextMs: number
    answerMs: number
    planned?: boolean
    validationMs?: number
    rowId?: number
    skill?: import('./mining.ts').SkillName
    modelCalls?: number
    historyTurns?: number
    inspected?: boolean
  }
  target?:
    | 'heat'
    | 'history'
    | 'devices'
    | 'run'
    | 'draw'
    | 'operators'
    | 'export'
    | 'select'
    | 'grid'
    | 'settings'
    | 'ic'
    | 'trades'
  rowId?: number
  patch?: Partial<Config>
  new?: boolean
}

export const countGrid = (axes: Axis[]) => axes.reduce((n, a) => n * a.values.length, 1)
export const maxRanges = 32
export const dateWindows = ({ start, end, extraRanges = [] }: Config): DateWindow[] => [
  { start, end },
  ...extraRanges,
]
export const rangeLabel = (index: number) => (index === 0 ? tr('主时段') : tr('时段 {0}', index + 1))
export const rangeText = (range: DateWindow) => tr('{0} 至 {1}', range.start, range.end)
export function rangeIssue(cfg: Config, source?: Dataset) {
  const ranges = dateWindows(cfg)
  if (ranges.length > maxRanges) return tr('含主时段最多可设置 {0} 段', maxRanges)
  for (const [i, { start, end }] of ranges.entries()) {
    const name = rangeLabel(i)
    if (!start || !end) return tr('请补全{0}的起止日期', name)
    if (start >= end) return tr('{0}的开始日期应早于结束日期', name)
    if (source && (start < source.start || end > source.end))
      return tr('{0}超出可用行情区间 {1}，请调整日期。', name, rangeText(source))
    const previous = ranges.findIndex((r) => r.start === start && r.end === end)
    if (previous !== i) return tr('{0}与{1}重复，请调整或移除', name, rangeLabel(previous))
  }
  return ''
}

// Split at calendar boundaries. ISO days stay as strings so no UTC conversion can move an endpoint.
export function splitRange({ start, end }: DateWindow, by: 'year' | 'quarter') {
  const result: DateWindow[] = []
  const bounds = by === 'year' ? ['12-31'] : ['03-31', '06-30', '09-30', '12-31']
  for (let year = +start.slice(0, 4); year <= +end.slice(0, 4); year++) {
    const prefix = String(year).padStart(4, '0') + '-'
    for (const [index, last] of bounds.entries()) {
      const firstDay = prefix + ['01-01', '04-01', '07-01', '10-01'][index]
      const lastDay = prefix + last
      if (firstDay > end || lastDay < start) continue
      result.push({ start: firstDay < start ? start : firstDay, end: lastDay > end ? end : lastDay })
    }
  }
  return result
}

export function periodView<R extends Brief>(run: Run<R>, index: number): Run<R> {
  const part = run.extraResults?.[index - 1]
  return part ? { ...run, ...part, riskFree: part.riskFree } : run
}

export const bestRow = (run: RunView) =>
  run.rows.reduce((a, b) => ((b.metrics.sharpe ?? -Infinity) > (a.metrics.sharpe ?? -Infinity) ? b : a))
export const num = (value: Metric, digits = 2) =>
  value === null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
export function pct(v: Metric, sign = false, digits = 2) {
  return v == null || !Number.isFinite(v) ? '—' : (sign && v > 0 ? '+' : '') + (v * 100).toFixed(digits) + '%'
}
export function metric(field: Field, value: Metric) {
  if (value == null || !Number.isFinite(value)) return '—'
  if (field === 'avg_hold_days') return num(value, 2)
  if (field === 'open_positions' || field === 'trade_count') return num(value, 0)
  if (field === 'max_drawdown') return pct(-value)
  if (
    ['win_rate', 'trade_win_rate', 'avg_turnover', 'annual_vol', 'ic_win_rate', 'rank_ic_win_rate'].includes(
      field,
    )
  )
    return pct(value)
  if (field === 'total' || field === 'annual_return') return pct(value, true)
  return num(value, field.includes('days') ? 0 : field.includes('ic') ? 4 : 2)
}
export const tone = (n: Metric) => (n == null || !n ? '' : n > 0 ? 'positive' : 'negative')
export const colorOf = (key: Field, value: Metric) =>
  key === 'max_drawdown' && value ? 'negative' : ['total', 'annual_return'].includes(key) ? tone(value) : ''
export const when = (text: string | number) =>
  new Date(text).toLocaleString(locale, {
    month: '2-digit',
    day: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
export const cardName = (name: string) =>
  name.replace(/^NVIDIA (?:GeForce )?/, '').replace(/ (?:Laptop )?GPU$/, '')
export const idLabel = (id: number) => String(id + 1).padStart(2, '0')
export const keyOf = (choice: Choice) =>
  [choice.node?.id || 'local', choice.gpu.uuid || choice.gpu.index].join(':')

export const physicalKey = (choice: Choice) => choice.gpu.uuid?.toLowerCase() || keyOf(choice)

export function distinctCards(cards: Choice[]) {
  const seen = new Set<string>()
  return cards.filter((c) => {
    const id = physicalKey(c)
    if (seen.has(id)) return false
    seen.add(id)
    return true
  })
}

export function byteSize(bytes: number) {
  if (bytes < 1000) return bytes + ' B'
  if (bytes < 1e6) return (bytes / 1000).toFixed(2) + ' KB'
  if (bytes < 1e9) return (bytes / 1e6).toFixed(2) + ' MB'
  return (bytes / 1e9).toFixed(2) + ' GB'
}

export type TransferOptions = { cache: boolean; replicas?: Record<string, string> }
export const noTransferOptions: TransferOptions = { cache: false }

export function jobPayload(config: Config, cards: Choice[], options = noTransferOptions) {
  if (!cards.length || distinctCards(cards).length !== cards.length) throw Error(tr('请选择不同的可用显卡'))
  const devices = cards.map(({ node, gpu }) => ({
    ordinal: gpu.index,
    uuid: gpu.uuid,
    ...(node
      ? {
          node: node.id,
          confirmHost: node.host,
          confirmPort: node.port,
          ...confirmPlatform(node),
          ...(gpu.usePackage ? { confirmPackage: config.dataset } : {}),
          ...(gpu.usePackage && options.cache ? { confirmCache: config.dataset } : {}),
          ...(gpu.usePackage && options.replicas?.[node.id]
            ? { confirmReplica: options.replicas[node.id] }
            : {}),
        }
      : {}),
  }))
  if (devices.length === 1) return { config, ...devices[0] }
  return { config, devices, scheduling: 'auto' as const }
}
export const paramsText = (p: Record<string, number>) =>
  Object.entries(p)
    .map(([k, v]) => k + ' = ' + v)
    .join('  ·  ') || tr('固定因子')
export const errorText = (e: unknown) => (e instanceof Error ? e.message : tr('操作失败，请重试'))
export const message = (e: unknown) => serviceText(errorText(e))
export function isStale(cfg: Config, run: RunView, source?: Dataset) {
  const { config, riskFree } = run
  // Historical reports can contain a rate selected by the previous automatic policy.
  const savedCurve =
    riskFree && 'reason' in riskFree && riskFree.reason === 'zero'
      ? defaultRiskFreeCurve
      : (config.riskFreeCurve ?? (riskFree ? 'auto' : defaultRiskFreeCurve))
  const configuredCurve =
    cfg.riskFreeCurve === 'auto' && savedCurve === 'auto'
      ? 'auto'
      : configuredRiskFreeCurve(cfg.riskFreeCurve)
  const settings = ['dataset', 'start', 'end', 'mode', 'rebalance', 'feeBps', 'lag', 'strategyId'] as const
  return (
    run.source?.revision !== source?.revision ||
    settings.some((key) => cfg[key] !== config[key]) ||
    editableStrategy(cfg).code !== editableStrategy(config).code ||
    (cfg.mode === 'top_k' && cfg.topK !== config.topK) ||
    (cfg.useBenchmark ?? true) !== (config.useBenchmark ?? true) ||
    (cfg.runtimePeriods ?? false) !== (config.runtimePeriods ?? false) ||
    (cfg.warmupBars ?? 0) !== (config.warmupBars ?? 0) ||
    configuredCurve !== savedCurve ||
    (cfg.mode === 'long_short' &&
      ((cfg.longPct ?? defaultTailPct) !== (config.longPct ?? defaultTailPct) ||
        (cfg.shortPct ?? defaultTailPct) !== (config.shortPct ?? defaultTailPct))) ||
    (cfg.extraRanges?.length ?? 0) !== (config.extraRanges?.length ?? 0) ||
    cfg.extraRanges?.some((r, i) => {
      const saved = config.extraRanges?.[i]
      return r.start !== saved?.start || r.end !== saved?.end
    }) ||
    JSON.stringify(cfg.axes) !== JSON.stringify(config.axes)
  )
}
export function dataIssue(
  cfg: Config,
  source: Dataset | undefined,
  check: Check | null,
  remote: boolean,
  usePackage = false,
  needsLocalData = !remote || usePackage,
  allowReplica = false,
) {
  if (remote && cfg.dataset.startsWith('csv-') && !allowReplica)
    return tr('CSV、Parquet、下载行情和自建数据集仅支持本机显卡或已同步的自动准备节点。')
  if (!needsLocalData) return ''
  if (!source) return tr('当前策略引用的数据集不可用，请重新导入或选择其他行情。')
  if (usePackage && source.count > 8192) return tr('轻量运行包最多支持 8192 个标的，请缩小股票池。')
  const dates = rangeIssue(cfg, source)
  if (dates) return dates
  if (cfg.mode === 'top_k' && cfg.topK > source.count)
    return tr('持仓数量超出行情标的数量，请调低至 {0} 以内。', source.count)
  if (check) {
    if (check.rangeIssue) return serviceText(check.rangeIssue)
    const missing = check.fields.filter((k) => !source.fields.includes(k))
    if (missing.length) return tr('当前数据缺少 {0}，请更换行情或修改公式。', missing.join(listSeparator()))
    const minimum = check.warmup + cfg.lag + Number(check.fields.includes('returns')) + 3
    if (minimum > source.days)
      return tr('含预热和结算至少需要 {0} 个交易日，当前数据只有 {1} 日。', minimum, source.days)
  }
  return ''
}
export function parseValues(raw: string) {
  const parts = raw
    .trim()
    .split(/[\s，,、]+/)
    .filter(Boolean)
  if (
    !parts.length ||
    parts.some(
      (v) =>
        !/^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(v) ||
        !Number.isFinite(Number(v)) ||
        Math.abs(Number(v)) > 1e12,
    )
  )
    throw Error(tr('请输入以逗号或空格分隔的数值'))
  const values = parts.map(Number)
  if (values.length !== new Set(values).size) throw Error(tr('请移除重复的参数值'))
  return values
}
export function rangeValues(begin: string, end: string, step: string, limit = 256) {
  if (![begin, end, step].every((s) => s.trim() && Number.isFinite(+s)) || +step <= 0 || +begin > +end)
    throw Error(tr('结束值应不小于起始值，步长应为正数'))
  const count = Math.floor((+end - +begin) / +step + 1e-9) + 1
  if (count > limit) throw Error(tr('单个参数最多支持 {0} 个取值', limit))
  const values = Array.from({ length: count }, (_, i) => Number((+begin + i * +step).toPrecision(12)))
  if (values.some((n) => Math.abs(n) > 1e12)) throw Error(tr('参数值绝对值不能超过 10¹²'))
  if (new Set(values).size !== count) throw Error(tr('步长过小，候选值重复'))
  return values
}
export function csvText(rows: (string | number | null)[][]) {
  return (
    '\ufeff' +
    rows
      .map((row) =>
        row
          .map((v) => {
            const s = typeof v === 'string' && /^[\t\r\n ]*[=+@-]/.test(v) ? "'" + v : String(v ?? '')
            return '"' + s.replaceAll('"', '""') + '"'
          })
          .join(','),
      )
      .join('\r\n')
  )
}
export function periodsCsv(run: RunView) {
  const fields = reportFields(run.config.mode)
  const axes = run.config.axes.map((a) => a.name)
  return csvText([
    [
      tr('时段'),
      tr('开始日期'),
      tr('结束日期'),
      tr('实际建仓日'),
      tr('最后结算日'),
      tr('结算日数'),
      tr('组合'),
      ...axes.map((name) => 'param__' + name),
      ...fields,
    ],
    ...dateWindows(run.config).flatMap(({ start, end }, i) => {
      const part = periodView(run, i)
      return part.rows.map((r) => [
        rangeLabel(i),
        start,
        end,
        part.baseDate,
        part.dates.at(-1)!,
        part.dates.length,
        r.id + 1,
        ...axes.map((k) => r.params[k]),
        ...fields.map((key) => r.metrics[key]),
      ])
    }),
  ])
}

export function exportCsv(run: RunView, row: Row | undefined, tab: Exclude<Tab, 'trades'>, rangeIndex = 0) {
  const range = dateWindows(run.config)[rangeIndex]
  const suffix = run.extraResults?.length ? '_' + range.start + '_' + range.end : ''
  const strategy = strategyName(run.config)
  const part = periodView(run, rangeIndex)
  if (tab === 'days' || tab === 'months') {
    if (!row) return
    const id = idLabel(row.id)
    const scope = tab === 'days' ? tr('逐日明细_{0}', id) : tr('月度收益_{0}', id)
    const { benchmark } = part
    const values =
      tab === 'days'
        ? [
            [
              tr('日期'),
              tr('累计收益'),
              ...(benchmark ? [tr('等权基准累计收益')] : []),
              tr('当日收益'),
              ...(benchmark ? [tr('等权基准当日收益')] : []),
              tr('回撤'),
              tr('换手率'),
              ...(run.config.mode === 'signals' ? [] : ['IC', 'Rank IC']),
            ],
            ...part.dates.map((d, i) => [
              d,
              row.curves.gain[i],
              ...(benchmark ? [benchmark.gain[i]] : []),
              row.curves.daily[i],
              ...(benchmark ? [benchmark.daily[i]] : []),
              row.curves.draw[i],
              row.curves.turnover[i],
              ...(run.config.mode === 'signals' ? [] : [row.curves.ic[i], row.curves.rankIc[i]]),
            ]),
          ]
        : [[tr('期间'), tr('收益率')], ...Object.entries(row.periods)]
    download(csvText(values), strategy + '_' + scope + suffix + '.csv', 'text/csv;charset=utf-8')
    return
  }
  if (tab === 'grid' && !(run.counts?.[rangeIndex] ?? part.rows.length)) return
  const scope = {
    grid: run.stream && run.state !== 'done' ? tr('已完成网格') : tr('全量网格'),
    heat: tr('参数热图_全量网格'),
    ic: tr('因子分析'),
  }
  const name =
    tab === 'ranges'
      ? tr('{0}_时段对比_全量网格.csv', strategy)
      : strategy + '_' + scope[tab] + suffix + '.csv'
  if (run.paged) {
    if (tab !== 'grid' && run.state !== 'done') return
    const link = document.createElement('a')
    link.download = name
    const query = new URLSearchParams({ window: String(rangeIndex), view: tab, lang: locale })
    link.href = '/api/runs/' + run.id + '/export?' + query
    link.click()
    return
  }
  if (tab === 'ranges') {
    download(periodsCsv(run), name, 'text/csv;charset=utf-8')
    return
  }
  const headers = reportFields(run.config.mode)
  const fields = tab === 'ic' ? headers.filter((x) => x.includes('ic') || x.includes('days')) : headers
  const axes = run.config.axes.map((a) => a.name)
  const values = [
    [tr('组合'), ...axes.map((name) => 'param__' + name), ...fields],
    ...part.rows.map((r) => [
      r.id + 1,
      ...axes.map((k) => r.params[k]),
      ...fields.map((key) => r.metrics[key]),
    ]),
  ]
  download(csvText(values), name, 'text/csv;charset=utf-8')
}
export function download(data: string, name: string, type: string) {
  const url = URL.createObjectURL(new Blob([data], { type }))
  const link = document.createElement('a')
  link.download = name
  link.href = url
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 3000)
}
export function strategyText(config: Config) {
  return JSON.stringify({ format: 'sandevistan.strategy', version: 1, config }, null, 2)
}
export function readStrategy(text: string): Config {
  let doc
  try {
    doc = JSON.parse(text.replace(/^\uFEFF/, ''))
  } catch {
    throw Error(tr('无法读取 JSON 文件'))
  }
  if (
    doc?.format !== 'sandevistan.strategy' ||
    doc.version !== 1 ||
    !doc.config ||
    typeof doc.config !== 'object'
  ) {
    throw Error(tr('请选择从策略库导出的 JSON 策略文件'))
  }
  // Import only editable strategy values. Never trust device or report references from a file.
  const {
    name,
    code,
    axes,
    dataset,
    start,
    end,
    extraRanges,
    topK,
    mode,
    longPct,
    shortPct,
    feeBps,
    rebalance,
    lag,
    useBenchmark,
    riskFreeCurve,
    strategyId,
    runtimePeriods,
    warmupBars,
  } = doc.config
  const issue = selectionIssue({ longPct, shortPct })
  if (issue) throw Error(issue)
  if (useBenchmark !== undefined && typeof useBenchmark !== 'boolean')
    throw Error(serviceText('对照基准设置无效'))
  if (
    riskFreeCurve !== undefined &&
    (typeof riskFreeCurve !== 'string' || !/^(?:zero|auto|CNY|USD|curve-[a-f0-9]{24})$/.test(riskFreeCurve))
  )
    throw Error(serviceText('年化无风险利率来源无效'))
  if (!Array.isArray(axes) || axes.some((a) => !a || !Array.isArray(a.values)))
    throw Error(tr('参数网格格式无效'))
  if (
    extraRanges !== undefined &&
    (!Array.isArray(extraRanges) ||
      extraRanges.length >= maxRanges ||
      extraRanges.some((r) => typeof r?.start !== 'string' || typeof r?.end !== 'string'))
  )
    throw Error(tr('时段列表格式无效'))
  return {
    name,
    code,
    axes: axes.map((a) => ({ name: a.name, values: a.values })),
    dataset,
    start,
    end,
    ...(extraRanges?.length
      ? { extraRanges: extraRanges.map(({ start, end }: DateWindow) => ({ start, end })) }
      : {}),
    topK,
    mode,
    ...(longPct !== undefined ? { longPct } : {}),
    ...(shortPct !== undefined ? { shortPct } : {}),
    feeBps,
    rebalance,
    lag,
    ...(useBenchmark !== undefined ? { useBenchmark } : {}),
    ...(riskFreeCurve !== undefined ? { riskFreeCurve: configuredRiskFreeCurve(riskFreeCurve) } : {}),
    ...(typeof strategyId === 'string' ? { strategyId } : {}),
    ...(typeof runtimePeriods === 'boolean' ? { runtimePeriods } : {}),
    ...(Number.isInteger(warmupBars) ? { warmupBars } : {}),
  }
}
export type MarketIssues = Record<string, 'sync' | 'project' | 'unavailable' | 'busy'>
export class MarketCheckError extends Error {
  issues: MarketIssues
  constructor(reason: string, issues: MarketIssues) {
    super(reason)
    this.issues = issues
  }
}
export async function api<T>(
  path: string,
  data?: unknown,
  signal?: AbortSignal,
  headers?: HeadersInit,
): Promise<T> {
  const upload = data instanceof File
  const uploadHeaders = new Headers(headers)
  if (upload) {
    uploadHeaders.set('X-Studio', '1')
    if (!uploadHeaders.has('X-Filename'))
      uploadHeaders.set(
        'X-Filename',
        encodeURIComponent(data.name.replace(/\.(csv|parquet|parquest|pq)$/i, '')),
      )
  }
  const options: RequestInit =
    data === undefined
      ? { headers }
      : {
          method: 'POST',
          headers: upload ? uploadHeaders : { 'X-Studio': '1', 'Content-Type': 'application/json' },
          body: upload ? data : JSON.stringify(data),
        }
  let response: Response
  try {
    response = await fetch('/api/' + path, { ...options, signal })
  } catch (error) {
    if (error instanceof TypeError) throw Error('未连接本机工作台服务', { cause: error })
    throw error
  }
  if (!response.headers.get('Content-Type')?.includes('application/json')) throw Error('未连接本机工作台服务')
  const json = await response.json()
  if (response.status === 409 && json.marketIssues) throw new MarketCheckError(json.error, json.marketIssues)
  if (!response.ok) throw Error(json.error || tr('请求失败'))
  return json
}
