export type Axis = { name: string; values: number[] }
export type Template = { name: string; code: string; axes: Axis[]; description: string }
export type DateWindow = { start: string; end: string }
export type Config = Omit<Template, 'description'> &
  DateWindow & {
    dataset: string
    extraRanges?: DateWindow[]
    mode: 'top_k' | 'long_short'
    lag: 0 | 1
    topK: number
    feeBps: number
    rebalance: number
  }
export type Dataset = {
  id: string
  name: string
  start: string
  end: string
  count: number
  days: number
  fields: string[]
  rows?: number
  provider?: string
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
export type DeviceWork = {
  node: string | null
  ordinal: number
  done: number
  total: number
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
}
type Routing = { reason: string; selected: number; used: number; remote: number; measured: number }
export type DeviceResult = DeviceWork & {
  device: string
  seconds: number
  packageReused?: boolean
  transfer?: TransferStats
}
export type Job = {
  id: string
  name: string
  done: number
  total: number
  message: string
  state: 'running' | 'cancelled' | 'done' | 'error'
  devices?: (DeviceWork & { message: string })[]
  scheduling?: Routing
}
export type Metric = number | null
export const metricLabels = {
  total: '累计收益',
  annual_return: '年化收益',
  sharpe: '夏普比率',
  max_drawdown: '最大回撤',
  win_rate: '胜率',
  annual_vol: '年化波动率',
  calmar: '卡玛比率',
  avg_turnover: '日均换手率',
  ic_mean: '平均 IC',
  icir: 'ICIR',
  ic_std: 'IC 标准差',
  ic_win_rate: 'IC 胜率',
  valid_days: '有效天数',
  rank_ic_mean: 'Rank IC',
  rank_icir: 'Rank ICIR',
  rank_ic_std: 'Rank IC 标准差',
  rank_ic_win_rate: 'Rank IC 胜率',
  rank_valid_days: '有效排名天数',
}
export type Field = keyof typeof metricLabels
export type Metrics = Record<Field, Metric>
export type Mode = 'gain' | 'draw' | 'daily' | 'ic' | 'rankIc' | 'turnover'
export type Row = {
  id: number
  params: Record<string, number>
  metrics: Metrics
  curves: Record<Mode, Metric[]>
  periods: Record<string, number>
}
type ReportBase = {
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
export type PeriodResult = {
  dates: string[]
  baseDate: string
  benchmark: Record<'gain' | 'draw' | 'daily', number[]>
  rows: Row[]
}
export type Run = ReportBase &
  PeriodResult & {
    ordinal: number
    extraResults?: (DateWindow & PeriodResult)[]
  }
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
  datasets: Dataset[]
  fields: string[]
  functions: Record<string, [string, string]>
  limit: number
  history: Summary[]
  job: Job | null
  ai: AiOptions
}
export type Check = {
  count: number
  warmup: number
  fields: string[]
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
export type Tab = 'grid' | 'ranges' | 'heat' | 'ic' | 'months' | 'days'
export type Proposal = {
  text: string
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
export const rangeLabel = (index: number) => (index === 0 ? '主时段' : '时段 ' + (index + 1))
export const rangeText = (range: DateWindow) => range.start + ' 至 ' + range.end
export function rangeIssue(cfg: Config, source?: Dataset) {
  const ranges = dateWindows(cfg)
  if (ranges.length > maxRanges) return '含主时段最多可设置 ' + maxRanges + ' 段'
  for (const [i, { start, end }] of ranges.entries()) {
    const name = rangeLabel(i)
    if (!start || !end) return '请补全' + name + '的起止日期'
    if (start >= end) return name + '的开始日期应早于结束日期'
    if (source && (start < source.start || end > source.end))
      return name + '超出可用行情区间 ' + rangeText(source) + '，请调整日期。'
    const previous = ranges.findIndex((r) => r.start === start && r.end === end)
    if (previous !== i) return name + '与' + rangeLabel(previous) + '重复，请调整或移除'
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

export function periodView(run: Run, index: number): Run {
  const part = run.extraResults?.[index - 1]
  return part ? { ...run, ...part } : run
}

export const bestRow = (run: Run) =>
  run.rows.reduce((a, b) => ((b.metrics.sharpe ?? -Infinity) > (a.metrics.sharpe ?? -Infinity) ? b : a))
export const num = (value: Metric, digits = 2) =>
  value === null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
export function pct(v: Metric, sign = false, digits = 2) {
  return v == null || !Number.isFinite(v) ? '—' : (sign && v > 0 ? '+' : '') + (v * 100).toFixed(digits) + '%'
}
export function metric(field: Field, value: Metric) {
  if (value === null) return '—'
  if (field === 'max_drawdown') return pct(-value)
  if (['win_rate', 'avg_turnover', 'annual_vol', 'ic_win_rate', 'rank_ic_win_rate'].includes(field))
    return pct(value)
  if (field === 'total' || field === 'annual_return') return pct(value, true)
  return num(value, field.includes('days') ? 0 : field.includes('ic') ? 4 : 2)
}
export const tone = (n: Metric) => (n == null || !n ? '' : n > 0 ? 'positive' : 'negative')
export const colorOf = (key: Field, value: Metric) =>
  key === 'max_drawdown' && value ? 'negative' : ['total', 'annual_return'].includes(key) ? tone(value) : ''
export const when = (text: string | number) =>
  new Date(text).toLocaleString('zh-CN', {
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

// The backend rotates leftover combinations across periods in selection order.
export function taskShare(tasks: number, cards: number, index: number) {
  if (!cards || index < 0 || index >= cards) return 0
  return Math.floor(tasks / cards) + Number(index < tasks % cards)
}

export type TransferOptions = { cache: boolean; auto: boolean }
export const noTransferOptions: TransferOptions = { cache: false, auto: false }
export const canSchedule = (cards: Choice[]) =>
  cards.some((c) => !c.node) && cards.some((c) => c.node) && cards.every((c) => !c.node || c.gpu.usePackage)

export function jobPayload(config: Config, cards: Choice[], options = noTransferOptions) {
  if (!cards.length || distinctCards(cards).length !== cards.length) throw Error('请选择不同的可用显卡')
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
        }
      : {}),
  }))
  if (devices.length === 1) return { config, ...devices[0] }
  return { config, devices, ...(options.auto && canSchedule(cards) ? { scheduling: 'auto' } : {}) }
}
export const paramsText = (p: Record<string, number>) =>
  Object.entries(p)
    .map(([k, v]) => k + ' = ' + v)
    .join('  ·  ') || '固定因子'
export const message = (e: unknown) => (e instanceof Error ? e.message : '操作失败，请重试')
export function isStale(cfg: Config, run: Run) {
  const { config } = run
  const settings = ['code', 'dataset', 'start', 'end', 'mode', 'topK', 'rebalance', 'feeBps', 'lag'] as const
  return (
    settings.some((key) => cfg[key] !== config[key]) ||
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
) {
  if (remote && cfg.dataset.startsWith('csv-')) return '导入的 CSV 只保存在本机，请选择本机显卡或其他行情。'
  if (!needsLocalData) return ''
  if (!source) return '当前策略引用的数据集不可用，请重新导入或选择其他行情。'
  if (usePackage && source.count > 8192) return '轻量运行包最多支持 8192 个标的，请改用已有项目。'
  const dates = rangeIssue(cfg, source)
  if (dates) return dates
  if (cfg.mode === 'top_k' && cfg.topK > source.count)
    return '持仓数量超出行情标的数量，请调低至 ' + source.count + ' 以内。'
  if (check) {
    if (check.rangeIssue) return check.rangeIssue
    const missing = check.fields.filter((k) => !source.fields.includes(k))
    if (missing.length) return '当前数据缺少 ' + missing.join('、') + '，请更换行情或修改公式。'
    const minimum = check.warmup + cfg.lag + Number(check.fields.includes('returns')) + 3
    if (minimum > source.days)
      return '含预热和结算至少需要 ' + minimum + ' 个交易日，当前数据只有 ' + source.days + ' 日。'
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
    throw Error('请输入以逗号或空格分隔的数值')
  const values = parts.map(Number)
  if (values.length !== new Set(values).size) throw Error('请移除重复的参数值')
  return values
}
export function rangeValues(begin: string, end: string, step: string) {
  if (![begin, end, step].every((s) => s.trim() && Number.isFinite(+s)) || +step <= 0 || +begin > +end)
    throw Error('结束值应不小于起始值，步长应为正数')
  const count = Math.floor((+end - +begin) / +step + 1e-9) + 1
  if (count > 256) throw Error('范围超过 256 个值')
  const values = Array.from({ length: count }, (_, i) => Number((+begin + i * +step).toPrecision(12)))
  if (values.some((n) => Math.abs(n) > 1e12)) throw Error('参数值绝对值不能超过 10¹²')
  if (new Set(values).size !== count) throw Error('步长过小，候选值重复')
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
export function periodsCsv(run: Run) {
  const fields = Object.keys(metricLabels) as Field[]
  const axes = run.config.axes.map((a) => a.name)
  return csvText([
    [
      '时段',
      '开始日期',
      '结束日期',
      '实际建仓日',
      '最后结算日',
      '结算日数',
      '组合',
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

export function exportCsv(run: Run, row: Row, tab: Tab, rangeIndex = 0) {
  if (tab === 'ranges') {
    download(periodsCsv(run), run.config.name + '_时段对比_全量网格.csv', 'text/csv;charset=utf-8')
    return
  }
  const range = dateWindows(run.config)[rangeIndex]
  const suffix = run.extraResults?.length ? '_' + range.start + '_' + range.end : ''
  run = periodView(run, rangeIndex)
  const headers = Object.keys(metricLabels) as Field[]
  const fields = tab === 'ic' ? headers.filter((x) => x.includes('ic') || x.includes('days')) : headers
  const axes = run.config.axes.map((a) => a.name)
  let values: (string | number | null)[][]
  if (tab === 'days') {
    values = [
      [
        '日期',
        '累计收益',
        '等权基准累计收益',
        '当日收益',
        '等权基准当日收益',
        '回撤',
        '换手率',
        'IC',
        'Rank IC',
      ],
      ...run.dates.map((d, i) => [
        d,
        row.curves.gain[i],
        run.benchmark.gain[i],
        row.curves.daily[i],
        run.benchmark.daily[i],
        row.curves.draw[i],
        row.curves.turnover[i],
        row.curves.ic[i],
        row.curves.rankIc[i],
      ]),
    ]
  } else if (tab === 'months') {
    values = [['期间', '收益率'], ...Object.entries(row.periods)]
  } else {
    values = [
      ['组合', ...axes.map((name) => 'param__' + name), ...fields],
      ...run.rows.map((r) => [
        r.id + 1,
        ...axes.map((k) => r.params[k]),
        ...fields.map((key) => r.metrics[key]),
      ]),
    ]
  }
  const scope = {
    grid: '全量网格',
    heat: '参数热图_全量网格',
    ic: '因子分析',
    days: '逐日明细_' + idLabel(row.id),
    months: '月度收益_' + idLabel(row.id),
  }
  download(csvText(values), run.config.name + '_' + scope[tab] + suffix + '.csv', 'text/csv;charset=utf-8')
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
    throw Error('无法读取 JSON 文件')
  }
  if (
    doc?.format !== 'sandevistan.strategy' ||
    doc.version !== 1 ||
    !doc.config ||
    typeof doc.config !== 'object'
  ) {
    throw Error('请选择从策略库导出的 JSON 策略文件')
  }
  // Import only editable strategy values. Never trust device or report references from a file.
  const { name, code, axes, dataset, start, end, extraRanges, topK, mode, feeBps, rebalance, lag } =
    doc.config
  if (!Array.isArray(axes) || axes.some((a) => !a || !Array.isArray(a.values)))
    throw Error('参数网格格式无效')
  if (
    extraRanges !== undefined &&
    (!Array.isArray(extraRanges) ||
      extraRanges.length >= maxRanges ||
      extraRanges.some((r) => typeof r?.start !== 'string' || typeof r?.end !== 'string'))
  )
    throw Error('时段列表格式无效')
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
    feeBps,
    rebalance,
    lag,
  }
}
export async function api<T>(path: string, data?: unknown, signal?: AbortSignal): Promise<T> {
  const upload = data instanceof File
  const options: RequestInit =
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: upload
            ? { 'X-Studio': '1', 'X-Filename': encodeURIComponent(data.name.replace(/\.csv$/i, '')) }
            : { 'X-Studio': '1', 'Content-Type': 'application/json' },
          body: upload ? data : JSON.stringify(data),
        }
  const response = await fetch('/api/' + path, { ...options, signal })
  if (!response.headers.get('Content-Type')?.includes('application/json')) throw Error('未连接本机工作台服务')
  const json = await response.json()
  if (!response.ok) throw Error(json.error || '请求失败')
  return json
}
