import { tr, locale } from './i18n.ts'
import { availableDatasets, csvText, type Dataset, type MarketGroup } from './model.ts'
import { catalogText } from './serviceText.ts'

// Wire order is date followed by studio.market.BASE. Missing columns stay null.
export type Bar = [string, number | null, number | null, number | null, number, number | null, number | null]
export type Instrument = {
  code: string
  aliases?: string[]
  label?: string
  name?: string
  market?: string
  benchmark?: string
  note?: string
  group?: MarketGroup
  fields?: string[]
  source?: string
  blocked?: string[]
  bars: Bar[]
}

export type PriceTrend = { start: string; end: string; values: (number | null)[] }

export function trendCalendar(items: Instrument[]) {
  const days = new Set<string>()
  for (const { bars } of items) for (const [day] of bars) days.add(day)
  return new Map([...days].sort().map((day, index) => [day, index]))
}

export function instrumentTrend(
  item: Instrument,
  calendar: ReadonlyMap<string, number>,
  hasVolume: boolean,
): PriceTrend | null {
  const blocked = item.blocked && new Set(item.blocked)
  const usable = item.bars.filter(
    ([day, , , , close, volume]) =>
      Number.isFinite(close) && close > 0 && (blocked ? !blocked.has(day) : !hasVolume || (volume ?? 0) > 0),
  )
  if (!usable.length) return null
  const first = usable[0]
  const last = usable[usable.length - 1]
  const offset = calendar.get(first[0])!
  const length = calendar.get(last[0])! - offset + 1
  // Match the stock library's trend buckets, with the dataset's own trading calendar.
  const size = Math.min(64, length)
  const values = Array<number | null>(size).fill(null)
  for (const bar of usable) {
    const day = calendar.get(bar[0])! - offset
    const bucket = Math.ceil(((day + 1) * size) / length) - 1
    values[bucket] = bar[4]
  }
  values[0] = first[4]
  return { start: first[0], end: last[0], values }
}

// The workbench can open user-managed datasets directly in the database.
export function userDatasets(datasets: Dataset[]) {
  return datasets
    .filter((d) => d.custom || (!d.provider && d.id !== 'demo' && d.id !== 'daily'))
    .sort((a, b) => a.name.localeCompare(b.name, locale))
}

export function marketDatasetCatalog(datasets: Dataset[]) {
  const current = new Set(availableDatasets(datasets).map((dataset) => dataset.id))
  return [...datasets].sort((a, b) => Number(current.has(b.id)) - Number(current.has(a.id)))
}

const columns = () =>
  [
    { key: 'open', label: tr('开盘'), index: 1 },
    { key: 'high', label: tr('最高'), index: 2 },
    { key: 'low', label: tr('最低'), index: 3 },
    { key: 'close', label: tr('收盘'), index: 4 },
    { key: 'volume', label: tr('成交量'), index: 5 },
    { key: 'amount', label: tr('成交额'), index: 6 },
  ] as const
export const priceFields = (source: Dataset) => columns().filter((col) => source.fields.includes(col.key))
function marketFormat(minimumFractionDigits: number) {
  let formatter: Intl.NumberFormat
  let language: string
  return (value: number) => {
    if (language !== locale) {
      language = locale
      formatter = new Intl.NumberFormat(locale, { minimumFractionDigits, maximumFractionDigits: 4 })
    }
    return formatter.format(value)
  }
}
export const price = marketFormat(2)
export const number = marketFormat(0)

export function marketLabel(item: Omit<Instrument, 'bars'>, source: Dataset) {
  if (source.group) return groupName(source.group)
  if (source.custom && item.group) return groupName(item.group)
  if (!item.market) return ''
  return source.provider ? catalogText(item.market) : item.market
}

// The provider ships a Chinese shorthand and the security's original name.
export function instrumentLabel(item: Omit<Instrument, 'bars'>, source: Dataset) {
  return (source.provider || source.custom) && locale !== 'zh-CN' && item.name ? item.name : item.label
}

const normalize = (s: string) => s.toLowerCase().replaceAll(/\s/g, '')

export function matches(item: Omit<Instrument, 'bars'>, query: string, source?: Dataset) {
  const term = normalize(query)
  return [
    item.code,
    ...(item.aliases ?? []),
    item.label,
    item.market,
    item.benchmark,
    item.name,
    source && marketLabel(item, source),
  ].some((text) => text && normalize(text).includes(term))
}

// Short symbols such as FI also occur in many company names. Put an exact
// current or former symbol on the first page, keeping other matches in order.
export function searchInstruments<T extends Omit<Instrument, 'bars'>>(
  rows: T[],
  query: string,
  source: (row: T) => Dataset | undefined,
  market = '',
) {
  const term = normalize(query)
  if (!term) return rows
  const exact: T[] = []
  const other: T[] = []
  const wholeMarket = normalize(market).includes(term)
  for (const row of rows) {
    if (normalize(row.code) === term || row.aliases?.some((alias) => normalize(alias) === term))
      exact.push(row)
    else if (wholeMarket || matches(row, term, source(row))) other.push(row)
  }
  return exact.concat(other)
}

export function marketCsv(source: Dataset, items: Instrument[]) {
  const fields = priceFields(source)
  const lines = items.flatMap((item) =>
    item.bars.map((bar): [string, string, ...(number | null)[]] => [
      bar[0],
      item.code,
      ...fields.map((col) => bar[col.index]),
    ]),
  )
  // The API delivers instruments in code order. Stable sort restores date-major CSVs.
  lines.sort(([a], [b]) => (a === b ? 0 : a < b ? -1 : 1))
  return csvText([['date', 'code', ...fields.map((col) => col.key)], ...lines])
}

export type Stock = Omit<Instrument, 'bars'> & {
  source: string
  group: MarketGroup
  start: string
  end: string
  trend?: PriceTrend | null
}
export type StockCatalog = {
  items: Stock[]
  unavailable: string[]
  excludedCounts?: Partial<Record<string, Partial<Record<MarketGroup, number>>>>
}

export type ListingMarket = Extract<MarketGroup, 'CN' | 'HK' | 'US'>

export function marketGroups(): { value: ListingMarket; label: string }[] {
  return [
    { value: 'CN', label: tr('A 股') },
    { value: 'HK', label: tr('港股') },
    { value: 'US', label: tr('美股') },
  ]
}

export function groupName(group: MarketGroup) {
  if (group === 'other') return tr('其他市场')
  return marketGroups().find((m) => m.value === group)?.label ?? group
}

export function libraryIndex(items: Stock[], datasets: Dataset[]) {
  const sources = new Map(
    availableDatasets(datasets)
      .filter((d) => !d.custom && d.id !== 'demo')
      .map((d) => [d.id, d]),
  )
  const markets: Record<ListingMarket, Stock[]> = { CN: [], HK: [], US: [] }
  for (const item of items) {
    const source = sources.get(item.source)
    if (!source) continue
    // Older catalogs used ETF as a market for US-listed funds.
    const group = item.group === 'ETF' && source.provider ? 'US' : item.group
    if (group === 'CN' || group === 'HK' || group === 'US')
      markets[group].push(group === item.group ? item : { ...item, group })
  }
  function index(rows: Stock[]) {
    const stocks = stockList(rows, sources, '')
    const ids = new Set(rows.map((s) => s.source))
    const choices = datasets.filter((d) => ids.has(d.id))
    return { stocks, rows, choices }
  }
  return { sources, CN: index(markets.CN), HK: index(markets.HK), US: index(markets.US) }
}

// A stock can be present in several snapshots. A source filter always wins.
export function stockList(items: Stock[], sources: Map<string, Dataset>, sourceId: string) {
  const unique = new Map<string, Stock>()
  for (const item of items) {
    if (!sources.has(item.source) || (sourceId && item.source !== sourceId)) continue
    const key = item.group + ':' + item.code
    const current = unique.get(key)
    if (
      !current ||
      item.end > current.end ||
      (item.end === current.end &&
        (item.start < current.start ||
          (item.start === current.start &&
            sources.get(item.source)!.count > sources.get(current.source)!.count)))
    )
      unique.set(key, item)
  }
  return [...unique.values()].sort((a, b) => a.code.localeCompare(b.code))
}
