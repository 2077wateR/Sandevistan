import { tr, locale } from './i18n.ts'
import { csvText, type Dataset, type MarketGroup } from './model.ts'
import { catalogText } from './serviceText.ts'

// Wire order is date followed by studio.market.BASE. Missing columns stay null.
export type Bar = [string, number | null, number | null, number | null, number, number | null, number | null]
export type Instrument = {
  code: string
  label?: string
  name?: string
  market?: string
  benchmark?: string
  note?: string
  group?: MarketGroup
  fields?: string[]
  source?: string
  bars: Bar[]
}

// A larger universe for the same snapshot gets its own content ID. Keep the
// smaller one available to reproduce existing strategies without changing it.
export function marketCollections(datasets: Dataset[]) {
  const active: Dataset[] = []
  const previous: Dataset[] = []
  for (const d of datasets.filter((item) => item.provider).sort((a, b) => b.count - a.count)) {
    const expanded = active.some(
      (a) =>
        a.provider === d.provider &&
        a.name === d.name &&
        a.start === d.start &&
        a.end === d.end &&
        a.count > d.count,
    )
    if (expanded) previous.push(d)
    else active.push(d)
  }
  return { active, previous }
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

export function matches(item: Omit<Instrument, 'bars'>, query: string, source?: Dataset) {
  const normalize = (s: string) => s.toLowerCase().replaceAll(/\s/g, '')
  const term = normalize(query)
  return [
    item.code,
    item.label,
    item.market,
    item.benchmark,
    item.name,
    source && marketLabel(item, source),
  ].some((text) => text && normalize(text).includes(term))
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
}
export type StockCatalog = { items: Stock[]; unavailable: string[] }

export function marketGroups(): { value: MarketGroup; label: string }[] {
  return [
    { value: 'CN', label: tr('A 股') },
    { value: 'US', label: tr('美股') },
    { value: 'HK', label: tr('港股') },
    { value: 'ETF', label: 'ETF' },
    { value: 'other', label: tr('其他市场') },
  ]
}
export function groupName(group: MarketGroup) {
  return marketGroups().find((m) => m.value === group)?.label ?? group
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
