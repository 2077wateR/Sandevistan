import { csvText, type Dataset } from './model.ts'

// Wire order is date followed by studio.market.BASE. Missing columns stay null.
export type Bar = [string, number | null, number | null, number | null, number, number | null, number | null]
export type Instrument = {
  code: string
  label?: string
  name?: string
  market?: string
  benchmark?: string
  note?: string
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

const columns = [
  { key: 'open', label: '开盘', index: 1 },
  { key: 'high', label: '最高', index: 2 },
  { key: 'low', label: '最低', index: 3 },
  { key: 'close', label: '收盘', index: 4 },
  { key: 'volume', label: '成交量', index: 5 },
  { key: 'amount', label: '成交额', index: 6 },
] as const
export const priceFields = (source: Dataset) => columns.filter((col) => source.fields.includes(col.key))
export const price = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 4 })
export const number = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 4 })

export function matches(item: Instrument, query: string) {
  const normalize = (s: string) => s.toLowerCase().replaceAll(/\s/g, '')
  const term = normalize(query)
  return [item.code, item.label, item.market, item.benchmark, item.name].some(
    (text) => text && normalize(text).includes(term),
  )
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
