import { tr } from './i18n.ts'
import { tone } from './model.ts'
import type { PriceTrend } from './marketData.ts'
import { Sparkline } from './Chart.tsx'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Pagination } from './prism/shared/arc/free/pagination/pagination'
import { TableCell } from './prism/shared/dashboardcn/primitives/table'
import { useState } from 'react'

export function useStockPage() {
  const [query, search] = useState('')
  const [page, setPage] = useState(1)
  return {
    query,
    page,
    setPage,
    change: (text: string) => {
      search(text)
      setPage(1)
    },
    visible: <T,>(rows: T[]) => rows.slice((page - 1) * 25, page * 25),
  }
}
type Paging = ReturnType<typeof useStockPage>

export function StockSearch({ paging }: { paging: Paging }) {
  return (
    <div className="arc-ui db-search">
      <SearchField
        label={tr('搜索标的')}
        placeholder={tr('搜索代码、名称或市场')}
        clearLabel={tr('清空搜索')}
        autoComplete="off"
        autoCapitalize="none"
        spellCheck={false}
        name="query"
        value={paging.query}
        onValueChange={paging.change}
      />
    </div>
  )
}

export function StockPages({ paging, count }: { paging: Paging; count: number }) {
  const pages = Math.ceil(count / 25)
  if (pages <= 1) return null
  return (
    <div className="arc-ui db-pager">
      <span>{tr('第 {0} / {1} 页', paging.page, pages)}</span>
      <Pagination label={tr('标的分页')} page={paging.page} pageCount={pages} onPageChange={paging.setPage} />
    </div>
  )
}

export function StockCheck({
  label,
  checked,
  change,
  disabled,
}: {
  label: string
  checked: boolean | 'indeterminate'
  change: (checked: boolean) => void
  disabled?: boolean
}) {
  return (
    <div className="arc-ui studio-control db-check" onClick={(e) => e.stopPropagation()}>
      <Checkbox
        aria-label={label}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(value) => change(value === true)}
      />
    </div>
  )
}

export function useStockChecks<T extends { code: string }>() {
  const [selection, set] = useState(new Map<string, T>())
  function toggle(rows: T[], checked: boolean) {
    set((old) => {
      const next = new Map(old)
      for (const row of rows) {
        if (checked) {
          // A page can show the same code in different markets. Never replace a chosen source.
          if (!next.has(row.code)) next.set(row.code, row)
        } else next.delete(row.code)
      }
      return next
    })
  }
  function all(rows: T[]) {
    const count = rows.filter((row) => selection.has(row.code)).length
    return (
      <StockCheck
        label={tr('全选本页可选个股')}
        checked={count === 0 ? false : count === rows.length ? true : 'indeterminate'}
        disabled={!rows.length}
        change={(checked) => toggle(rows, checked)}
      />
    )
  }
  return { selection, all, toggle, clear: () => set(new Map()) }
}

export function StockRange({ start, end }: { start: string; end: string }) {
  return (
    <>
      <time dateTime={start}>{start}</time>
      <span> - </span>
      <time dateTime={end}>{end}</time>
    </>
  )
}

export function StockTrendCell({ code, trend }: { code: string; trend?: PriceTrend | null }) {
  const span = trend ? tr('{0} 的收盘价走势（{1} 至 {2}）', code, trend.start, trend.end) : undefined
  const change = trend ? (trend.values.at(-1) ?? 0) - (trend.values[0] ?? 0) : null
  return (
    <TableCell className={`db-mini ${tone(change)}`}>
      {trend ? (
        <span role="img" aria-label={span} title={span}>
          <Sparkline values={trend.values} area={false} />
        </span>
      ) : (
        '—'
      )}
    </TableCell>
  )
}
