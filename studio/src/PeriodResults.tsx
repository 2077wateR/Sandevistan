import { tr } from './i18n.ts'
import { useEffect, useRef, useState } from 'react'
import {
  colorOf,
  dateWindows,
  idLabel,
  metric,
  reportFields,
  reportLabel,
  signalGrid,
  paramsText,
  rangeLabel,
  rangeText,
  type DateWindow,
  type Field,
  type RunView as Run,
  type Brief,
} from './model.ts'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { Pages, SelectField } from './ui.tsx'
import { Sparkline } from './Chart.tsx'
import { JumpToRow } from './StreamControls.tsx'
import { preview, useStreamQuery } from './useStream.ts'

const factorGrid: Field[] = [
  'total',
  'annual_return',
  'sharpe',
  'max_drawdown',
  'win_rate',
  'ic_mean',
  'icir',
]
const pageSize = 10

function PeriodDates({ start, end }: DateWindow) {
  return (
    <span className="period-dates">
      <span>{start}</span> {tr('至')} <span>{end}</span>
    </span>
  )
}

type Props = {
  report: Run
  rowId: number
  index: number
  change: (index: number) => void
  select: (id: number) => void
}

export function PeriodResults({ report, rowId, index, change, select }: Props) {
  const mode = report.config.mode
  const fields = mode === 'signals' ? signalGrid : factorGrid
  const [view, setView] = useState<'one' | 'all'>('one')
  const [field, setField] = useState<Field>('total')
  const [page, setPage] = useState(0)
  const table = useRef<HTMLDivElement>(null)
  // A combination can also be selected in the chart while the matrix is open.
  useEffect(() => setPage(Math.floor(rowId / pageSize)), [rowId, view])
  useEffect(() => {
    const container = table.current
    if (!container || view !== 'one' || container.scrollHeight <= container.clientHeight) return
    const active = container.querySelector('tr[data-selected="true"]')?.getBoundingClientRect()
    const header = container.querySelector('thead th')?.getBoundingClientRect()
    if (!active || !header) return
    // Follow a period selected in the chart without moving the page away from the chart.
    const bottom = container.getBoundingClientRect().top + container.clientHeight
    if (active.bottom > bottom) container.scrollTop += active.bottom - bottom
    else if (active.top < header.bottom) container.scrollTop -= header.bottom - active.top
  }, [index, view])
  const ranges = dateWindows(report.config)
  const results = [report, ...(report.extraResults ?? [])]
  const axes = report.config.axes
  const all = view === 'all'
  const count = report.count ?? report.rows.length
  const ids = all
    ? Array.from({ length: Math.min(pageSize, count - page * pageSize) }, (_, i) => page * pageSize + i)
    : [rowId]
  const { data, error, retry } = useStreamQuery<Brief[][]>(
    'runs/selection',
    report.paged ? { id: report.id, ids } : null,
    report.done,
  )
  const entries = (i: number) => (report.paged ? (data?.[i] ?? []) : results[i].rows)
  // A fast lane may have saved a later period before the main one.
  const pageRows = report.paged
    ? [...new Map(data?.flat().map((r) => [r.id, r])).values()].sort((a, b) => a.id - b.id)
    : report.rows.slice(page * pageSize, (page + 1) * pageSize)
  const caption = all
    ? tr('各组合分时段的{0}', reportLabel(field, mode))
    : tr('组合 #{0} 各时段表现', idLabel(rowId))
  return (
    <>
      <div className="filters period-toolbar">
        {count > 1 && (
          <SegmentedSwitch
            label={tr('时段对比方式')}
            className="period-segments"
            options={[
              { value: 'one', label: tr('当前组合') },
              { value: 'all', label: tr('全部组合') },
            ]}
            value={view}
            onChange={setView}
          />
        )}
        {all ? (
          <SelectField
            className="inline-select"
            label={tr('对比指标')}
            value={field}
            onValueChange={(v) => setField(v as Field)}
            options={reportFields(mode).map((value) => ({ value, label: reportLabel(value, mode) }))}
          />
        ) : report.paged ? (
          <JumpToRow index={rowId} count={count} select={select} />
        ) : (
          <SelectField
            className="inline-select"
            label={tr('参数组合')}
            value={String(rowId)}
            onValueChange={(v) => select(+v)}
            options={report.rows.map((r) => ({
              value: String(r.id),
              label: '#' + idLabel(r.id) + '　' + paramsText(r.params),
            }))}
          />
        )}
        <span className="subtle end">
          {all ? tr('点击数值查看该组合与时段的曲线') : tr('切换时段时，参数组合保持不变')}
        </span>
      </div>
      {error && (
        <p className="warning" role="alert">
          {error}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </p>
      )}
      {!error && report.paged && !data && (
        <p role="status" className="table-note">
          {tr('正在加载')}
        </p>
      )}
      <div
        key={view}
        ref={table}
        className="table-scroll period-table"
        data-long={!all && ranges.length > pageSize ? true : undefined}
        role="region"
        tabIndex={0}
        aria-label={caption}
      >
        <Table>
          <TableCaption className="sr-only">{caption}</TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead scope="col">{all ? tr('组合') : tr('回测时段')}</TableHead>
              {all ? (
                <>
                  {ranges.map((r, i) => (
                    <TableHead scope="col" key={i}>
                      {rangeLabel(i)}
                      <small>
                        <PeriodDates {...r} />
                      </small>
                    </TableHead>
                  ))}
                  {axes.map((axis) => (
                    <TableHead scope="col" key={axis.name}>
                      {axis.name}
                    </TableHead>
                  ))}
                </>
              ) : (
                <>
                  <TableHead scope="col">{tr('设置区间')}</TableHead>
                  {fields.map((k) => (
                    <TableHead scope="col" key={k}>
                      {reportLabel(k, mode)}
                    </TableHead>
                  ))}
                  <TableHead scope="col">{tr('结算日数')}</TableHead>
                  <TableHead scope="col">{tr('收益走势')}</TableHead>
                </>
              )}
            </TableRow>
          </TableHeader>
          <TableBody>
            {all
              ? pageRows.map((r) => (
                  <TableRow
                    key={r.id}
                    className="selectable"
                    data-selected={r.id === rowId}
                    onClick={() => select(r.id)}
                  >
                    <TableHead scope="row">
                      <button
                        type="button"
                        className="choose"
                        title={paramsText(r.params)}
                        aria-pressed={r.id === rowId}
                      >
                        <span className="radio-dot" />#{idLabel(r.id)}
                      </button>
                    </TableHead>
                    {results.map((_, i) => {
                      const item = entries(i).find((a) => a.id === r.id)
                      if (!item) return <TableCell key={i}>—</TableCell>
                      const v = item.metrics[field]
                      const value = metric(field, v)
                      return (
                        <TableCell key={i} className={colorOf(field, v)}>
                          <button
                            type="button"
                            className="period-cell"
                            aria-pressed={index === i && r.id === rowId}
                            aria-label={tr(
                              '组合 #{0}，{1}，{2} {3}',
                              idLabel(r.id),
                              rangeLabel(i),
                              reportLabel(field, mode),
                              value,
                            )}
                            onClick={() => change(i)}
                          >
                            {value}
                          </button>
                        </TableCell>
                      )
                    })}
                    {axes.map((axis) => (
                      <TableCell key={axis.name}>{r.params[axis.name]}</TableCell>
                    ))}
                  </TableRow>
                ))
              : results.map((part, i) => {
                  const r = entries(i).find((a) => a.id === rowId)
                  if (!r)
                    return (
                      <TableRow key={i}>
                        <TableHead scope="row">{rangeLabel(i)}</TableHead>
                        <TableCell colSpan={fields.length + 3}>—</TableCell>
                      </TableRow>
                    )
                  const actual = tr('{0} 至 {1}', part.baseDate, part.dates.at(-1))
                  return (
                    <TableRow
                      key={i}
                      className="selectable"
                      data-selected={index === i}
                      onClick={() => change(i)}
                    >
                      <TableHead scope="row">
                        <button
                          className="choose"
                          type="button"
                          aria-pressed={index === i}
                          aria-label={tr('查看{0}', rangeLabel(i))}
                        >
                          <span className="radio-dot" />
                          {rangeLabel(i)}
                        </button>
                      </TableHead>
                      <TableCell>
                        <PeriodDates {...ranges[i]} />
                        {actual !== rangeText(ranges[i]) && (
                          <small>
                            {tr('实际')} <PeriodDates start={part.baseDate} end={part.dates.at(-1)!} />
                          </small>
                        )}
                      </TableCell>
                      {fields.map((k) => (
                        <TableCell key={k} className={colorOf(k, r.metrics[k])}>
                          {metric(k, r.metrics[k])}
                        </TableCell>
                      ))}
                      <TableCell>{part.dates.length}</TableCell>
                      <TableCell>
                        <Sparkline values={preview(r)} />
                      </TableCell>
                    </TableRow>
                  )
                })}
          </TableBody>
        </Table>
      </div>
      {all && <Pages count={count} index={page} change={setPage} size={pageSize} />}
      <p className="table-note">
        {tr(
          '各时段独立建仓和结算。导出 CSV 包含全部 {0} 组参数 × {1} 个时段的完整指标。',
          count,
          ranges.length,
        )}
      </p>
    </>
  )
}
