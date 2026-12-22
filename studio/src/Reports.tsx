import { strategyName, datasetName } from './display.ts'
import { tr, locale } from './i18n.ts'
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Button } from './prism/shared/arc/free/button/button'
import { Tabs, TabsList, TabsTrigger, TabsContent } from './prism/shared/arc/free/tabs/tabs'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { useEffect, useRef, useState } from 'react'
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronDown,
  ChevronUp,
  Download,
  ListFilter,
  ScanSearch,
  Table2,
  X,
  ChartNoAxesColumn,
} from 'lucide-react'
import {
  portfolioLabel,
  signalGrid,
  reportFields,
  reportLabel,
  type Row,
  type Brief,
  type RunView as Run,
  type Field,
  type Metric,
  type Tab,
  idLabel,
  metric,
  metricLabels,
  pct,
  num,
  tone,
  colorOf,
  exportCsv,
  paramsText,
  periodView,
  rangeLabel,
  dateWindows,
  rangeText,
} from './model.ts'
import { Empty, IconButton, Pages, SelectField, Modal } from './ui.tsx'
import { Sparkline } from './Chart.tsx'
import { Trades } from './Trades.tsx'
import { Sensitivity } from './Sensitivity.tsx'
import { PeriodResults } from './PeriodResults.tsx'
import { TableScroll } from './TableScroll.tsx'
import { preview, useStreamQuery } from './useStream.ts'

function riskFreeText(rate: NonNullable<Run['riskFree']>) {
  if ('reason' in rate) {
    if (rate.reason === 'zero') return tr('年化无风险利率 0%')
    if (rate.reason === 'market') return tr('年化无风险利率 0% · 无对应计价市场')
    const name = rate.curveName ?? tr(rate.currency === 'CNY' ? '中债国债' : '美国国债')
    return rate.curveName || rate.currency
      ? tr('年化无风险利率 0% · {0}未覆盖此时段', name)
      : tr('年化无风险利率 0% · 国债曲线未覆盖此时段')
  }
  const name = 'curveName' in rate ? rate.curveName : tr(rate.currency === 'CNY' ? '中债国债' : '美国国债')
  const value = pct(rate.annualRate, false, 4)
  return rate.tenor
    ? tr('年化无风险利率 {0} · {1} {2} · {3}', value, name, rate.tenor, rate.date)
    : tr('年化无风险利率 {0} · {1} · {2}', value, name, rate.date)
}
const main: Field[] = ['total', 'annual_return', 'sharpe', 'max_drawdown', 'win_rate', 'ic_mean', 'icir']
const factor: Field[] = [
  'ic_mean',
  'icir',
  'ic_std',
  'ic_win_rate',
  'rank_ic_mean',
  'rank_icir',
  'rank_ic_win_rate',
  'valid_days',
]
const pinned: Field[] = [
  'total',
  'annual_return',
  'sharpe',
  'max_drawdown',
  'win_rate',
  'ic_mean',
  'icir',
  'annual_vol',
  'avg_turnover',
  'calmar',
  'rank_ic_mean',
  'rank_icir',
]
const size = 10

function Daily({ run, row }: { run: Run; row: Row }) {
  const [reverse, setReverse] = useState(true)
  const [page, setPage] = useState(0)
  const { curves: c } = row
  const { benchmark } = run
  const indices = run.dates.map((_, i) => i)
  if (reverse) indices.reverse()
  return (
    <>
      <TableScroll label={tr('逐日明细')}>
        <Table>
          <TableCaption className="sr-only">{tr('组合 {0} 逐日明细', idLabel(row.id))}</TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead scope="col" aria-sort={reverse ? 'descending' : 'ascending'}>
                <button
                  type="button"
                  onClick={() => {
                    setReverse(!reverse)
                    setPage(0)
                  }}
                >
                  {tr('结算日')}
                  {reverse ? <ArrowDown /> : <ArrowUp />}
                </button>
              </TableHead>
              {[
                tr('累计收益'),
                ...(benchmark ? [tr('等权基准')] : []),
                tr('当日收益'),
                ...(benchmark ? [tr('基准当日')] : []),
                tr('策略回撤'),
                tr('双边换手'),
                ...(run.config.mode === 'signals' ? [] : ['IC', 'Rank IC']),
              ].map((title) => (
                <TableHead scope="col" key={title}>
                  {title}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {indices.slice(page * size, page * size + size).map((i) => (
              <TableRow key={i}>
                <TableHead scope="row">{run.dates[i]}</TableHead>
                <TableCell className={tone(c.gain[i])}>{pct(c.gain[i], true)}</TableCell>
                {benchmark && <TableCell>{pct(benchmark.gain[i], true)}</TableCell>}
                <TableCell className={tone(c.daily[i])}>{pct(c.daily[i], true)}</TableCell>
                {benchmark && <TableCell>{pct(benchmark.daily[i], true)}</TableCell>}
                <TableCell className={tone(c.draw[i])}>{pct(c.draw[i])}</TableCell>
                <TableCell>{pct(c.turnover[i])}</TableCell>
                {run.config.mode !== 'signals' && (
                  <>
                    <TableCell>{num(c.ic[i], 4)}</TableCell>
                    <TableCell>{num(c.rankIc[i], 4)}</TableCell>
                  </>
                )}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableScroll>
      <Pages
        count={indices.length}
        index={page}
        size={size}
        change={setPage}
        summary={tr('共 {0} 个交易日', indices.length)}
      />
    </>
  )
}

const englishMonth = new Intl.DateTimeFormat('en-US', { month: 'short' })

function Monthly({ row }: { row: Row }) {
  const years = Object.keys(row.periods)
    .filter((k) => k.length === 4)
    .sort()
    .reverse()
  const months = Array.from({ length: 12 }, (_, i) => idLabel(i))
  return (
    <>
      <TableScroll label={tr('月度收益')}>
        <table className="heatmap">
          <caption className="sr-only">{tr('组合 {0} 各月扣费后复合收益', idLabel(row.id))}</caption>
          <thead>
            <tr>
              <th scope="col">{tr('年份')}</th>
              {months.map((m) => (
                <th scope="col" key={m}>
                  {locale === 'en-US' ? englishMonth.format(new Date(2000, +m - 1, 1)) : tr('{0} 月', +m)}
                </th>
              ))}
              <th scope="col">{tr('年内累计')}</th>
            </tr>
          </thead>
          <tbody>
            {years.map((year) => (
              <tr key={year}>
                <th scope="row">{year}</th>
                {months.map((m) => {
                  const value = row.periods[year + '-' + m]
                  return (
                    <td key={m}>
                      {value == null ? (
                        '—'
                      ) : (
                        <span
                          className={tone(value)}
                          style={{
                            background: `color-mix(in srgb, currentColor ${Math.min(20, Math.abs(value) * 130)}%, transparent)`,
                          }}
                        >
                          {pct(value, true)}
                        </span>
                      )}
                    </td>
                  )
                })}
                <td className={tone(row.periods[year])}>{pct(row.periods[year], true)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="table-note">{tr('按收益结算日归入月份，年内累计仅涵盖回测区间。横线代表没有数据。')}</p>
    </>
  )
}

type GridSort = { field: string; direction: 'ascending' | 'descending' }

function GridTable({
  run,
  rangeIndex,
  rowId,
  select,
  isIC,
  filter,
  reset,
  onApply,
}: {
  run: Run
  rangeIndex: number
  rowId: number
  select: (id: number) => void
  isIC: boolean
  filter: { profit: boolean; ic: boolean; sharpe: string }
  reset: () => void
  onApply: (row: Brief) => void
}) {
  const sortActions = {
    default: { Icon: ArrowUpDown, next: 'ascending', description: tr('升序排列') },
    ascending: { Icon: ArrowUp, next: 'descending', description: tr('降序排列') },
    descending: { Icon: ArrowDown, next: null, description: tr('恢复默认排序') },
  } as const
  const signals = run.config.mode === 'signals'
  const cols = signals ? signalGrid : isIC ? factor : main
  const first = signals ? signalGrid : pinned
  const defaultField = isIC ? 'ic_mean' : 'sharpe'
  const [sort, setSort] = useState<GridSort | null>(null)
  const order: GridSort = sort ?? {
    field: defaultField,
    direction: 'descending',
  }
  const [detail, setDetail] = useState<Brief | null>(null)
  const [current, setPage] = useState(0)
  useEffect(() => setPage(0), [filter, rangeIndex])
  const axes = run.config.axes
  const read = (r: Brief, key: string): Metric =>
    key === 'id' ? r.id : key.startsWith('p:') ? r.params[key.slice(2)] : r.metrics[key as Field]
  const local = run.rows.filter(
    (r) =>
      (!filter.profit || (r.metrics.total ?? 0) > 0) &&
      (!filter.ic || (r.metrics.ic_mean ?? 0) > 0) &&
      (!filter.sharpe || (r.metrics.sharpe ?? -Infinity) >= Number(filter.sharpe)),
  )
  local.sort((a, b) => {
    const l = read(a, order.field),
      r = read(b, order.field)
    if (l === r) return a.id - b.id
    if (l == null) return 1
    if (r == null) return -1
    return (l - r) * (order.direction === 'descending' ? -1 : 1)
  })
  const gridQuery = {
    id: run.id,
    window: rangeIndex,
    limit: size,
    ...order,
    ...filter,
    sharpe: filter.sharpe ? Number(filter.sharpe) : null,
  }
  const { data, previousData, error, retry } = useStreamQuery<{
    rows: Brief[]
    count: number
    offset: number
  }>(
    'runs/page',
    run.paged ? { ...gridQuery, offset: current * size } : null,
    run.counts?.[rangeIndex],
    false,
    // Retain the displayed page only when the report, period, sort and filters match.
    run.paged ? JSON.stringify(gridQuery) : undefined,
  )
  const pageData = data ?? previousData
  const loading = !!run.paged && !data && !error
  const count = run.paged ? (pageData?.count ?? 0) : local.length
  const page = pageData ? pageData.offset / size : Math.min(current, Math.max(0, Math.ceil(count / size) - 1))
  const rows = run.paged ? (pageData?.rows ?? []) : local.slice(page * size, page * size + size)
  const header = (field: string, title: string) => {
    const direction = sort?.field === field ? sort.direction : undefined
    const { Icon, next, description } = sortActions[direction ?? 'default']
    return (
      <TableHead key={field} scope="col" aria-sort={direction}>
        <button
          type="button"
          aria-description={description}
          onClick={() => {
            setSort(next ? { field, direction: next } : null)
            setPage(0)
          }}
        >
          {title}
          <Icon aria-hidden="true" />
        </button>
      </TableHead>
    )
  }
  const value = (r: Brief, key: Field) => (
    <td key={key} className={colorOf(key, r.metrics[key])}>
      {metric(key, r.metrics[key])}
    </td>
  )
  return (
    <>
      <TableScroll
        label={isIC ? tr('因子表现') : tr('参数组合表现')}
        minRows={count > size ? size : undefined}
      >
        <span role="status" className="sr-only">
          {tr(
            sort ? '按{0}{1}排列' : '默认按{0}{1}排列',
            order.field === 'id'
              ? tr('组合')
              : order.field.startsWith('p:')
                ? order.field.slice(2)
                : metricLabels[order.field as Field],
            order.direction === 'ascending' ? tr('升序') : tr('降序'),
          )}
        </span>
        <Table className="grid-table" aria-busy={loading}>
          <TableCaption className="sr-only">
            {isIC ? tr('因子分析') : tr('网格回测结果')}
            {tr('，选择组合可同步切换曲线')}
          </TableCaption>
          <TableHeader>
            <TableRow>
              {header('id', tr('组合'))}
              {axes.map((a) => header('p:' + a.name, a.name))}
              {cols.map((key) => header(key, metricLabels[key]))}
              {!isIC && <TableHead scope="col">{tr('收益走势')}</TableHead>}
              <TableHead scope="col">{tr('操作')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow
                key={r.id}
                data-selected={r.id === rowId}
                onClick={() => select(r.id)}
                className="selectable"
              >
                <TableHead scope="row">
                  <button
                    type="button"
                    className="choose"
                    aria-label={tr('查看组合 {0}', idLabel(r.id))}
                    aria-pressed={r.id === rowId}
                    onClick={(e) => {
                      e.stopPropagation()
                      select(r.id)
                    }}
                  >
                    <span className="radio-dot" />
                    <span>#{idLabel(r.id)}</span>
                  </button>
                </TableHead>
                {axes.map((a) => (
                  <TableCell key={a.name}>{r.params[a.name]}</TableCell>
                ))}
                {cols.map((key) => value(r, key))}
                {!isIC && (
                  <TableCell>
                    <Sparkline values={preview(r)} />
                  </TableCell>
                )}
                <TableCell>
                  <button
                    type="button"
                    className="plain accent"
                    onClick={(e) => {
                      e.stopPropagation()
                      setDetail(r)
                    }}
                  >
                    {tr('详情')}
                  </button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableScroll>
      {!!rows.length && <Pages count={count} index={page} size={size} change={setPage} loading={loading} />}
      {error ? (
        <div className="warning" role="alert">
          {error}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </div>
      ) : loading && !pageData ? (
        <p role="status" className="table-note">
          {tr('正在加载')}
        </p>
      ) : !rows.length && run.counts?.[rangeIndex] === 0 ? (
        <Empty title={tr('此时段暂无已保存结果')} icon={ScanSearch} />
      ) : !rows.length ? (
        <Empty title={tr('没有符合条件的组合')} icon={ScanSearch}>
          <button type="button" className="button" onClick={reset}>
            {tr('清空筛选')}
          </button>
        </Empty>
      ) : null}
      {detail && (
        <Modal
          title={tr('组合 #{0}  ·  {1}', idLabel(detail.id), strategyName(run.config))}
          close={() => setDetail(null)}
          icon={ChartNoAxesColumn}
        >
          <div className="modal-body">
            <p className="param-summary">{paramsText(detail.params)}</p>
            <dl className="detail-grid">
              {[...first, ...reportFields(run.config.mode).filter((k) => !first.includes(k))].map((k) => (
                <div key={k}>
                  <dt>{reportLabel(k, run.config.mode)}</dt>
                  <dd className={colorOf(k, detail.metrics[k])}>{metric(k, detail.metrics[k])}</dd>
                </div>
              ))}
            </dl>
            <p className="subtle">
              {tr(
                '{0} · {1} 至 {2} · {3} 个结算日',
                datasetName(run.source),
                run.baseDate,
                run.dates.at(-1),
                run.dates.length,
              )}
            </p>
            <p className="subtle">
              {portfolioLabel(run.config)}{' '}
              {signals
                ? tr('每日检查 · 单边 {0} bp · 滞后 {1} 日', run.config.feeBps, run.config.lag)
                : tr(
                    '· 每 {0} 日调仓 · 单边 {1} bp · 滞后 {2} 日',
                    run.config.rebalance,
                    run.config.feeBps,
                    run.config.lag,
                  )}
            </p>
          </div>
          <div className="actions">
            <button
              type="button"
              className="button"
              onClick={() => {
                select(detail.id)
                setDetail(null)
              }}
            >
              {tr('查看曲线')}
            </button>
            <button
              type="button"
              className="button primary"
              onClick={() => {
                onApply(detail)
                setDetail(null)
              }}
            >
              {tr('用此组合新建策略')}
            </button>
          </div>
        </Modal>
      )}
    </>
  )
}

const clean = { profit: false, ic: false, sharpe: '' }
export function Reports({
  report,
  rangeIndex,
  changeRange,
  rowId,
  row,
  select,
  tab,
  setTab,
  onApply,
}: {
  report: Run | null
  rangeIndex: number
  changeRange: (index: number) => void
  rowId: number
  row: Row | undefined
  select: (id: number) => void
  tab: Tab
  setTab: (tab: Tab) => void
  onApply: (row: Brief) => void
}) {
  const [show, setShow] = useState(false)
  const run = report && periodView(report, rangeIndex)
  const signals = run?.config.mode === 'signals'
  const [filter, setFilter] = useState(clean)
  const filters = Number(filter.ic) + Number(filter.profit) + Number(!!filter.sharpe)
  const canFilter = tab === 'grid' || tab === 'ic'
  const partial = run?.stream && run.state !== 'done'
  const gridCount = run?.counts?.[rangeIndex] ?? run?.rows.length ?? 0
  const partialGrid = partial && tab === 'grid'
  const exportBlocked = partial && tab !== 'grid' && tab !== 'days' && tab !== 'months'
  const reportFrame = useRef<HTMLDivElement>(null)
  const [minHeight, setMinHeight] = useState(0)

  function changeTab(value: string) {
    const frame = reportFrame.current
    const page = document.scrollingElement
    if (frame && page && page.scrollTop > 0) {
      const spare = page.scrollHeight - page.clientHeight - page.scrollTop
      setMinHeight(Math.max(0, Math.ceil(frame.getBoundingClientRect().height - spare)))
    }
    setTab(value as Tab)
  }

  useEffect(() => {
    const frame = reportFrame.current
    const panel = frame?.lastElementChild
    const page = document.scrollingElement
    if (!minHeight || !frame || !panel || !page) return

    // Release the extra height once the real content can retain the current scroll position.
    const releaseSpace = () => {
      const reserved = frame.getBoundingClientRect().bottom - panel.getBoundingClientRect().bottom
      const maxScroll = Math.max(0, page.scrollHeight - page.clientHeight - reserved)
      if (page.scrollTop <= maxScroll) setMinHeight(0)
    }
    const observer = new ResizeObserver(releaseSpace)
    observer.observe(panel)
    window.addEventListener('scroll', releaseSpace, { passive: true })
    window.addEventListener('resize', releaseSpace)
    releaseSpace()
    return () => {
      observer.disconnect()
      window.removeEventListener('scroll', releaseSpace)
      window.removeEventListener('resize', releaseSpace)
    }
  }, [minHeight, tab])

  return (
    <Tabs asChild value={tab} onValueChange={changeTab}>
      <div ref={reportFrame} style={{ minHeight: minHeight || undefined }}>
        <div className="reports-bar">
          <div className="arc-ui studio-control report-tabs">
            <TabsList className="tabs" aria-label={tr('回测报表')}>
              <TabsTrigger value="grid">
                {tr('网格结果')} <span className="count">{gridCount}</span>
              </TabsTrigger>
              {!!report?.extraResults?.length && <TabsTrigger value="ranges">{tr('时段对比')}</TabsTrigger>}
              <TabsTrigger value="heat">{tr('参数热图')}</TabsTrigger>
              {signals ? (
                <TabsTrigger value="trades">{tr('成交明细')}</TabsTrigger>
              ) : (
                <TabsTrigger value="ic">{tr('因子分析')}</TabsTrigger>
              )}
              <TabsTrigger value="months">{tr('月度收益')}</TabsTrigger>
              <TabsTrigger value="days">{tr('逐日明细')}</TabsTrigger>
            </TabsList>
          </div>
          {report && (row || (tab === 'grid' && gridCount > 0)) && (
            <div className="row end">
              {canFilter && row ? (
                <button
                  className={'button compact' + (show || filters ? ' active' : '')}
                  type="button"
                  aria-expanded={show}
                  onClick={() => setShow(!show)}
                >
                  <ListFilter size={15} />
                  {tr('筛选')}
                  {filters > 0 ? ' ' + filters : ''}
                  {show ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </button>
              ) : row && tab !== 'ranges' ? (
                <span className="subtle">{tr('组合 #{0}', idLabel(row.id))}</span>
              ) : null}
              {tab !== 'trades' && (
                <Button
                  className="arc-ui studio-control button compact"
                  variant="secondary"
                  size="sm"
                  type="button"
                  disabled={exportBlocked || (tab === 'grid' && gridCount === 0)}
                  title={exportBlocked ? tr('请在回测完成后导出全量网格') : undefined}
                  onClick={() => exportCsv(report, row, tab, rangeIndex)}
                >
                  <Download size={15} aria-hidden="true" />
                  {partialGrid ? tr('导出已完成 CSV') : tr('导出 CSV')}
                </Button>
              )}
            </div>
          )}
        </div>
        {run?.extraResults?.length && tab !== 'ranges' ? (
          <div className="filters period-toolbar">
            <SelectField
              className="inline-select"
              label={tr('报表时段')}
              value={String(rangeIndex)}
              onValueChange={(v) => changeRange(+v)}
              options={dateWindows(run.config).map((r, i) => ({
                value: String(i),
                label: rangeLabel(i) + '　' + rangeText(r),
              }))}
            />
            <span className="subtle">{tr('导出当前时段 · 全部时段请在「时段对比」中导出')}</span>
          </div>
        ) : null}
        {run?.riskFree && <p className="subtle report-risk-free">{riskFreeText(run.riskFree)}</p>}
        {run && row && show && canFilter && (
          <div className="filters">
            <div className="arc-ui studio-control report-checks">
              <Checkbox
                label={tr('仅正收益')}
                checked={filter.profit}
                onCheckedChange={(checked) => setFilter({ ...filter, profit: checked === true })}
              />
              {!signals && (
                <Checkbox
                  label={tr('仅正 IC')}
                  checked={filter.ic}
                  onCheckedChange={(checked) => setFilter({ ...filter, ic: checked === true })}
                />
              )}
            </div>
            <label>
              {tr('最低夏普')}{' '}
              <Input
                type="number"
                step="0.1"
                value={filter.sharpe}
                onChange={(e) => setFilter({ ...filter, sharpe: e.target.value })}
              />
            </label>
            <button type="button" className="plain accent" onClick={() => setFilter(clean)}>
              {tr('清空筛选')}
            </button>
            <span className="subtle">
              {partialGrid ? tr('导出包含全部已保存组合') : tr('导出包含全部组合')}
            </span>
            <IconButton icon={X} label={tr('收起筛选')} className="end" onClick={() => setShow(false)} />
          </div>
        )}
        <TabsContent forceMount value={tab} className="report-body">
          {run && canFilter ? (
            <GridTable
              key={tab}
              rowId={rowId}
              run={run}
              rangeIndex={rangeIndex}
              isIC={tab === 'ic'}
              select={select}
              filter={filter}
              reset={() => setFilter(clean)}
              onApply={onApply}
            />
          ) : report && tab === 'ranges' ? (
            <PeriodResults
              report={report}
              rowId={rowId}
              index={rangeIndex}
              change={changeRange}
              select={select}
            />
          ) : report && run && row ? (
            tab === 'trades' ? (
              partial ? (
                <p className="table-note" role="status">
                  {tr('回测完成后可查看成交明细。')}
                </p>
              ) : row.id === rowId ? (
                <Trades key={rangeIndex + '-' + row.id} run={run} row={row} rangeIndex={rangeIndex} />
              ) : (
                <p className="table-note" role="status">
                  {tr('正在加载')}
                </p>
              )
            ) : tab === 'months' ? (
              <Monthly row={row} />
            ) : tab === 'days' ? (
              <Daily key={rangeIndex + '-' + row.id} row={row} run={run} />
            ) : tab === 'heat' ? (
              <Sensitivity run={run} row={row} select={select} rangeIndex={rangeIndex} />
            ) : null
          ) : (
            <Empty
              title={tr('暂无报告')}
              detail={tr('完成首次回测后，所有参数组合的结果将在这里列出。')}
              icon={Table2}
            />
          )}
        </TabsContent>
      </div>
    </Tabs>
  )
}
