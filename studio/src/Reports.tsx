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
import { Tabs, TabsList, TabsTrigger, TabsContent } from './prism/shared/arc/free/tabs/tabs'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { useState } from 'react'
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
  Check,
  ChartNoAxesColumn,
} from 'lucide-react'
import {
  type Row,
  type Run,
  type TransferStats,
  cardName,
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
import { Sensitivity } from './Sensitivity.tsx'
import { PeriodResults } from './PeriodResults.tsx'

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

function byteSize(bytes: number) {
  if (bytes < 1000) return bytes + ' B'
  if (bytes < 1e6) return (bytes / 1000).toFixed(2) + ' KB'
  if (bytes < 1e9) return (bytes / 1e6).toFixed(2) + ' MB'
  return (bytes / 1e9).toFixed(2) + ' GB'
}

function TransferSummary({ stats }: { stats: TransferStats }) {
  const saved = stats.panelBytes + stats.kernelBytes - stats.panelUploaded - stats.kernelUploaded
  return (
    <div className="gpu-traffic">
      <span>
        上传 {byteSize(stats.sent)} · 下载 {byteSize(stats.received)}
      </span>
      {stats.cacheEnabled ? (
        <>
          <span>
            缓存命中 {stats.hits} 次 · 增量 {stats.patches} 次 · 少传 {byteSize(saved)}
          </span>
          <span>
            行情与因子 {byteSize(stats.panelUploaded)} · 内核 {byteSize(stats.kernelUploaded)}
          </span>
          {stats.unsaved > 0 && <span>{stats.unsaved} 个数据块未能写入缓存</span>}
        </>
      ) : stats.cacheRequested ? (
        <span>远端缓存不可用，已直接传输</span>
      ) : null}
    </div>
  )
}

function Daily({ run, row }: { run: Run; row: Row }) {
  const [reverse, setReverse] = useState(true)
  const [page, setPage] = useState(0)
  const { curves: c } = row
  const indices = run.dates.map((_, i) => i)
  if (reverse) indices.reverse()
  return (
    <>
      <div className="table-scroll" role="region" aria-label="逐日明细" tabIndex={0}>
        <Table>
          <TableCaption className="sr-only">组合 {idLabel(row.id)} 逐日明细</TableCaption>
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
                  结算日{reverse ? <ArrowDown /> : <ArrowUp />}
                </button>
              </TableHead>
              {['累计收益', '等权基准', '当日收益', '基准当日', '策略回撤', '双边换手', 'IC', 'Rank IC'].map(
                (title) => (
                  <TableHead scope="col" key={title}>
                    {title}
                  </TableHead>
                ),
              )}
            </TableRow>
          </TableHeader>
          <TableBody>
            {indices.slice(page * size, page * size + size).map((i) => (
              <TableRow key={i}>
                <TableHead scope="row">{run.dates[i]}</TableHead>
                <TableCell className={tone(c.gain[i])}>{pct(c.gain[i], true)}</TableCell>
                <TableCell>{pct(run.benchmark.gain[i], true)}</TableCell>
                <TableCell className={tone(c.daily[i])}>{pct(c.daily[i], true)}</TableCell>
                <TableCell>{pct(run.benchmark.daily[i], true)}</TableCell>
                <TableCell className={tone(c.draw[i])}>{pct(c.draw[i])}</TableCell>
                <TableCell>{pct(c.turnover[i])}</TableCell>
                <TableCell>{num(c.ic[i], 4)}</TableCell>
                <TableCell>{num(c.rankIc[i], 4)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <Pages count={indices.length} index={page} size={size} change={setPage} label="个交易日" />
    </>
  )
}

function Monthly({ row }: { row: Row }) {
  const years = Object.keys(row.periods)
    .filter((k) => k.length === 4)
    .sort()
    .reverse()
  const months = Array.from({ length: 12 }, (_, i) => idLabel(i))
  return (
    <div className="table-scroll" role="region" aria-label="月度收益" tabIndex={0}>
      <table className="heatmap">
        <caption className="sr-only">组合 {idLabel(row.id)} 各月扣费后复合收益</caption>
        <thead>
          <tr>
            <th scope="col">年份</th>
            {months.map((m) => (
              <th scope="col" key={m}>
                {+m} 月
              </th>
            ))}
            <th scope="col">年内累计</th>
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
      <p className="table-note">按收益结算日归入月份，年内累计仅涵盖回测区间。横线代表没有数据。</p>
    </div>
  )
}

type GridSort = { field: string; title: string; direction: 'ascending' | 'descending' }

const sortActions = {
  default: { Icon: ArrowUpDown, next: 'ascending', description: '升序排列' },
  ascending: { Icon: ArrowUp, next: 'descending', description: '降序排列' },
  descending: { Icon: ArrowDown, next: null, description: '恢复默认排序' },
} as const

function GridTable({
  run,
  row,
  select,
  isIC,
  filter,
  reset,
  onApply,
}: {
  run: Run
  row: Row
  select: (id: number) => void
  isIC: boolean
  filter: { profit: boolean; ic: boolean; sharpe: string }
  reset: () => void
  onApply: (row: Row) => void
}) {
  const cols = isIC ? factor : main
  const defaultField = isIC ? 'ic_mean' : 'sharpe'
  const [sort, setSort] = useState<GridSort | null>(null)
  const order: GridSort = sort ?? {
    field: defaultField,
    title: metricLabels[defaultField],
    direction: 'descending',
  }
  const [detail, setDetail] = useState<Row | null>(null)
  const [current, setPage] = useState(0)
  const axes = run.config.axes
  const read = (r: Row, key: string): Metric =>
    key === 'id' ? r.id : key.startsWith('p:') ? r.params[key.slice(2)] : r.metrics[key as Field]
  const rows = run.rows.filter(
    (r) =>
      (!filter.profit || (r.metrics.total ?? 0) > 0) &&
      (!filter.ic || (r.metrics.ic_mean ?? 0) > 0) &&
      (!filter.sharpe || (r.metrics.sharpe ?? -Infinity) >= Number(filter.sharpe)),
  )
  rows.sort((a, b) => {
    const l = read(a, order.field),
      r = read(b, order.field)
    if (l === r) return a.id - b.id
    if (l == null) return 1
    if (r == null) return -1
    return (l - r) * (order.direction === 'descending' ? -1 : 1)
  })
  const page = Math.min(current, Math.max(0, Math.ceil(rows.length / size) - 1))
  const header = (field: string, title: string) => {
    const direction = sort?.field === field ? sort.direction : undefined
    const { Icon, next, description } = sortActions[direction ?? 'default']
    return (
      <TableHead key={field} scope="col" aria-sort={direction}>
        <button
          type="button"
          aria-description={description}
          onClick={() => {
            setSort(next ? { field, title, direction: next } : null)
            setPage(0)
          }}
        >
          {title}
          <Icon aria-hidden="true" />
        </button>
      </TableHead>
    )
  }
  const value = (r: Row, key: Field) => (
    <td key={key} className={colorOf(key, r.metrics[key])}>
      {metric(key, r.metrics[key])}
    </td>
  )
  return (
    <>
      <div
        className="table-scroll"
        role="region"
        aria-label={isIC ? '因子表现' : '参数组合表现'}
        tabIndex={0}
      >
        <span role="status" className="sr-only">
          {sort ? '按' : '默认按'}
          {order.title}
          {order.direction === 'ascending' ? '升序' : '降序'}排列
        </span>
        <Table className="grid-table">
          <TableCaption className="sr-only">
            {isIC ? '因子分析' : '网格回测结果'}，选择组合可同步切换曲线
          </TableCaption>
          <TableHeader>
            <TableRow>
              {header('id', '组合')}
              {axes.map((a) => header('p:' + a.name, a.name))}
              {cols.map((key) => header(key, metricLabels[key]))}
              {!isIC && <TableHead scope="col">收益走势</TableHead>}
              <TableHead scope="col">操作</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.slice(page * size, page * size + size).map((r) => (
              <TableRow
                key={r.id}
                data-selected={r.id === row.id}
                onClick={() => select(r.id)}
                className="selectable"
              >
                <TableHead scope="row">
                  <button
                    type="button"
                    className="choose"
                    aria-label={'查看组合 ' + idLabel(r.id)}
                    aria-pressed={r.id === row.id}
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
                    <Sparkline values={r.curves.gain} />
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
                    详情
                  </button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      {!rows.length ? (
        <Empty title="没有符合条件的组合" icon={ScanSearch}>
          <button type="button" className="button" onClick={reset}>
            清空筛选
          </button>
        </Empty>
      ) : (
        <Pages count={rows.length} label="组" index={page} size={size} change={setPage} />
      )}
      {detail && (
        <Modal
          title={'组合 #' + idLabel(detail.id) + '  ·  ' + run.config.name}
          close={() => setDetail(null)}
          icon={ChartNoAxesColumn}
        >
          <div className="modal-body">
            <p className="param-summary">{paramsText(detail.params)}</p>
            <dl className="detail-grid">
              {[...pinned, ...(Object.keys(metricLabels) as Field[]).filter((k) => !pinned.includes(k))].map(
                (k) => (
                  <div key={k}>
                    <dt>{metricLabels[k]}</dt>
                    <dd className={colorOf(k, detail.metrics[k])}>{metric(k, detail.metrics[k])}</dd>
                  </div>
                ),
              )}
            </dl>
            <p className="subtle">
              {run.source.name} · {run.baseDate} 至 {run.dates.at(-1)} · {run.dates.length} 个结算日
            </p>
            <p className="subtle">
              {run.config.mode === 'long_short' ? '五分组多空' : 'Top ' + run.config.topK} · 每{' '}
              {run.config.rebalance} 日调仓 · 单边 {run.config.feeBps} bp · 滞后 {run.config.lag} 日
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
              查看曲线
            </button>
            <button
              type="button"
              className="button primary"
              onClick={() => {
                onApply(detail)
                setDetail(null)
              }}
            >
              用此组合新建策略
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
  row,
  select,
  tab,
  setTab,
  onApply,
}: {
  report: Run | null
  rangeIndex: number
  changeRange: (index: number) => void
  row: Row | undefined
  select: (id: number) => void
  tab: Tab
  setTab: (tab: Tab) => void
  onApply: (row: Row) => void
}) {
  const [show, setShow] = useState(false)
  const run = report && periodView(report, rangeIndex)
  const [filter, setFilter] = useState(clean)
  const filters = Number(filter.ic) + Number(filter.profit) + Number(!!filter.sharpe)
  const canFilter = tab === 'grid' || tab === 'ic'
  return (
    <Tabs asChild value={tab} onValueChange={(value) => setTab(value as Tab)}>
      <section className="panel reports">
        <div className="reports-bar">
          <div className="arc-ui studio-control report-tabs">
            <TabsList className="tabs" aria-label="回测报表">
              <TabsTrigger value="grid">
                网格结果 <span className="count">{run?.rows.length ?? 0}</span>
              </TabsTrigger>
              {!!report?.extraResults?.length && <TabsTrigger value="ranges">时段对比</TabsTrigger>}
              <TabsTrigger value="heat">参数热图</TabsTrigger>
              <TabsTrigger value="ic">因子分析</TabsTrigger>
              <TabsTrigger value="months">月度收益</TabsTrigger>
              <TabsTrigger value="days">逐日明细</TabsTrigger>
            </TabsList>
          </div>
          {report && row && (
            <div className="row end">
              {canFilter ? (
                <button
                  className={'button compact' + (show || filters ? ' active' : '')}
                  type="button"
                  aria-expanded={show}
                  onClick={() => setShow(!show)}
                >
                  <ListFilter size={15} />
                  筛选{filters > 0 ? ' ' + filters : ''}
                  {show ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </button>
              ) : tab !== 'ranges' ? (
                <span className="subtle">组合 #{idLabel(row.id)}</span>
              ) : null}
              <button
                className="button compact"
                type="button"
                onClick={() => exportCsv(report, row, tab, rangeIndex)}
              >
                <Download size={15} />
                导出 CSV
              </button>
            </div>
          )}
        </div>
        {run?.extraResults?.length && tab !== 'ranges' ? (
          <div className="filters period-toolbar">
            <SelectField
              className="inline-select"
              label="报表时段"
              value={String(rangeIndex)}
              onValueChange={(v) => changeRange(+v)}
              options={dateWindows(run.config).map((r, i) => ({
                value: String(i),
                label: rangeLabel(i) + '　' + rangeText(r),
              }))}
            />
            <span className="subtle">导出当前时段 · 全部时段请在「时段对比」中导出</span>
          </div>
        ) : null}
        {run && row && show && canFilter && (
          <div className="filters">
            <div className="arc-ui studio-control report-checks">
              <Checkbox
                label="仅正收益"
                checked={filter.profit}
                onCheckedChange={(checked) => setFilter({ ...filter, profit: checked === true })}
              />
              <Checkbox
                label="仅正 IC"
                checked={filter.ic}
                onCheckedChange={(checked) => setFilter({ ...filter, ic: checked === true })}
              />
            </div>
            <label>
              最低夏普{' '}
              <Input
                type="number"
                step="0.1"
                value={filter.sharpe}
                onChange={(e) => setFilter({ ...filter, sharpe: e.target.value })}
              />
            </label>
            <button type="button" className="plain accent" onClick={() => setFilter(clean)}>
              清空筛选
            </button>
            <span className="subtle">导出包含全部组合</span>
            <IconButton icon={X} label="收起筛选" className="end" onClick={() => setShow(false)} />
          </div>
        )}
        <TabsContent forceMount value={tab} className="report-body">
          {report && run && row ? (
            tab === 'ranges' ? (
              <PeriodResults
                report={report}
                row={row}
                index={rangeIndex}
                change={changeRange}
                select={select}
              />
            ) : tab === 'months' ? (
              <Monthly row={row} />
            ) : tab === 'days' ? (
              <Daily key={rangeIndex + '-' + row.id} row={row} run={run} />
            ) : tab === 'heat' ? (
              <Sensitivity run={run} row={row} select={select} />
            ) : (
              <GridTable
                key={tab}
                row={row}
                run={run}
                isIC={tab === 'ic'}
                select={select}
                filter={filter}
                reset={() => setFilter(clean)}
                onApply={onApply}
              />
            )
          ) : (
            <Empty title="暂无报告" detail="完成首次回测后，所有参数组合的结果将在这里列出。" icon={Table2} />
          )}
        </TabsContent>
        {run && (
          <div className="report-source">
            <Check size={13} /> {run.source.name} · {run.source.count.toLocaleString()} 个标的 ·{' '}
            {run.baseDate} 至 {run.dates.at(-1)} · {run.node || '本机'} · {run.device}
          </div>
        )}
        {run?.scheduling && (
          <div className="gpu-routing" role="status">
            智能调度 · {run.scheduling.reason} · 使用 {run.scheduling.used}/{run.scheduling.selected} 张
          </div>
        )}
        {run?.transfer && !run.devices && <TransferSummary stats={run.transfer} />}
        {run?.devices && (
          <ul className="gpu-results" aria-label="本次回测显卡分工">
            {run.devices.map((d, i) => (
              <li key={i}>
                <span>
                  {d.node || '本机'} · GPU {d.ordinal} · {cardName(d.device)}
                </span>
                <b>
                  {d.total} 次 · {d.seconds.toFixed(2)} s
                </b>
                {d.transfer && <TransferSummary stats={d.transfer} />}
              </li>
            ))}
          </ul>
        )}
      </section>
    </Tabs>
  )
}
