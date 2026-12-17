import { strategyName, datasetName, nodeName } from './display.ts'
import { serviceText } from './serviceText.ts'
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
import { Tabs, TabsList, TabsTrigger, TabsContent } from './prism/shared/arc/free/tabs/tabs'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { useEffect, useState } from 'react'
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
  portfolioLabel,
  signalGrid,
  reportFields,
  reportLabel,
  type Row,
  type Brief,
  type RunView as Run,
  type TransferStats,
  cardName,
  byteSize,
  deviceSpeed,
  policyName,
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

function TransferSummary({ stats }: { stats: TransferStats }) {
  const saved = stats.panelBytes + stats.kernelBytes - stats.panelUploaded - stats.kernelUploaded
  return (
    <div className="gpu-traffic">
      <span>{tr('上传 {0} · 下载 {1}', byteSize(stats.sent), byteSize(stats.received))}</span>
      {stats.dailyVersion && (
        <span>
          {tr('读取副本 {0} · 面板上传 {1}', byteSize(stats.dailyBytes ?? 0), byteSize(stats.panelUploaded))}
          {' · '}
          {tr('远端计算因子 {0} 组', stats.remoteFactors ?? 0)}
          {!!stats.localFactors && ' · ' + tr('本机辅助 {0} 组', stats.localFactors)}
        </span>
      )}
      {!!stats.residentBytes && <span>{tr('显存复用少传 {0}', byteSize(stats.residentBytes))}</span>}
      {stats.cacheEnabled ? (
        <>
          <span>
            {tr('缓存命中 {0} 次 · 增量 {1} 次 · 少传 {2}', stats.hits, stats.patches, byteSize(saved))}
          </span>
          <span>
            {tr('行情与因子 {0} · 内核 {1}', byteSize(stats.panelUploaded), byteSize(stats.kernelUploaded))}
          </span>
          {stats.unsaved > 0 && <span>{tr('{0} 个数据块未能写入缓存', stats.unsaved)}</span>}
        </>
      ) : stats.cacheRequested ? (
        <span>{tr('远端缓存不可用，已直接传输')}</span>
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
                tr('等权基准'),
                tr('当日收益'),
                tr('基准当日'),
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
                <TableCell>{pct(run.benchmark.gain[i], true)}</TableCell>
                <TableCell className={tone(c.daily[i])}>{pct(c.daily[i], true)}</TableCell>
                <TableCell>{pct(run.benchmark.daily[i], true)}</TableCell>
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
  const { data, error, retry } = useStreamQuery<{ rows: Brief[]; count: number; offset: number }>(
    'runs/page',
    run.paged
      ? {
          id: run.id,
          window: rangeIndex,
          offset: current * size,
          limit: size,
          ...order,
          ...filter,
          sharpe: filter.sharpe ? Number(filter.sharpe) : null,
        }
      : null,
    run.counts?.[rangeIndex],
  )
  const count = run.paged ? (data?.count ?? 0) : local.length
  const page = data ? data.offset / size : Math.min(current, Math.max(0, Math.ceil(count / size) - 1))
  const rows = run.paged ? (data?.rows ?? []) : local.slice(page * size, page * size + size)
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
      <TableScroll label={isIC ? tr('因子表现') : tr('参数组合表现')}>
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
        <Table className="grid-table">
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
      {error ? (
        <div className="warning" role="alert">
          {error}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </div>
      ) : run.paged && !data ? (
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
      ) : (
        <Pages count={count} index={page} size={size} change={setPage} />
      )}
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
  return (
    <Tabs asChild value={tab} onValueChange={(value) => setTab(value as Tab)}>
      <section className="panel reports">
        <div className="reports-bar">
          <div className="arc-ui studio-control report-tabs">
            <TabsList className="tabs" aria-label={tr('回测报表')}>
              <TabsTrigger value="grid">
                {tr('网格结果')}{' '}
                <span className="count">{run?.counts?.[rangeIndex] ?? run?.rows.length ?? 0}</span>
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
                  {tr('筛选')}
                  {filters > 0 ? ' ' + filters : ''}
                  {show ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </button>
              ) : tab !== 'ranges' ? (
                <span className="subtle">{tr('组合 #{0}', idLabel(row.id))}</span>
              ) : null}
              {tab !== 'trades' && (
                <button
                  className="button compact"
                  type="button"
                  disabled={partial && tab !== 'days' && tab !== 'months'}
                  title={
                    partial && tab !== 'days' && tab !== 'months'
                      ? tr('请在回测完成后导出全量网格')
                      : undefined
                  }
                  onClick={() => exportCsv(report, row, tab, rangeIndex)}
                >
                  <Download size={15} />
                  {tr('导出 CSV')}
                </button>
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
            <span className="subtle">{tr('导出包含全部组合')}</span>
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
        {run && run.dates.length > 0 && (
          <div className="report-source">
            <Check size={13} />{' '}
            {tr(
              '{0} · {1} 个标的 · {2} 至 {3} ·',
              datasetName(run.source),
              run.source.count.toLocaleString(locale),
              run.baseDate,
              run.dates.at(-1),
            )}{' '}
            {nodeName(run.node)} · {serviceText(run.device)}
          </div>
        )}
        {run?.scheduling && (
          <div className="gpu-routing" role="status">
            {run.scheduling.live && run.scheduling.mode
              ? policyName(run.scheduling.mode) +
                ' · ' +
                tr('已测速 {0}/{1} 张', run.scheduling.measured, run.scheduling.selected) +
                ' · ' +
                serviceText(run.scheduling.reason)
              : tr(
                  run.scheduling.dispatch === 'guided'
                    ? '动态分配 · {0} · 使用 {1}/{2} 张'
                    : '智能调度 · {0} · 使用 {1}/{2} 张',
                  serviceText(run.scheduling.reason),
                  run.scheduling.used,
                  run.scheduling.selected,
                )}
          </div>
        )}
        {run?.transfer && !run.devices && <TransferSummary stats={run.transfer} />}
        {run?.devices && (
          <ul className="gpu-results" aria-label={tr('本次回测显卡分工')}>
            {run.devices.map((d, i) => (
              <li key={i}>
                <span>
                  {d.node || tr('本机')} · GPU {d.ordinal} · {cardName(d.device)}
                </span>
                <b>{tr('{0} 次 · {1} s', d.total, d.seconds.toFixed(2))}</b>
                {d.rate !== undefined && (
                  <div className="gpu-traffic">
                    <span>{deviceSpeed(d)}</span>
                    {d.readySeconds !== undefined && (
                      <span>{tr('启动 {0} s', d.readySeconds.toFixed(2))}</span>
                    )}
                    {d.probeSeconds !== undefined && (
                      <span>{tr('首批 {0} 组 · {1} s', d.probeCount ?? 0, d.probeSeconds.toFixed(2))}</span>
                    )}
                  </div>
                )}
                {d.transfer && <TransferSummary stats={d.transfer} />}
              </li>
            ))}
          </ul>
        )}
      </section>
    </Tabs>
  )
}
