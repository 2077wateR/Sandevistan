import { templateName } from './display.ts'
import { serviceText } from './serviceText.ts'
import { tr } from './i18n.ts'
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Maximize2, ChartNoAxesCombined, ChartSpline, Clock3, LoaderCircle, CircleAlert } from 'lucide-react'
import {
  type RunView as Run,
  type Job,
  type Row,
  type Field,
  type Metric,
  type Mode,
  deviceSpeed,
  policyName,
  metric,
  metricLabels,
  colorOf,
  pct,
  num,
  idLabel,
  paramsText,
} from './model.ts'
import { Empty, IconButton, Info, Loading, Segmented, SelectField } from './ui.tsx'
import { JumpToRow } from './StreamControls.tsx'
import { PeriodSwitch } from './PeriodSwitch.tsx'
import { Progress } from './prism/shared/arc/free/progress/progress'

const mainFields: Field[] = ['total', 'annual_return', 'sharpe', 'max_drawdown', 'win_rate']

export function MetricsStrip({ row, signals = false }: { row: Row; signals?: boolean }) {
  const fields: Field[] = signals ? [...mainFields.slice(0, -1), 'trade_win_rate'] : mainFields
  const tips: Partial<Record<Field, string>> = {
    total: tr('区间内每日扣费收益复合增长后的总收益率。'),
    annual_return: tr('以每年 252 个交易日将区间收益复合年化。'),
    sharpe: tr('日均收益 ÷ 日收益标准差 × √252。无风险利率按 0 计算。'),
    max_drawdown: tr('净值从历史高点到之后低点的最大跌幅，含初始净值 1。'),
    trade_win_rate: tr('扣除双边费用后盈利的平仓笔数占全部平仓笔数的比例。期末未平仓不参与计算。'),
    win_rate: tr('扣费后日收益大于 0 的交易日占比。'),
  }
  return (
    <dl className="metrics">
      {fields.map((k) => (
        <div key={k}>
          <dt>
            <Info label={metricLabels[k]} text={tips[k]!} />
          </dt>
          <dd className={colorOf(k, row.metrics[k])}>{metric(k, row.metrics[k])}</dd>
        </div>
      ))}
    </dl>
  )
}

function useSize() {
  const ref = useRef<HTMLDivElement>(null)
  const [size, set] = useState({ width: 610, height: 245 })
  useEffect(() => {
    const el = ref.current!
    const observer = new ResizeObserver(([e]) => {
      if (e.contentRect.width > 0 && e.contentRect.height > 0)
        set({ width: Math.round(e.contentRect.width), height: Math.round(e.contentRect.height) })
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return [ref, size] as const
}

function line(values: Metric[], x: (i: number) => number, y: (v: number) => number) {
  let path = '',
    start = true
  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (v == null || !Number.isFinite(v)) {
      start = true
      continue
    }
    path += (start ? 'M' : 'L') + x(i).toFixed(2) + ',' + y(v).toFixed(2)
    start = false
  }
  return path
}

export function Sparkline({ values }: { values: Metric[] }) {
  const id = useId()
  const valid = values.filter((v): v is number => v !== null)
  if (!valid.length) return <span>—</span>
  const max = Math.max(...valid),
    min = Math.min(...valid)
  const path = line(
    values,
    (i) => (i * 94) / Math.max(1, values.length - 1),
    (v) => (max === min ? 14 : 25 - (22 * (v - min)) / (max - min)),
  )
  return (
    <svg
      aria-hidden="true"
      className="sparkline"
      width="94"
      height="28"
      viewBox="0 0 94 28"
      preserveAspectRatio="none"
    >
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".20" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={path + 'L94,28L0,28Z'} fill={'url(#' + id + ')'} />
      <path d={path} stroke="currentColor" strokeWidth="1.35" fill="none" strokeLinejoin="round" />
    </svg>
  )
}

function ticks(series: Metric[], count: number) {
  let lo = 0,
    hi = 0
  for (const n of series)
    if (n !== null) {
      lo = Math.min(lo, n)
      hi = Math.max(hi, n)
    }
  if (lo === hi) {
    lo -= 0.01
    hi += 0.01
  }
  const rough = (hi - lo) / count
  const unit = Math.pow(10, Math.floor(Math.log10(rough)))
  const step = ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((n) => n * unit >= rough) ?? 10) * unit
  const bottom = Math.floor(lo / step),
    top = Math.ceil(hi / step)
  return {
    low: bottom * step,
    high: top * step,
    marks: Array.from({ length: top - bottom + 1 }, (_, i) => (bottom + i) * step),
    step,
  }
}

const chartModes = () =>
  [
    ['gain', tr('收益曲线')],
    ['draw', tr('回撤')],
    ['daily', tr('日收益')],
    ['ic', 'IC'],
  ] as const
export type ChartMode = ReturnType<typeof chartModes>[number][0]
export function Plot({
  run,
  row,
  mode,
  change,
}: {
  run: Run
  row: Row
  mode: ChartMode
  change: (v: ChartMode) => void
}) {
  const [ref, { width, height }] = useSize()
  const [hover, setHover] = useState<number | null>(null)
  const [compare, setCompare] = useState(true)
  const id = useId(),
    n = run.dates.length,
    last = n - 1
  const dates = run.dates
  const primary = row.curves[mode],
    secondary = mode === 'ic' ? row.curves.rankIc : run.benchmark[mode]
  const names: Record<Mode, string> = {
    gain: tr('策略收益'),
    draw: tr('策略回撤'),
    daily: tr('日收益'),
    ic: 'IC',
    rankIc: 'Rank IC',
    turnover: tr('换手率'),
  }
  const secondaryName = mode === 'ic' ? 'Rank IC' : tr('等权基准')
  const compact = width < 470,
    left = compact ? 42 : 51,
    top = 12,
    bottom = height - 31,
    end = width - (compact ? 10 : 15)
  const chartWidth = Math.max(1, end - left),
    chartHeight = Math.max(1, bottom - top)
  const { low, high, marks, step } = useMemo(
    () => ticks(compare ? [...primary, ...secondary] : primary, height > 265 ? 6 : 5),
    [primary, secondary, compare, height],
  )
  const x = (i: number) => left + (i * chartWidth) / last
  const y = (v: number) => bottom - ((v - low) * chartHeight) / (high - low)
  const paths = useMemo(
    () => [line(primary, x, y), line(secondary, x, y)],
    [primary, secondary, width, height, low, high],
  )
  const division = Math.min(Math.max(1, Math.floor(chartWidth / (compact ? 84 : 102))), last)
  const xTicks = Array.from({ length: division + 1 }, (_, i) => Math.round((i * last) / division))
  const dateLabel = (i: number) => {
    if (n < 125) return dates[i].slice(5)
    return dates[i].slice(0, 7).replace('-', '.')
  }
  const fmt = (v: Metric) => (mode === 'ic' ? num(v, 4) : pct(v, true))
  const pointerIndex = (clientX: number) => {
    const rect = ref.current!.getBoundingClientRect()
    return Math.min(last, Math.max(0, Math.round(((clientX - rect.left - left) * last) / chartWidth)))
  }
  const focus = hover === null ? null : Math.min(hover, last)
  const position = focus ?? last
  const a = primary[position],
    b = secondary[position]
  const showArea = mode === 'gain' || mode === 'draw'
  const colour = mode === 'draw' ? 'var(--down)' : 'var(--chart)'
  const axisDigits = Math.min(
    5,
    Math.max(0, Math.ceil(-Math.log10(step * 100)) + Number(!Number.isInteger(step * 100))),
  )
  const areaBase = y(0)
  return (
    <div className="plot-shell">
      <div className="plot-bar">
        <div className="legend">
          <span>
            <i className="line-icon" style={{ color: colour }} />
            {names[mode]}
          </span>
          <button
            type="button"
            title={compare ? tr('隐藏对照曲线') : tr('显示对照曲线')}
            aria-pressed={compare}
            onClick={() => setCompare(!compare)}
          >
            <i className="line-icon reference" />
            {secondaryName}
          </button>
        </div>
        <Segmented
          label={tr('图表指标')}
          items={chartModes().filter(([key]) => run.config.mode !== 'signals' || key !== 'ic')}
          change={(v) => {
            change(v)
            setHover(null)
          }}
          value={mode}
        />
      </div>
      <div
        className="plot"
        ref={ref}
        role="slider"
        aria-label={tr('{0}，左右方向键逐日查看，下方提供逐日明细', names[mode])}
        aria-valuemin={1}
        aria-valuemax={n}
        aria-valuenow={position + 1}
        aria-valuetext={
          dates[position] + ' ' + names[mode] + fmt(a) + (compare ? ' ' + secondaryName + fmt(b) : '')
        }
        tabIndex={0}
        onKeyDown={(e) => {
          const points: Record<string, number> = {
            ArrowLeft: position - 1,
            ArrowRight: position + 1,
            Home: 0,
            End: last,
            PageUp: position + 20,
            PageDown: position - 20,
          }
          if (e.key === 'Escape') setHover(null)
          if (!Object.hasOwn(points, e.key)) return
          e.preventDefault()
          setHover(Math.min(last, Math.max(0, points[e.key])))
        }}
        onFocus={(e) => {
          if (e.currentTarget.matches(':focus-visible')) setHover(last)
        }}
        onBlur={() => setHover(null)}
        onPointerMove={(e) => setHover(pointerIndex(e.clientX))}
        onPointerDown={(e) => setHover(pointerIndex(e.clientX))}
        onPointerLeave={(e) => {
          if (e.pointerType === 'mouse') setHover(null)
        }}
        onPointerCancel={() => setHover(null)}
      >
        <svg width={width} height={height} aria-hidden="true" className="curve">
          <defs>
            <linearGradient
              id={id}
              x1="0"
              y1={mode === 'draw' ? '100%' : '0%'}
              x2="0"
              y2={mode === 'draw' ? '0%' : '100%'}
            >
              <stop stopColor={colour} stopOpacity=".21" />
              <stop offset=".62" stopColor={colour} stopOpacity=".085" />
              <stop offset="1" stopColor={colour} stopOpacity=".012" />
            </linearGradient>
          </defs>
          {marks.map((v, i) => (
            <g key={i}>
              <line
                x1={left}
                x2={end}
                y1={y(v)}
                y2={y(v)}
                className={'grid-line ' + (v === 0 ? 'zero' : '')}
              />
              <text x={left - 10} y={y(v)} textAnchor="end" dominantBaseline="central">
                {mode === 'ic' ? num(v, 2) : pct(v, false, axisDigits)}
              </text>
            </g>
          ))}
          {xTicks.map((i, k) => (
            <text
              key={i}
              x={x(i)}
              y={height - 5}
              textAnchor={k === 0 ? 'start' : k === division ? 'end' : 'middle'}
            >
              {dateLabel(i)}
            </text>
          ))}
          {showArea && (
            <path d={paths[0] + ` L${end} ${areaBase} L${left} ${areaBase} Z`} fill={'url(#' + id + ')'} />
          )}
          {compare && (
            <path
              className="plot-line reference"
              d={paths[1]}
              stroke="var(--benchmark)"
              strokeWidth={showArea ? 1.8 : 1.2}
              strokeDasharray={showArea ? '5 4' : '3 2'}
            />
          )}
          <path className="plot-line" d={paths[0]} stroke={colour} strokeWidth={showArea ? 2.35 : 1.45} />
          {focus !== null && (
            <line
              x1={x(position)}
              x2={x(position)}
              y1={top}
              y2={bottom}
              stroke="var(--hint)"
              strokeDasharray="4 4"
            />
          )}
          {a !== null && (
            <g>
              <circle cx={x(position)} cy={y(a)} r={7} opacity=".16" fill={colour} />
              <circle
                cx={x(position)}
                cy={y(a)}
                r={4}
                fill={colour}
                stroke="var(--surface)"
                strokeWidth="1.8"
              />
            </g>
          )}
          {compare && b !== null && focus !== null && (
            <circle
              cx={x(position)}
              cy={y(b)}
              r="4"
              fill="var(--benchmark)"
              stroke="var(--surface)"
              strokeWidth="1.8"
            />
          )}
        </svg>
        {focus !== null && (
          <div
            className="plot-bubble"
            style={{
              left: Math.max(
                4,
                Math.min(width - 184, x(position) + (x(position) > width * 0.55 ? -195 : 14)),
              ),
              top: 12,
            }}
          >
            <strong>{dates[position]}</strong>
            <div>
              <span>{names[mode]}</span>
              <b style={{ color: colour }}>{fmt(a)}</b>
            </div>
            {compare && (
              <div>
                <span>{secondaryName}</span>
                <b>{fmt(b)}</b>
              </div>
            )}
          </div>
        )}
        {primary.every((v) => v === null) && <span className="no-series">{tr('该区间无有效数据')}</span>}
      </div>
    </div>
  )
}

export function Performance({
  run,
  rangeIndex,
  changeRange,
  rowId,
  row,
  stale,
  mode,
  change,
  select,
  expand,
  job,
  loading,
  error,
  retry,
  revert,
}: {
  run: Run | null
  rangeIndex: number
  changeRange: (index: number) => void
  rowId: number
  row: Row | undefined
  stale: boolean
  mode: ChartMode
  change: (m: ChartMode) => void
  select: (n: number) => void
  expand: () => void
  job: Job | null
  loading: boolean
  error?: string
  retry: () => void
  revert: () => void
}) {
  // A live queue has no fixed per-device target. Show each GPU's contribution
  // to the entire job so its bar never resets when it receives another batch.
  const guided = job?.scheduling?.dispatch === 'guided'
  return (
    <section className="panel performance">
      <div className="panel-head">
        <h2>
          <ChartNoAxesCombined />
          {tr('回测概览')}
        </h2>
        {run?.paged ? (
          <JumpToRow index={rowId} count={run.count!} select={select} />
        ) : (
          run &&
          row && (
            <SelectField
              className="choose-row label-hidden"
              label={tr('查看参数组合')}
              value={String(row.id)}
              displayLabel={tr('组合 #{0}', idLabel(row.id))}
              onValueChange={(v) => select(+v)}
              options={run.rows.map((r) => ({
                value: String(r.id),
                label: '#' + idLabel(r.id) + '　' + paramsText(r.params),
              }))}
            />
          )
        )}
        <div className="row end">
          {job ? (
            <span className="status working">
              <LoaderCircle className="spin" size={14} />
              {job.kind === 'mining' ? tr('策略研究') : tr('{0}/{1} 次', job.done, job.total)}
            </span>
          ) : run?.state === 'paused' ? (
            <span className="status">{tr('已暂停')}</span>
          ) : run ? (
            stale ? (
              <button className="status stale" onClick={revert}>
                <CircleAlert size={14} />
                {tr('上次结果 · 恢复')}
              </button>
            ) : (
              <span className="status completed">
                <i className="dot" />
                {tr('已完成')}{' '}
                <span className="elapsed">
                  <Clock3 size={13} />
                  {num(run.seconds)} s
                </span>
              </span>
            )
          ) : null}
          {run && row && (
            <IconButton label={tr('放大回测图表')} icon={Maximize2} size={16} onClick={expand} />
          )}
        </div>
      </div>
      {job && (
        <div className="jobprogress">
          <progress
            aria-label={job.kind === 'mining' ? tr('研究进度') : tr('回测进度')}
            value={job.done}
            max={job.total}
          />
          <span>
            {job.scheduling?.live && job.scheduling.mode && !job.pausing
              ? policyName(job.scheduling.mode) +
                ' · ' +
                tr('已测速 {0}/{1} 张', job.scheduling.measured, job.scheduling.selected)
              : templateName(job.name) + ' · ' + serviceText(job.message)}
          </span>
        </div>
      )}
      {job?.devices && job.devices.length > 1 && (
        <ul className="gpu-progress arc-ui studio-control" aria-label={tr('各显卡进度')}>
          {job.devices.map((d, i) => (
            <li key={i}>
              <Progress
                label={(d.node || tr('本机')) + ' · GPU ' + d.ordinal}
                value={d.done}
                max={guided ? job.total : d.total}
                showValue={!guided}
              />
              <small>
                {guided ? (
                  <>
                    {tr('已完成 {0} 次', d.done)}
                    {d.phase ? (
                      <> · {deviceSpeed(d)}</>
                    ) : (
                      d.message !== '已完成' && <> · {serviceText(d.message)}</>
                    )}
                  </>
                ) : (
                  tr('{0} / {1} 次 · {2}', d.done, d.total, serviceText(d.message))
                )}
              </small>
            </li>
          ))}
        </ul>
      )}
      {run && <PeriodSwitch run={run} index={rangeIndex} change={changeRange} />}
      {error && (
        <div role="alert" className="warning">
          {error}{' '}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </div>
      )}
      {loading && <Loading label={tr('正在加载曲线')} />}
      {run && row ? (
        <>
          <MetricsStrip row={row} signals={run.config.mode === 'signals'} />
          <Plot run={run} row={row} mode={mode} change={change} />
        </>
      ) : (
        !loading &&
        !error && (
          <Empty
            icon={ChartSpline}
            title={
              run?.stream ? tr('此时段暂无已保存结果') : job ? tr('正在执行 GPU 回测') : tr('尚未运行回测')
            }
            detail={
              job?.stream
                ? tr('首批保存后即可查看排名与曲线。')
                : job
                  ? tr('完成后将自动显示结果。')
                  : run?.stream
                    ? tr('继续时只计算剩余组合')
                    : tr('编辑因子、选择参数，点击运行回测查看收益与风险。')
            }
          />
        )
      )}
    </section>
  )
}
