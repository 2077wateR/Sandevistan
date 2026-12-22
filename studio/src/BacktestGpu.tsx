import { useEffect, useState } from 'react'
import { locale, tr } from './i18n.ts'
import { api, byteSize, cardName, deviceSpeed, type Job, type RunView, type TransferStats } from './model.ts'
import { LineChart, type LineChartDatum } from './prism/shared/arc/free/line-chart/line-chart'
import type { GpuReading } from './useGpuMetrics.ts'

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

function BacktestGpuResults({ run }: { run: RunView }) {
  return (
    <>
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
                  {d.readySeconds !== undefined && <span>{tr('启动 {0} s', d.readySeconds.toFixed(2))}</span>}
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
    </>
  )
}

const historyMs = 120_000
const gapMs = 2500
const timeOptions: Intl.DateTimeFormatOptions = {
  hourCycle: 'h23',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
}

type SampleCard = {
  node: string | null
  ordinal: number
  state: 'starting' | 'live' | 'retry' | 'recheck' | 'missing'
  reading: GpuReading | null
}
type SamplePoint = { at: number; load?: number; memory?: number; breakBefore?: boolean }
type CardHistory = SampleCard & { points: SamplePoint[] }
type History = { id: string; startedAt: number; at: number; cards: CardHistory[] }
type ChartCard = Pick<CardHistory, 'node' | 'ordinal' | 'points'> & Partial<SampleCard>
type SavedHistory = Omit<History, 'cards'> & { cards: ChartCard[] }
type Snapshot = { at: number; cards: SampleCard[] }

const validPercentage = (value: number | null) =>
  value !== null && Number.isFinite(value) && value >= 0 && value <= 100 ? value : undefined

function appendReadings(
  previous: History | undefined,
  id: string,
  startedAt: number,
  snapshot: Snapshot,
): History {
  return {
    id,
    startedAt,
    at: snapshot.at,
    cards: snapshot.cards.map((card, index) => {
      const prior =
        previous?.id === id && previous.startedAt === startedAt ? previous.cards[index] : undefined
      const points = prior?.points.filter((point) => point.at >= snapshot.at - historyMs) ?? []
      const reading = card.reading
      if (reading && reading.sampledAt > (points.at(-1)?.at ?? 0)) {
        const load = validPercentage(reading.utilization)
        const memory = validPercentage(
          reading.used !== null && reading.total && reading.total > 0
            ? (reading.used / reading.total) * 100
            : null,
        )
        points.push({ at: reading.sampledAt, load, memory, breakBefore: prior?.reading === null })
      }
      return { ...card, points }
    }),
  }
}

function useBacktestGpuHistory(job: Job | null) {
  const [history, setHistory] = useState<History>()
  const id = job?.kind !== 'mining' ? job?.id : undefined
  const startedAt = job?.startedAt
  useEffect(() => {
    if (!id || startedAt === undefined) return
    const runId = id
    const start = startedAt
    let active: AbortController | undefined
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      const request = new AbortController()
      active = request
      const began = performance.now()
      const timeout = setTimeout(() => request.abort(), 3500)
      let next: Snapshot | undefined
      try {
        next = await api<Snapshot>('jobs/gpu-metrics', { id: runId, startedAt: start }, request.signal)
      } catch {
        // Retain the last samples on a transient request failure.
      } finally {
        clearTimeout(timeout)
      }
      if (active !== request) return
      active = undefined
      if (next && !next.cards.length) return
      if (next) {
        const snapshot = next
        setHistory((previous) => appendReadings(previous, runId, start, snapshot))
      } else {
        setHistory((previous) =>
          previous?.id === runId && previous.startedAt === start
            ? { ...previous, cards: previous.cards.map((c) => ({ ...c, state: 'retry', reading: null })) }
            : previous,
        )
      }
      const starting = next?.cards.some((card) => card.state === 'starting')
      const interval = starting ? 300 : 1000
      timer = setTimeout(poll, Math.max(100, interval - (performance.now() - began)))
    }
    function visibilityChanged() {
      active?.abort()
      active = undefined
      clearTimeout(timer)
      if (document.visibilityState === 'visible') void poll()
    }
    visibilityChanged()
    document.addEventListener('visibilitychange', visibilityChanged)
    return () => {
      active?.abort()
      active = undefined
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', visibilityChanged)
    }
  }, [id, startedAt])
  return history
}

function useSavedGpuHistory(id?: string) {
  const [history, setHistory] = useState<SavedHistory>()
  useEffect(() => {
    setHistory(undefined)
    if (!id) return
    const controller = new AbortController()
    api<SavedHistory | null>(`runs/${id}/gpu-history`, undefined, controller.signal)
      .then((saved) => {
        if (!controller.signal.aborted && saved?.id === id) setHistory(saved)
      })
      .catch(() => {
        // The report and its device summary remain available without archived samples.
      })
    return () => controller.abort()
  }, [id])
  return history?.id === id ? history : undefined
}

function GpuChart({
  card,
  start,
  end,
  live,
}: {
  card: ChartCard
  start: number
  end: number
  live: boolean
}) {
  const label = (card.node || tr('本机')) + ' · GPU ' + card.ordinal
  const time = new Intl.DateTimeFormat(locale, timeOptions)
  const percentage = (value?: number) => (value === undefined ? '—' : value.toFixed(1) + '%')
  const series = [
    { key: 'load' as const, label: tr('负载'), color: 'var(--accent)' },
    { key: 'memory' as const, label: tr('显存使用比例'), color: 'var(--alert)', dashed: true },
  ]
  const data: LineChartDatum[] = card.points.map(({ at, load, memory }) => ({
    key: String(at),
    label: time.format(at),
    values: { load, memory },
  }))
  const position = (datum: LineChartDatum) => (Number(datum.key) - start) / (end - start)
  const latest = card.points.at(-1)
  const labels = {
    starting: tr('正在采样'),
    retry: tr('监控重试中'),
    recheck: tr('请重新检测'),
    missing: tr('监控不可用'),
    live: tr('实时'),
  }
  const hasReading = latest && (latest.load !== undefined || latest.memory !== undefined)
  const state =
    card.state === 'live' && (!card.reading || !hasReading) ? 'missing' : (card.state ?? 'missing')
  const empty = live ? labels[state] : tr('监控不可用')
  const rightInset = 42
  return (
    <article className="backtest-gpu-card">
      <header>
        <h3>{label}</h3>
        {live && <span>{labels[state]}</span>}
      </header>
      <LineChart
        data={data}
        series={series}
        label={label}
        legend={false}
        height={140}
        rightInset={rightInset}
        pointPosition={position}
        categoryLabel={tr('采样时刻')}
        exploreLabel={tr('{0} · 按时间查看采样', label)}
        formatValue={percentage}
        missingLabel="—"
        emptyLabel={empty}
        renderPlot={({ width, height, reading }) => {
          const plotHeight = height - 40
          const plotWidth = Math.max(1, width - rightInset)
          const y = (value: number) => 6 + (1 - value / 100) * (plotHeight - 28)
          const current = reading?.values ?? (live && !card.reading ? undefined : latest)
          const x = reading ? position(reading) * plotWidth : null
          return (
            <>
              <svg className="backtest-gpu-plot" width="100%" height={plotHeight} aria-hidden="true">
                {[100, 50, 0].map((tick) => (
                  <g key={tick}>
                    <line x1="0" x2={plotWidth} y1={y(tick)} y2={y(tick)} />
                    <text x={plotWidth + 7} y={y(tick) + 4}>
                      {tick}%
                    </text>
                  </g>
                ))}
                {series.map((line) => {
                  let previous: number | undefined
                  const segments: { at: number; x: number; y: number }[][] = []
                  for (const point of card.points) {
                    const value = point[line.key]
                    if (value === undefined) {
                      previous = undefined
                      continue
                    }
                    if (previous === undefined || point.breakBefore || point.at - previous > gapMs)
                      segments.push([])
                    segments.at(-1)!.push({
                      at: point.at,
                      x: ((point.at - start) / (end - start)) * plotWidth,
                      y: y(value),
                    })
                    previous = point.at
                  }
                  return (
                    <g key={line.key} stroke={line.color} fill={line.color}>
                      {segments.map((points) =>
                        points.length === 1 ? (
                          <circle key={points[0].at} cx={points[0].x} cy={points[0].y} r="2" />
                        ) : (
                          <polyline
                            key={points[0].at}
                            fill="none"
                            strokeWidth="1.8"
                            strokeDasharray={line.dashed ? '4 3' : undefined}
                            points={points
                              .map((point) => point.x.toFixed(1) + ',' + point.y.toFixed(1))
                              .join(' ')}
                          />
                        ),
                      )}
                    </g>
                  )
                })}
                {x !== null && <line x1={x} x2={x} y1={y(100)} y2={y(0)} className="backtest-gpu-cursor" />}
                <text x="0" y={plotHeight - 3}>
                  {time.format(start)}
                </text>
                <text x={plotWidth} y={plotHeight - 3} textAnchor="end">
                  {time.format(end)}
                </text>
              </svg>
              {!data.length && <span className="backtest-gpu-empty">{empty}</span>}
              <div className="backtest-gpu-legend">
                {series.map((line) => (
                  <span key={line.key} data-series={line.key}>
                    {line.label} <b>{percentage(current?.[line.key])}</b>
                  </span>
                ))}
                {reading && <time>{reading.label}</time>}
              </div>
            </>
          )
        }}
      />
    </article>
  )
}

export function BacktestGpu({
  job,
  run,
  reportId,
}: {
  job: Job | null
  run: RunView | null
  reportId?: string
}) {
  const history = useBacktestGpuHistory(job)
  const backtest = job && job.kind !== 'mining' ? job : null
  const saved = useSavedGpuHistory(backtest ? undefined : reportId)
  const matching =
    saved ??
    (history &&
    (backtest
      ? history.id === backtest.id && history.startedAt === backtest.startedAt
      : history.id === reportId)
      ? history
      : undefined)
  const at = matching?.at ?? backtest?.startedAt
  const start =
    saved?.startedAt ?? (at === undefined ? 0 : Math.max(at - historyMs, matching?.startedAt ?? at))
  const end = Math.max(start + 1000, at ?? 0)
  const cards: ChartCard[] =
    matching?.cards ??
    (backtest?.startedAt === undefined
      ? []
      : (backtest.devices ?? []).map(({ node, ordinal }) => ({
          node,
          ordinal,
          points: [],
          state: 'starting',
          reading: null,
        })))
  return (
    <>
      {!!cards.length && (
        <section className="backtest-gpus arc-ui studio-control" aria-label={tr('回测 GPU 监控')}>
          {cards.map((card, rank) => (
            <GpuChart
              key={`${matching?.startedAt ?? backtest?.startedAt}:${rank}`}
              card={card}
              start={start}
              end={end}
              live={!!backtest}
            />
          ))}
        </section>
      )}
      {!backtest && run && run.state !== 'running' && <BacktestGpuResults run={run} />}
    </>
  )
}
