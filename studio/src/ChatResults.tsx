import { useEffect, useState } from 'react'
import { ArrowUpRight, FilePlus2, Repeat2 } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import {
  Table,
  TableHeader,
  TableRow,
  TableHead,
  TableBody,
  TableCell,
} from './prism/shared/dashboardcn/primitives/table'
import { Loading } from './ui.tsx'
import { tr } from './i18n.ts'
import { serviceText } from './serviceText.ts'
import { datasetLabel, strategyName } from './display.ts'
import {
  api,
  dateWindows,
  errorText,
  message,
  metric,
  metricLabels,
  paramsText,
  pct,
  type Job,
  type Metrics,
  type Summary,
} from './model.ts'
import { factorStrategy, type Factor, type Notebook, type TaskLink, type TaskReference } from './mining.ts'
import type { ToolContext } from './ChatTools.tsx'
import type { Turn } from './assistantChats.ts'
import ResearchReport from './ResearchReport.tsx'
import { Disclosure } from './PlanControls.tsx'

function Actions({
  report,
  copy,
  follow,
  busy,
}: {
  report?: () => void
  copy: () => void
  follow?: () => void
  busy: boolean
}) {
  return (
    <div className="research-line research-actions">
      {report && (
        <Button
          type="button"
          size="sm"
          variant="secondary"
          className="arc-ui studio-control button active"
          onClick={report}
        >
          {tr('查看回测报告')}
          <ArrowUpRight size={14} />
        </Button>
      )}
      {follow && (
        <Button
          type="button"
          size="sm"
          variant="secondary"
          className="arc-ui studio-control button"
          onClick={follow}
          disabled={busy}
        >
          <Repeat2 size={14} />
          {tr('继续优化')}
        </Button>
      )}
      <Button
        type="button"
        size="sm"
        variant="secondary"
        className="arc-ui studio-control button"
        onClick={copy}
      >
        <FilePlus2 size={14} />
        {tr('创建策略副本')}
      </Button>
    </div>
  )
}

const fields = ['annual_return', 'sharpe', 'max_drawdown'] as const
function MetricsLine({ metrics }: { metrics: Metrics }) {
  return (
    <dl className="tool-metrics">
      {fields.map((f) => (
        <div key={f}>
          <dt>{metricLabels[f]}</dt>
          <dd>{metric(f, metrics[f])}</dd>
        </div>
      ))}
    </dl>
  )
}

export function StudyResult({
  info,
  tools,
  id,
  active,
  follow,
  busy,
}: ToolContext & { id: string; active: Job | null }) {
  const [record, setRecord] = useState<Notebook>()
  const [error, setError] = useState('')
  const [removed, setRemoved] = useState(false)
  const [reload, retry] = useState(0)
  const waiting = active?.revision === 0
  const running = !!active
  useEffect(() => {
    if (waiting || removed) return
    const controller = new AbortController()
    api<Notebook>('mining/' + id, undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setRecord(data)
          setError('')
        }
      })
      .catch((e) => {
        if (controller.signal.aborted) return
        if (errorText(e) === '未找到所请求的资源或数据集') setRemoved(true)
        else setError(message(e))
      })
    return () => controller.abort()
  }, [id, active?.revision, running, waiting, reload, removed])
  async function remove() {
    try {
      await api('mining/remove', { id })
      setRemoved(true)
    } catch (e) {
      setError(message(e))
    }
  }
  if (removed) return <p className="fine">{tr('研究记录已删除，已保存的回测报告仍可在回测记录中查看。')}</p>
  if (!record)
    return error ? (
      <div role="alert" className="error-text">
        {error}
        <Button type="button" variant="ghost" onClick={() => retry((x) => x + 1)}>
          {tr('重试')}
        </Button>
      </div>
    ) : active ? null : (
      <Loading />
    )
  const { spec, steps } = record
  const rows = steps.flatMap((step) => step.rows)
  const source = info.datasets.find((d) => d.id === spec.settings.dataset)
  const leaders = record.shortlist
    .map((key) => rows.find((row) => row.id === key))
    .filter((r): r is Factor => !!r)
  const first = leaders[0]
  const passed = leaders.filter((r) => r.passed).length
  const mayContinue = record.state === 'done' && !active
  function open(row: Factor, report: boolean) {
    if (!record) return
    if (!report) return tools.create(factorStrategy(record, row))
    const run = info.history.find((s) => s.id === row.runId)
    if (run) tools.report(run)
    else setError(tr('这份回测报告已删除，仍可创建策略副本重新回测。'))
  }
  const optimize = (row: Factor) => follow({ kind: 'research', id, factor: row.id })
  return (
    <>
      {!active && (
        <div className="research-line">
          <h3 className={record.state === 'error' ? 'error-text' : ''}>{serviceText(record.message)}</h3>
          <span className="fine">{tr('已调用模型 {0} 次', record.calls)}</span>
        </div>
      )}
      <p className="fine">
        {source ? datasetLabel(source, info.datasets) : spec.settings.dataset} · {spec.settings.start} –{' '}
        {spec.settings.end}
      </p>
      {spec.maxDrawdown != null && <p className="fine">{tr('最大回撤上限 {0}', pct(spec.maxDrawdown))}</p>}
      {active && steps.length > 0 && <p>{steps.at(-1)?.hypothesis}</p>}
      {mayContinue && first && (
        <>
          <p>
            {tr(
              '研究期排名第一的是「{0}」，{1} 个入围策略中有 {2} 个通过验证。',
              first.name,
              leaders.length,
              passed,
            )}
          </p>
          <p className="fine">
            {tr('留出期')} · {spec.windows[2].start} – {spec.windows[2].end} ·{' '}
            {first.passed ? tr('三期均为正') : tr('未通过验证')}
          </p>
          {first.test && <MetricsLine metrics={first.test} />}
          {first.validationError && <p className="error-text">{serviceText(first.validationError)}</p>}
          <Actions
            report={first.runId ? () => open(first, true) : undefined}
            copy={() => open(first, false)}
            follow={() => optimize(first)}
            busy={busy}
          />
        </>
      )}
      {error && (
        <p role="alert" className="error-text">
          {error}
        </p>
      )}
      <Disclosure title={tr('查看研究过程与全部候选')}>
        <ResearchReport
          record={record}
          active={active}
          source={source}
          open={open}
          optimize={mayContinue && !busy ? optimize : undefined}
          remove={remove}
        />
      </Disclosure>
    </>
  )
}

function SummaryCard({
  run,
  info,
  tools,
  busy,
  follow,
  period,
}: ToolContext & { run: Summary; period?: 1 | 2 }) {
  const ref: TaskReference = run.mining
    ? { kind: 'research', id: run.mining.studyId, factor: run.mining.factor }
    : { kind: 'backtest', id: run.id }
  const window = (period && run.mining && run.config.extraRanges?.[period - 1]) || run.config
  const label = period === 1 ? tr('研究期 1') : period === 2 ? tr('研究期 2') : tr('留出期')
  return (
    <>
      <h3>
        {strategyName(run.config)} ·{' '}
        {run.mining
          ? tr('研究期排名 #{0}', run.mining.rank)
          : tr('{0} 次回测已完成', run.count * dateWindows(run.config).length)}
      </h3>
      <p className="fine">
        {datasetLabel(run.source, info.datasets)} · {run.mining && label + ' '}
        {window.start} – {window.end}
      </p>
      {run.count > 1 && (
        <p>
          {tr('主时段夏普最高的组合')} · {paramsText(run.params)}
        </p>
      )}
      {/* The saved summary only covers the main period. Other metrics are in the answer above. */}
      {!period && <MetricsLine metrics={run.best} />}
      <Actions
        report={() => tools.report(run)}
        copy={() => tools.create(run.config)}
        follow={() => follow(ref)}
        busy={busy}
      />
    </>
  )
}

export function BacktestResult({ id, ...context }: ToolContext & { id: string; period?: 1 | 2 }) {
  const summary = context.info.history.find((r) => r.id === id)
  const [status, setStatus] = useState<Job>()
  const [error, setError] = useState('')
  useEffect(() => {
    if (summary) return
    const controller = new AbortController()
    api<Job>('jobs/' + id, undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setStatus(data)
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e))
      })
    return () => controller.abort()
  }, [id, summary])
  if (summary) return <SummaryCard run={summary} {...context} />
  if (error) return <p className="fine">{error}</p>
  if (!status) return <Loading />
  return (
    <p className={status.state === 'error' ? 'error-text' : 'fine'}>
      {status.state === 'done' ? tr('回测报告已删除') : serviceText(status.message)}
    </p>
  )
}

function matches(link: TaskLink, run: Summary) {
  return link.kind === 'research' ? run.mining?.studyId === link.id : run.id === link.id
}

export function CompareResults({
  turns,
  runId,
  compare,
  ...context
}: ToolContext & { turns: Turn[]; runId?: string; compare: boolean }) {
  const { info, tools } = context
  const links = turns.flatMap((t) => (t.task ? [t.task] : [])).reverse()
  const fromChat = (compare ? links : links.slice(0, 1)).flatMap((link) =>
    info.history
      .filter((r) => matches(link, r))
      .sort((a, b) => (a.mining?.rank ?? 0) - (b.mining?.rank ?? 0)),
  )
  const rows = links.length
    ? fromChat
    : compare
      ? info.history.slice(0, 5)
      : info.history.filter((r) => r.id === runId)
  if (!rows.length) return <p className="fine">{tr('暂无回测记录')}</p>
  if (rows.length === 1) return <SummaryCard {...context} run={rows[0]} />
  return (
    <Table className="research-metrics" aria-label={tr('参数组合表现')}>
      <TableHeader>
        <TableRow>
          <TableHead scope="col">{tr('策略')}</TableHead>
          {fields.map((f) => (
            <TableHead key={f} scope="col">
              {metricLabels[f]}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.id}>
            <TableHead scope="row">
              <Button type="button" variant="ghost" onClick={() => tools.report(r)}>
                {strategyName(r.config)}
              </Button>
              <p className="fine">
                {datasetLabel(r.source, info.datasets)} · {r.config.start} – {r.config.end}
              </p>
            </TableHead>
            {fields.map((f) => (
              <TableCell key={f}>{metric(f, r.best[f])}</TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}
