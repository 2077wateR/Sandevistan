import { useEffect, useMemo, useState } from 'react'
import { Play, Square } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import { Progress } from './prism/shared/arc/free/progress/progress'
import { Loading, SelectField } from './ui.tsx'
import { tr } from './i18n.ts'
import { serviceText } from './serviceText.ts'
import { datasetLabel, strategyName } from './display.ts'
import { attachTask, openTask, updateResearch, type Turn } from './assistantChats.ts'
import { useStrategyCheck } from './useStrategyCheck.ts'
import { usePlanDevices, Disclosure } from './PlanControls.tsx'
import ResearchPlan from './ResearchPlan.tsx'
import { StudyResult, BacktestResult, CompareResults } from './ChatResults.tsx'
import type { BacktestTool, MiningIndex, SkillName, TaskReference } from './mining.ts'
import {
  portfolioLabel,
  strategyDatasets,
  api,
  cardName,
  dataIssue,
  dateWindows,
  jobPayload,
  keyOf,
  message,
  when,
  weightConfig,
  type Bootstrap,
  type Choice,
  type Config,
  type GPU,
  type Job,
  type Summary,
} from './model.ts'
import './chatTools.css'

export type ToolControls = {
  job: Job | null
  setJob: (job: Job) => void
  cancel: () => Promise<void>
  choices: Choice[]
  cards: GPU[]
  preferred?: GPU
  create: (config: Config) => void
  report: (summary: Summary) => void
}
export type ToolContext = {
  info: Bootstrap
  tools: ToolControls
  follow: (ref: TaskReference) => void
  busy: boolean
}

function StudyList({ job }: { job: Job | null }) {
  const [index, setIndex] = useState<MiningIndex>()
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api<MiningIndex>('mining', undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setIndex(data)
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e))
      })
    return () => controller.abort()
  }, [job?.id])
  if (error)
    return (
      <p role="alert" className="error-text">
        {error}
      </p>
    )
  if (!index) return <Loading />
  if (!index.history.length) return <p className="fine">{tr('暂无研究记录')}</p>
  return (
    <SelectField
      label={tr('研究记录')}
      value="select"
      options={[
        { label: tr('选择研究记录'), value: 'select' },
        ...index.history.map((r) => ({ value: r.id, label: when(r.time) + ' · ' + r.goal })),
      ]}
      onValueChange={(id) => {
        const entry = index.history.find((r) => r.id === id)
        if (entry) openTask({ id, kind: 'research' }, entry.goal)
      }}
    />
  )
}

function Strategy({ config, info }: { config: Config; info: Bootstrap }) {
  const sources = strategyDatasets(info, config.mode)
  const source = sources.find((d) => d.id === config.dataset)
  return (
    <div className="plan-summary">
      <strong>{strategyName(config)}</strong>
      <p>
        {source ? datasetLabel(source, sources) : config.dataset} · {config.start} – {config.end}
      </p>
      <p className="fine">
        {portfolioLabel(config)} ·{' '}
        {config.mode === 'signals'
          ? tr('每日检查 · 单边 {0} bp · 滞后 {1} 日', config.feeBps, config.lag)
          : tr('每 {0} 天调仓，单边 {1} bp，信号滞后 {2} 天', config.rebalance, config.feeBps, config.lag)}
      </p>
      <pre>{config.code}</pre>
      {config.axes.map((a) => (
        <p className="fine" key={a.name}>
          {a.name} = {a.values.join(', ')}
        </p>
      ))}
      {!!config.extraRanges?.length && (
        <Disclosure title={tr('其他时段')}>
          {config.extraRanges.map((r) => (
            <p key={r.start + r.end}>
              {r.start} – {r.end}
            </p>
          ))}
        </Disclosure>
      )}
    </div>
  )
}

function BacktestPlan({
  plan,
  info,
  tools,
  started,
}: {
  plan: BacktestTool
  info: Bootstrap
  tools: ToolControls
  started: (job: Job) => void
}) {
  const { count } = plan
  const config = useMemo(() => weightConfig(plan.config), [plan.config])
  const check = useStrategyCheck(config)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const width = count * dateWindows(config).length
  const { gpu, extras, remote, controls, ready, source, replicas, rejectMarket } = usePlanDevices(
    tools,
    info,
    config,
    plan.requestedCards,
    width,
    false,
    starting,
  )
  const issue =
    check?.error ||
    dataIssue(
      config,
      source,
      check?.result ?? null,
      !!remote.length,
      remote.some((c) => c.gpu.usePackage),
      true,
      remote.every((c) => c.gpu.usePackage),
    )
  const canRun = ready && check?.result && !issue && !tools.job && !starting
  async function submit() {
    if (!canRun || !gpu) return
    setStarting(true)
    setError('')
    try {
      started(
        await api<Job>('jobs', {
          ...jobPayload(config, [{ gpu }, ...extras], { cache: false, replicas }),
          stream: !!info.streamLimit,
        }),
      )
    } catch (e) {
      if (!rejectMarket(e)) setError(message(e))
    } finally {
      setStarting(false)
    }
  }
  return (
    <>
      <div className="research-line">
        <h3>{plan.name === 'run_grid_search' ? tr('参数搜索') : tr('回测计划')}</h3>
        <span>{tr('{0} 组参数 · {1} 个时段', count, dateWindows(config).length)}</span>
      </div>
      <Strategy config={config} info={info} />
      {controls}
      {(issue || error) && (
        <p role="alert" className="error-text">
          {issue || error}
        </p>
      )}
      {tools.job && <p role="status">{tr('已有任务运行中，请等待完成或取消')}</p>}
      <Button
        type="button"
        className="arc-ui studio-control button primary"
        variant="primary"
        loading={starting}
        disabled={!canRun}
        onClick={submit}
      >
        <Play size={15} />
        {tr('运行回测')}
      </Button>
    </>
  )
}

function ProgressCard({ job, cancel }: { job: Job; cancel: () => Promise<void> }) {
  const [stopping, setStopping] = useState(false)
  const study = job.kind === 'mining'
  return (
    <section className="mining-status">
      <div className="research-line">
        <div role="status">
          <strong>{serviceText(job.message)}</strong>
          <p className="fine">{study ? tr('已调用模型 {0} 次', job.calls ?? 0) : job.name}</p>
        </div>
        <Button
          type="button"
          variant="secondary"
          className="arc-ui studio-control button compact"
          disabled={stopping}
          onClick={async () => {
            setStopping(true)
            try {
              await cancel()
            } finally {
              setStopping(false)
            }
          }}
        >
          <Square size={12} fill="currentColor" />
          {study ? tr('取消研究') : tr('取消回测')}
        </Button>
      </div>
      <div className="arc-ui studio-control">
        <Progress
          label={study ? tr('研究进度') : tr('回测进度')}
          value={job.done}
          max={Math.max(1, job.total)}
          showValue
        />
      </div>
      {job.devices &&
        job.devices.length > 1 &&
        job.devices.map((d, i) => (
          <p className="fine" key={i}>
            {d.node || tr('本机')} · GPU {d.ordinal} · {d.done}/{d.total || '–'}
          </p>
        ))}
    </section>
  )
}

function SkillList({
  skills,
  busy,
  edit,
}: {
  skills: SkillName[]
  busy: boolean
  edit: (text: string) => void
}) {
  const examples: Record<SkillName, string> = {
    'rd-agent': tr('研究低换手反转策略，两轮，每轮 3 个候选'),
    backtest: tr('回测当前策略'),
    workspace: tr('查看当前策略'),
  }
  return (
    <ul className="tool-list">
      {skills.map((name) => (
        <li key={name}>
          <Button
            type="button"
            variant="secondary"
            className="arc-ui studio-control button compact"
            disabled={busy}
            onClick={() => edit('/' + name + ' ' + examples[name])}
          >
            /{name}
          </Button>
          <p className="fine">{examples[name]}</p>
        </li>
      ))}
    </ul>
  )
}

export default function ChatTools({
  turn,
  turns,
  edit,
  expired,
  configure,
  ...context
}: ToolContext & {
  turn: Turn
  turns: Turn[]
  edit: (text: string) => void
  expired: boolean
  configure: () => void
}) {
  const { tools, info } = context
  const { task } = turn
  const plan = turn.reply?.tool
  const active = tools.job?.id === (task?.id ?? turn.activeJobId) ? tools.job : null
  function started(job: Job) {
    attachTask(turn.id, { id: job.id, kind: job.kind === 'mining' ? 'research' : 'backtest' })
    tools.setJob(job)
  }
  function body() {
    if (task)
      return (
        <>
          {active && <ProgressCard job={active} cancel={tools.cancel} />}
          {task.kind === 'research' ? (
            <StudyResult {...context} id={task.id} active={active} />
          ) : (
            !active && <BacktestResult {...context} id={task.id} />
          )}
        </>
      )
    if (turn.reportId) return <BacktestResult {...context} id={turn.reportId} period={turn.reportPeriod} />
    if (!plan) return null
    if (expired && 'requestedCards' in plan) return <p className="fine">{tr('上下文已更改，请重新提问')}</p>
    switch (plan.name) {
      case 'list_skills':
        return <SkillList skills={plan.skills} busy={context.busy} edit={edit} />
      case 'run_research':
        return (
          <ResearchPlan
            plan={plan}
            update={(draft) => updateResearch(turn.id, draft)}
            tools={tools}
            info={info}
            configure={configure}
            started={started}
          />
        )
      case 'run_backtest':
      case 'run_grid_search':
        return <BacktestPlan plan={plan} info={info} tools={tools} started={started} />
      case 'list_datasets':
        return (
          <ul className="tool-list">
            {info.datasets.map((d) => (
              <li key={d.id}>
                <strong>{datasetLabel(d, info.datasets)}</strong>
                <p className="fine">
                  {d.start} – {d.end} · {tr('{0} 个标的', d.count)}
                </p>
              </li>
            ))}
          </ul>
        )
      case 'list_devices':
        return tools.choices.length ? (
          <ul className="tool-list">
            {tools.choices.map((c) => (
              <li key={keyOf(c)}>
                {c.node?.name || tr('本机')} · GPU {c.gpu.index} · {cardName(c.gpu.name)}
              </li>
            ))}
          </ul>
        ) : (
          <p>{tr('需要可用的 CUDA 显卡')}</p>
        )
      case 'get_current_strategy':
        return turn.config && <Strategy config={turn.config} info={info} />
      case 'compare_strategies':
      case 'get_backtest_result':
        return (
          <CompareResults
            {...context}
            turns={turns}
            runId={turn.runId}
            compare={plan.name === 'compare_strategies'}
          />
        )
      case 'cancel_task':
        return active ? <ProgressCard job={active} cancel={tools.cancel} /> : <p>{tr('没有可取消的任务')}</p>
      case 'list_research':
        return <StudyList job={tools.job} />
    }
  }
  return <div className="tool-card">{body()}</div>
}
