import { useEffect, useId, useState } from 'react'
import {
  BrainCircuit,
  CircleAlert,
  CircleSlash,
  FileCheck2,
  FileCode2,
  LoaderCircle,
  type LucideIcon,
} from 'lucide-react'
import { ThoughtToggle } from './prism/fragments/ThoughtToggle'
import { RunStep } from './prism/fragments/RunStep'
import { pending, type Turn } from './assistantChats.ts'
import { locale, tr } from './i18n.ts'
import { idLabel, rangeLabel } from './model.ts'

type Step = {
  icon: LucideIcon
  label: string
  detail: string
  ms?: number
  state?: 'waiting' | 'failed' | 'stopped'
}

function duration(ms: number) {
  const seconds = ms >= 1000
  const formatted = new Intl.NumberFormat(locale, {
    style: 'unit',
    unit: seconds ? 'second' : 'millisecond',
    maximumFractionDigits: seconds ? 1 : 0,
  }).format(seconds ? ms / 1000 : Math.max(1, ms))
  return ms < 1 ? '<' + formatted : formatted
}

function steps(turn: Turn): Step[] {
  const { reply, model, error, stopped } = turn
  const trace = reply?.trace
  const row = trace ? trace.rowId : turn.rowId
  const result: Step[] = [
    {
      icon: FileCode2,
      label: trace?.modelCalls && !trace.inspected ? tr('已整理对话') : tr('已准备策略上下文'),
      ms: trace?.contextMs,
      detail:
        trace?.modelCalls && !trace.inspected
          ? tr('参考本对话 {0} 轮问答', trace.historyTurns ?? 0)
          : turn.strategy +
            (turn.runId ? ' · ' + rangeLabel(turn.rangeIndex) : '') +
            (row != null ? tr(' · 组合 #{0}', idLabel(row)) : ''),
    },
    {
      icon: BrainCircuit,
      label: trace?.planned ? tr('本机规划') : model ? tr('模型请求') : tr('本机分析'),
      ms: trace?.answerMs,
      state: error ? 'failed' : stopped ? 'stopped' : !reply ? 'waiting' : undefined,
      detail: [
        trace?.planned ? 'Sandevistan' : model || tr('本地语义模型'),
        ...(trace?.modelCalls ? [tr('模型请求 {0} 次', trace.modelCalls)] : []),
        ...(trace?.inspected ? [tr('已查看工作台')] : []),
        ...(trace?.skill ? [tr('使用技能 {0}', trace.skill)] : []),
        error
          ? tr('未收到可用回复')
          : stopped
            ? stopped === 'cancelled'
              ? tr('已停止等待')
              : tr('上次请求已中断')
            : !reply
              ? tr('正在等待回复')
              : reply.patch
                ? tr('已生成修改预览')
                : reply.target
                  ? tr('已提供后续操作')
                  : tr('已生成回复'),
      ].join(' · '),
    },
  ]
  if (reply?.patch && trace?.validationMs != null) {
    result.push({
      icon: FileCheck2,
      label: tr('校验修改建议'),
      ms: trace.validationMs,
      detail: turn.applied
        ? tr('已应用助手建议')
        : tr('已校验 {0} 项修改。', Object.keys(reply.patch).length),
    })
  }
  return result
}

function ActivityStep({ step }: { step: Step }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const { icon: Icon, state } = step
  const Status = state === 'failed' ? CircleAlert : state === 'stopped' ? CircleSlash : LoaderCircle
  return (
    <li data-state={state || 'done'}>
      <RunStep
        className="studio-control agent-step"
        labels={{ 'Planned the change': step.label, '1.2s': step.ms != null ? duration(step.ms) : '' }}
        bind={({ event, args, children }) => {
          if (!event) return
          args['aria-expanded'] = open
          args['aria-controls'] = id
          children[0] = <Icon size={15} aria-hidden="true" />
          if (state)
            children[3] = (
              <Status className={state === 'waiting' ? 'spin' : ''} size={15} aria-hidden="true" />
            )
        }}
        onAction={() => setOpen(!open)}
      />
      <p hidden={!open} id={id}>
        {step.detail}
      </p>
    </li>
  )
}

export function AgentTrace({ turn }: { turn: Turn }) {
  const waiting = pending(turn)
  const [expanded, setExpanded] = useState<boolean>()
  const open = expanded ?? waiting
  const id = useId()
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    if (!waiting) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [waiting])
  const elapsed = waiting ? now - turn.started : turn.elapsed
  const label = waiting ? tr('正在分析…') : tr('思考过程')
  const time = elapsed != null && (!waiting || elapsed >= 1000) ? duration(elapsed) : ''
  return (
    <div className="agent-trace" data-waiting={waiting || undefined}>
      <ThoughtToggle
        className="studio-control agent-thought"
        labels={{ 'Thought for 4s': label }}
        bind={({ event, args, children }) => {
          if (!event) return
          args['aria-expanded'] = open
          args['aria-controls'] = id
          children.unshift(
            waiting ? (
              <LoaderCircle size={14} className="spin" aria-hidden="true" />
            ) : (
              <BrainCircuit size={15} aria-hidden="true" />
            ),
          )
          if (time)
            children.splice(
              2,
              0,
              <span className="agent-elapsed" aria-live="off">
                {time}
              </span>,
            )
        }}
        onAction={() => setExpanded(!open)}
      />
      <ol hidden={!open} id={id} aria-label={tr('处理步骤')} onFocus={() => setExpanded(true)}>
        {open && steps(turn).map((step, index) => <ActivityStep key={index} step={step} />)}
      </ol>
    </div>
  )
}
