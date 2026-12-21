import { memo, type ReactNode } from 'react'
import { ArrowUpRight, Check, FileDiff, Pencil, Sparkles } from 'lucide-react'
import { tr, type Locale } from './i18n.ts'
import { localAnswer, serviceText } from './serviceText.ts'
import { templateCode, templateName } from './display.ts'
import { AgentTrace } from './AgentTrace.tsx'
import { IconButton } from './ui.tsx'
import { CodeBlock } from './prism/shared/arc/free/code-block/code-block'
import { CopyButton } from './prism/shared/arc/free/copy-button/copy-button'
import { Button } from './prism/shared/arc/free/button/button'
import { markApplied, type Turn } from './assistantChats.ts'
import { type Config, type Template } from './model.ts'

function Preview({
  patch,
  before,
  local,
  templates,
  locale,
}: {
  patch: Partial<Config>
  before?: Config
  local: boolean
  templates: Template[]
  locale: Locale
}) {
  const names: Partial<Record<keyof Config, string>> = {
    name: tr('策略'),
    dataset: tr('数据集'),
    topK: tr('持仓数量'),
    longPct: tr('做多比例（%）'),
    shortPct: tr('做空比例（%）'),
    rebalance: tr('调仓周期（天）'),
    feeBps: tr('单边费率（bp）'),
    lag: tr('信号滞后'),
    mode: tr('组合构建'),
    start: tr('开始日期'),
    end: tr('结束日期'),
  }
  function value(key: string, raw: unknown) {
    if (key === 'mode') {
      if (raw === 'signals') return tr('条件交易')
      if (raw === 'top_k') return tr('Top K 多头')
      if (raw === 'long_short') return tr('按比例多空')
    }
    return key === 'name' && local ? templateName(String(raw)) : String(raw)
  }
  return (
    <div className="patch">
      <h3>
        <FileDiff size={15} />
        {tr('修改预览')}
      </h3>
      {Object.entries(patch).map(([k, v]) => {
        if (k === 'code') {
          const code = local ? templateCode(String(v), templates) : String(v)
          return (
            <CodeBlock
              key={k}
              code={code}
              language="python"
              filename="factor.py"
              maxLines={12}
              labels={{
                source: tr('因子策略代码'),
                copy: tr('复制代码'),
                copied: tr('已复制'),
                failed: tr('复制失败'),
                expand: tr('展开全部 {0} 行', code.split('\n').length),
                collapse: tr('收起代码'),
              }}
            />
          )
        }
        if (k === 'axes')
          return patch.axes?.map((a) => (
            <p key={'p' + a.name}>
              <code>{a.name}</code> {a.values.join(locale === 'zh-CN' ? '，' : ', ')}
            </p>
          ))
        const previous = before?.[k as keyof Config]
        return (
          <p key={k}>
            <span>{names[k as keyof Config]}</span>
            <span className="patch-value">
              {previous != null && previous !== v && (
                <>
                  <span className="sr-only">{tr('原值')} </span>
                  {value(k, previous)}
                  <span aria-hidden="true"> → </span>
                  <span className="sr-only"> {tr('建议值')} </span>
                </>
              )}
              <strong>{value(k, v)}</strong>
            </span>
          </p>
        )
      })}
    </div>
  )
}

function ProposalAction({ turn, expired, act }: { turn: Turn; expired: boolean; act: (turn: Turn) => void }) {
  const r = turn.reply!
  if (!turn.applied && (!turn.config || expired)) {
    return (
      <p className="subtle">
        {!turn.config ? tr('已保存的建议仅供查看，请重新提问。') : tr('上下文已更改，请重新提问')}
      </p>
    )
  }
  const targets = {
    heat: tr('查看参数热图'),
    history: tr('查看回测记录'),
    devices: tr('管理计算资源'),
    run: tr('核对并运行'),
    draw: tr('查看回撤曲线'),
    operators: tr('打开算子库'),
    export: tr('导出网格结果'),
    select: tr('查看该组合'),
    grid: tr('编辑参数网格'),
    settings: tr('打开回测配置'),
    ic: tr('查看因子分析'),
    trades: tr('成交明细'),
  }
  return (
    <Button
      type="button"
      className="studio-control arc-ui button compact active proposal-action"
      variant="secondary"
      disabled={turn.applied}
      onClick={() => {
        act(turn)
        if (r.patch) markApplied(turn)
      }}
    >
      {turn.applied
        ? tr('已应用')
        : r.target
          ? targets[r.target]
          : r.new
            ? tr('创建策略副本')
            : tr('应用修改')}
      {turn.applied ? <Check size={15} /> : <ArrowUpRight size={15} />}
    </Button>
  )
}

export const AssistantReply = memo(function AssistantReply({
  turn,
  config,
  templates,
  runId,
  rangeIndex,
  act,
  edit,
  locale,
  children,
}: {
  children?: ReactNode
  turn: Turn
  config: Config
  templates: Template[]
  runId?: string
  rangeIndex: number
  act: (turn: Turn) => void
  edit?: (question: string) => void
  locale: Locale
}) {
  const r = turn.reply
  const answer =
    r && (turn.model && !r.trace?.planned && !r.tool && !turn.task ? r.text : localAnswer(r.text))
  const expired =
    (!!r?.patch && JSON.stringify(config) !== JSON.stringify(turn.config)) ||
    (['select', 'ic', 'trades', 'draw', 'export', 'heat'].includes(r?.target ?? '') &&
      (runId !== turn.runId || rangeIndex !== turn.rangeIndex))
  return (
    <div className="exchange">
      <div className="question-line">
        {edit && (
          <IconButton label={tr('重新编辑问题')} icon={Pencil} size={14} onClick={() => edit(turn.ask)} />
        )}
        <p className="question">{turn.ask}</p>
      </div>
      <div className="row ai-head">
        <Sparkles size={16} />
        <strong>{r?.trace?.planned ? 'Sandevistan' : turn.model || 'Sandevistan'}</strong>
        <time dateTime={new Date(turn.started).toISOString()}>
          {new Date(turn.started).toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit' })}
        </time>
        {answer && !turn.task && (
          <CopyButton
            className="reply-copy"
            value={answer}
            label={tr('复制回复')}
            copiedLabel={tr('已复制')}
            failedLabel={tr('复制失败')}
            iconOnly
            variant="plain"
          />
        )}
      </div>
      {(!turn.task || r?.trace) && <AgentTrace turn={turn} />}
      {turn.error ? (
        <p className="error-text">{serviceText(turn.error)}</p>
      ) : turn.stopped ? (
        <p className="subtle">{turn.stopped === 'cancelled' ? tr('已停止等待') : tr('上次请求已中断')}</p>
      ) : (
        r && (
          <>
            {!turn.task && <p className="answer">{answer}</p>}
            {turn.expiredPlan && !turn.task && (
              <p className="subtle">{tr('已保存的建议仅供查看，请重新提问。')}</p>
            )}
            {children}
            {r.patch && (
              <Preview
                patch={r.patch}
                before={r.new ? undefined : turn.config}
                templates={templates}
                local={!turn.model}
                locale={locale}
              />
            )}
            {(r.target || r.patch) && <ProposalAction turn={turn} expired={expired} act={act} />}
          </>
        )
      )}
    </div>
  )
})
