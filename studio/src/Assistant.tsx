import { Button } from './prism/shared/arc/free/button/button'
import { Textarea } from './prism/shared/arc/free/textarea/textarea'
import { useState, useRef, useEffect, type FormEvent } from 'react'
import {
  Sparkles,
  SendHorizontal,
  ArrowUpRight,
  Trash2,
  LoaderCircle,
  FileCode2,
  Grid2x2,
  ChartSpline,
  Braces,
  Settings2,
} from 'lucide-react'
import { Modal, IconButton, SelectField } from './ui.tsx'
import { type Config, type Bootstrap, type Proposal, type Run, api, message, idLabel } from './model.ts'

export type Turn = {
  id: string
  ask: string
  model?: string
  reply?: Proposal
  error?: string
  config: Config
  runId?: string
  rangeIndex: number
  rowId?: number
  applied?: boolean
}
const suggestions = [
  { name: '解读本次回测', q: '帮我解读本次回测结果', icon: ChartSpline },
  { name: '检查因子代码', q: '检查并解释当前策略代码', icon: Braces },
  { name: '优化参数网格', q: '帮我优化参数网格', icon: Grid2x2 },
  { name: '生成新策略', q: '写一个低波动因子', icon: FileCode2 },
]
const targets = {
  heat: '查看参数热图',
  history: '查看回测记录',
  devices: '管理计算资源',
  run: '核对并运行',
  draw: '查看回撤曲线',
  operators: '打开算子库',
  export: '导出网格结果',
  select: '查看该组合',
  grid: '编辑参数网格',
  settings: '打开回测配置',
  ic: '查看因子分析',
}
const names: Partial<Record<keyof Config, string>> = {
  name: '策略',
  dataset: '数据集',
  topK: '持仓数量',
  rebalance: '调仓周期（天）',
  feeBps: '单边费率（bp）',
  lag: '信号滞后',
  mode: '组合构建',
  start: '开始日期',
  end: '结束日期',
}

export function Assistant({
  config,
  info,
  external,
  chooseModel,
  configure,
  run,
  rangeIndex,
  rowId,
  close,
  act,
  turns,
  update,
}: {
  config: Config
  info: Bootstrap
  external: boolean
  chooseModel: (useApi: boolean) => void
  configure: () => void
  run: Run | null
  rangeIndex: number
  rowId?: number
  close: () => void
  act: (turn: Turn) => void
  turns: Turn[]
  update: React.Dispatch<React.SetStateAction<Turn[]>>
}) {
  const [text, set] = useState('')
  const busy = turns.some((t) => !t.reply && !t.error)
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const send = async (q: string) => {
    if (!q.trim() || busy) return
    const turn = {
      id: crypto.randomUUID(),
      ask: q.trim(),
      config,
      runId: run?.id,
      rangeIndex,
      rowId,
      model: external ? info.ai.model : undefined,
    }
    update((old) => [...old, turn])
    set('')
    const finish = (data: Partial<Turn>) =>
      update((old) => old.map((t) => (t.id === turn.id ? { ...t, ...data } : t)))
    try {
      const reply = await api<Proposal>('assistant', {
        text: q.trim(),
        config,
        runId: run?.id,
        rangeIndex,
        rowId,
        useModel: external,
        version: external ? info.ai.version : undefined,
      })
      finish({ reply })
    } catch (e) {
      finish({ error: message(e) })
    }
    input.current?.focus()
  }
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight
  }, [turns])
  const composer = (e: FormEvent) => {
    e.preventDefault()
    void send(text)
  }
  return (
    <Modal title="AI 助手" icon={Sparkles} style="assistant" drawer close={close}>
      <div className="assistant-tools">
        {info.ai.model ? (
          <SelectField
            className="model-picker label-hidden"
            label="AI 模型"
            disabled={busy}
            value={external ? 'external' : 'local'}
            onValueChange={(v) => chooseModel(v === 'external')}
            options={[
              { value: 'local', label: info.ai.local ? '本地语义模型' : '未安装本地模型' },
              { value: 'external', label: 'API · ' + info.ai.model },
            ]}
          />
        ) : (
          <span className="subtle">{info.ai.local ? 'BGE 中文语义模型 · 本机 GPU' : '尚未安装本地模型'}</span>
        )}
        <button type="button" className="button compact api-trigger" disabled={busy} onClick={configure}>
          <Settings2 size={15} />
          API 设置
        </button>
        <IconButton
          label="清除对话"
          disabled={busy || !turns.length}
          icon={Trash2}
          onClick={() => update([])}
        />
      </div>
      <div ref={box} className="messages" role="log" aria-label="助手对话">
        {!turns.length && (
          <div className="welcome">
            <span className="ai-glyph">
              <Sparkles size={28} />
            </span>
            <h2>想研究什么策略？</h2>
            <p>我可以写因子、调参数、解读回测。修改前会先给你预览。</p>
            <div className="suggestions">
              {suggestions.map(({ name, q, icon: Icon }) => (
                <button key={name} type="button" onClick={() => send(q)}>
                  <Icon size={17} />
                  {name}
                  <ArrowUpRight size={14} className="end" />
                </button>
              ))}
            </div>
          </div>
        )}
        {turns.map((t) => {
          const r = t.reply
          const expired =
            (r?.patch && JSON.stringify(config) !== JSON.stringify(t.config)) ||
            (['select', 'ic', 'draw', 'export', 'heat'].includes(r?.target ?? '') &&
              (run?.id !== t.runId || rangeIndex !== t.rangeIndex))
          return (
            <div key={t.id} className="exchange">
              <p className="question">{t.ask}</p>
              <div className="row ai-head">
                <Sparkles size={16} />
                {t.model || 'Sandevistan'}
              </div>
              {t.error ? (
                <p className="error-text">{t.error}</p>
              ) : !r ? (
                <span className="row subtle">
                  <LoaderCircle size={15} className="spin" />
                  正在分析…
                </span>
              ) : (
                <>
                  <p className="answer">{r.text}</p>
                  {r.patch && (
                    <div className="patch">
                      {Object.entries(r.patch).map(([k, v]) => {
                        if (k === 'code')
                          return (
                            <pre tabIndex={0} key={k}>
                              {String(v)}
                            </pre>
                          )
                        if (k === 'axes')
                          return r.patch?.axes?.map((a) => (
                            <p key={'p' + a.name}>
                              <code>{a.name}</code> {a.values.join('，')}
                            </p>
                          ))
                        return (
                          <p key={k}>
                            {names[k as keyof Config]}　
                            {v === 'top_k' ? 'Top K 多头' : v === 'long_short' ? '五分组多空' : String(v)}
                          </p>
                        )
                      })}
                    </div>
                  )}
                  {(r.target || r.patch) && (
                    <button
                      type="button"
                      className="button compact active"
                      disabled={!!expired || t.applied}
                      onClick={() => act(t)}
                    >
                      {t.applied
                        ? '已应用'
                        : expired
                          ? '上下文已更改，请重新提问'
                          : r.target
                            ? targets[r.target]
                            : r.new
                              ? '创建策略副本'
                              : '应用修改'}
                      <ArrowUpRight size={15} />
                    </button>
                  )}
                </>
              )}
            </div>
          )
        })}
      </div>
      <form className="composer" onSubmit={composer}>
        <p className="chat-context">
          <FileCode2 size={15} />
          {config.name}
          {rowId != null ? ' · 组合 #' + idLabel(rowId) : ''}
          {run?.extraResults?.length ? ' · ' + run.baseDate + ' 至 ' + run.dates.at(-1) : ''}
        </p>
        <div className="compose-input">
          <Textarea
            inline
            label="向 AI 提问"
            ref={input}
            data-focus
            rows={3}
            maxLength={1500}
            value={text}
            placeholder="例如，把调仓周期改为 10 天"
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === 'Enter' &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing &&
                e.nativeEvent.keyCode !== 229
              ) {
                e.preventDefault()
                void send(text)
              }
            }}
          />
          <Button
            variant="primary"
            type="submit"
            className="arc-ui studio-control button primary"
            disabled={!text.trim() || busy}
            aria-label="发送"
          >
            <SendHorizontal size={17} />
          </Button>
        </div>
        <p className="fine" role="status">
          {external
            ? `发送时将把问题、策略代码、参数与所选组合指标交给 ${new URL(info.ai.baseUrl).host}。`
            : !info.ai.local
              ? '请配置 API 并选择模型，或安装本机 GPU 语义模型。'
              : '本地识别操作意图，基于模板和当前报告回答。'}
        </p>
      </form>
    </Modal>
  )
}
