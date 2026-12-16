import { lazy, Suspense, useCallback, useLayoutEffect, useRef, useState } from 'react'
import {
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  Braces,
  ChartSpline,
  Cpu,
  FileCode2,
  FlaskConical,
  Play,
  Grid2x2,
  Sparkles,
  Square,
} from 'lucide-react'
import { strategyName } from './display.ts'
import { locale, tr } from './i18n.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { Textarea } from './prism/shared/arc/free/textarea/textarea'
import { Modal, IconButton, SelectField, Loading } from './ui.tsx'
import type { ToolControls } from './ChatTools.tsx'
import type { TaskReference } from './mining.ts'
import { AssistantDrawer } from './AssistantDrawer.tsx'
import { AssistantReply } from './AssistantReply.tsx'
import { ChatHistory, ChatNavigation, RecentChats } from './ChatHistory.tsx'
import {
  askAssistant,
  chatTitle,
  conversation,
  editDraft,
  openTask,
  pending,
  selectChat,
  stopWaiting,
  useChats,
  type Chat,
  type Turn,
} from './assistantChats.ts'
import { type Config, type Bootstrap, type RunView as Run, idLabel } from './model.ts'
import './assistant.css'

const ChatTools = lazy(() => import('./ChatTools.tsx'))

export function Assistant({
  tools,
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
}: {
  tools: ToolControls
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
}) {
  const suggestions = [
    { name: tr('研究并回测'), q: '研究并回测低换手的反转策略', icon: FlaskConical },
    { name: tr('回测当前策略'), q: '回测当前策略', icon: Play },
    { name: tr('解读本次回测'), q: '帮我解读本次回测结果', icon: ChartSpline },
    { name: tr('检查因子代码'), q: '检查并解释当前策略代码', icon: Braces },
    { name: tr('优化参数网格'), q: '帮我优化参数网格', icon: Grid2x2 },
    { name: tr('生成新策略'), q: '写一个低波动因子', icon: FileCode2 },
  ] as const
  const { current, items, unavailable } = useChats()
  const { turns, draft: text } = current
  const [history, showHistory] = useState(false)
  const [replacement, setReplacement] = useState<string | null>(null)
  const [jump, setJump] = useState(false)
  const activeRequest = turns.find(pending)
  const busy = !!activeRequest
  const newest = [...turns]
    .reverse()
    .find(
      (t) => t.task || t.reportId || t.reply?.patch || (t.reply?.tool && 'requestedCards' in t.reply.tool),
    )
  const activeJob = tools.job
  const orphan = activeJob && !turns.some((t) => t.task?.id === activeJob.id)
  const input = useRef<HTMLTextAreaElement>(null)
  const box = useRef<HTMLDivElement>(null)

  function backToChat() {
    showHistory(false)
    requestAnimationFrame(() => input.current?.focus())
  }

  function openChat(next?: Chat) {
    // The history pane replaces the conversation only in a narrow drawer.
    const sideBySide = history && !!box.current?.clientWidth
    selectChat(next)
    if (sideBySide) input.current?.focus()
    else backToChat()
  }

  const hasDraft = text.length > 0
  const edit = useCallback(
    (question: string) => {
      if (hasDraft) {
        setReplacement(question)
        return
      }
      editDraft(question)
      input.current?.focus()
    },
    [hasDraft],
  )

  function send(q: string, shortcut?: string, reference?: TaskReference) {
    const ask = q.trim()
    if (!ask || busy) return
    const turn: Turn = {
      id: crypto.randomUUID(),
      started: Date.now(),
      ask,
      strategy: strategyName(config),
      activeJobId: activeJob?.id,
      config,
      runId: run?.id,
      rangeIndex,
      rowId,
      model: external ? info.ai.model : undefined,
      profileId: external ? info.ai.version : undefined,
    }
    // Follow-ups stay within this chat. Only live drafts can be edited, and
    // only a server-issued task reference can retrieve a previous report.
    const live =
      !reference &&
      !newest?.task &&
      !newest?.applied &&
      JSON.stringify(newest?.config) === JSON.stringify(config)
        ? newest?.reply
        : undefined
    const plan = live?.tool
    const report = newest?.reportId && info.history.find((r) => r.id === newest.reportId)
    const selected: TaskReference | undefined =
      report && report.mining
        ? { kind: 'research', id: report.mining.studyId, factor: report.mining.factor }
        : newest?.reportId
          ? { kind: 'backtest', id: newest.reportId }
          : newest?.task
    const localShortcut =
      shortcut &&
      ['研究并回测低换手的反转策略', '回测当前策略', '查看研究记录', '继续优化这个策略'].includes(shortcut)
    void askAssistant(
      turn,
      {
        harness: true,
        text: external && !localShortcut ? ask : (shortcut ?? ask),
        locale,
        reference: reference ?? (plan?.name === 'run_research' ? plan.reference : selected),
        proposal: live?.patch ?? (plan && 'config' in plan ? plan.config : undefined),
        researchDraft: plan?.name === 'run_research' ? plan.draft : undefined,
        config,
        runId: run?.id,
        rangeIndex,
        rowId,
        useModel: external,
        conversation:
          external && !localShortcut && !ask.startsWith('/')
            ? conversation(turns, info.ai.version)
            : undefined,
        version: external ? info.ai.version : undefined,
        includeTrace: true,
      },
      !!shortcut,
    )
    input.current?.focus()
  }

  useLayoutEffect(() => {
    const log = box.current
    setJump(false)
    if (!log || !turns.length) return
    let pinned = true
    let followedTop = 0
    const onScroll = () => {
      // A scroll event from follow() can arrive after an async tool card has
      // grown again, before ResizeObserver. Only a changed position is a scroll away.
      if (pinned && log.scrollTop === followedTop) return
      const gap = log.scrollHeight - log.scrollTop - log.clientHeight
      pinned = gap < 2
      if (pinned) followedTop = log.scrollTop
      setJump(gap > 80)
    }
    const follow = () => {
      if (!pinned) return
      log.scrollTop = log.scrollHeight
      followedTop = log.scrollTop
    }
    follow()
    const observer = new ResizeObserver(follow)
    observer.observe(log)
    if (log.firstElementChild) observer.observe(log.firstElementChild)
    log.addEventListener('scroll', onScroll)
    return () => {
      observer.disconnect()
      log.removeEventListener('scroll', onScroll)
    }
  }, [turns.length, current.id])

  const chat = (
    <>
      <div className="chat-body">
        <div ref={box} className="messages" role="log" aria-label={tr('助手对话')} key={current.id}>
          {!turns.length ? (
            <div className="welcome">
              <span className="ai-glyph">
                <Sparkles size={25} />
              </span>
              <h2>{tr('今天想聊点什么？')}</h2>
              <p>{tr('可以先讨论想法，再让我调用 RD-Agent 研究策略，或用工作台回测。')}</p>
              <div className="suggestions">
                {suggestions.map(({ name, q, icon: Icon }) => (
                  <Button variant="secondary" key={q} type="button" onClick={() => send(tr(q), q)}>
                    <Icon size={17} />
                    <span className="suggestion-label">{name}</span>
                    <ArrowUpRight size={14} className="end" />
                  </Button>
                ))}
              </div>
              {!history && (
                <RecentChats
                  items={items.filter((c) => c.id !== current.id)}
                  open={openChat}
                  all={() => showHistory(true)}
                />
              )}
            </div>
          ) : (
            <div className="chat-transcript">
              {current.title && <h2 className="chat-title">{chatTitle(current)}</h2>}
              {turns.map((turn, index) => (
                <AssistantReply
                  key={turn.id}
                  turn={turn}
                  config={config}
                  templates={info.templates}
                  runId={run?.id}
                  rangeIndex={rangeIndex}
                  act={act}
                  locale={locale}
                  edit={busy ? undefined : edit}
                >
                  {(turn.task || turn.reportId || turn.reply?.tool) && (
                    <Suspense fallback={<Loading />}>
                      <ChatTools
                        turn={turn}
                        turns={
                          turn.reply?.tool?.name === 'compare_strategies' ||
                          turn.reply?.tool?.name === 'get_backtest_result'
                            ? turns.slice(0, index)
                            : []
                        }
                        info={info}
                        tools={tools}
                        busy={busy}
                        edit={edit}
                        configure={configure}
                        expired={
                          !turn.task &&
                          (JSON.stringify(turn.config) !== JSON.stringify(config) ||
                            (!!turn.reply?.tool &&
                              'requestedCards' in turn.reply.tool &&
                              newest?.id !== turn.id))
                        }
                        follow={(ref) => send(tr('继续优化这个策略'), '继续优化这个策略', ref)}
                      />
                    </Suspense>
                  )}
                </AssistantReply>
              ))}
            </div>
          )}
        </div>
        {jump && (
          <IconButton
            label={tr('回到最新消息')}
            className="jump-to-end"
            icon={ArrowDown}
            onClick={() => {
              if (box.current) box.current.scrollTop = box.current.scrollHeight
              input.current?.focus()
            }}
          />
        )}
      </div>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault()
          send(text)
        }}
      >
        {orphan && activeJob && (
          <Button
            type="button"
            className="active-task"
            variant="ghost"
            onClick={() =>
              openTask(
                { kind: activeJob.kind === 'mining' ? 'research' : 'backtest', id: activeJob.id },
                activeJob.name,
              )
            }
          >
            {tr('查看运行中的任务')} · {activeJob.done}/{activeJob.total}
          </Button>
        )}
        <div className="chat-context">
          <FileCode2 size={15} />
          <span>
            {strategyName(config)}
            {rowId != null ? tr(' · 组合 #{0}', idLabel(rowId)) : ''}
            {run?.extraResults?.length ? tr(' · {0} 至 {1}', run.baseDate, run.dates.at(-1)) : ''}
          </span>
          <Button
            variant="ghost"
            type="button"
            className="skill-menu"
            title={tr('查看技能')}
            disabled={busy}
            onClick={() => send('/skills', '/skills')}
          >
            /skills
          </Button>
        </div>
        <div className="compose-input">
          <Textarea
            inline
            label={tr('向 AI 提问')}
            ref={input}
            data-focus
            rows={2}
            maxLength={1500}
            value={text}
            placeholder={
              external || locale === 'zh-CN'
                ? tr('例如，研究一个低换手策略，回测两轮')
                : tr('请选择快捷操作或使用中文提问')
            }
            onChange={(e) => editDraft(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === 'Enter' &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing &&
                e.nativeEvent.keyCode !== 229
              ) {
                e.preventDefault()
                send(text)
              }
            }}
          />
          <div className="assistant-tools">
            {info.ai.model ? (
              <SelectField
                className="model-picker label-hidden"
                label={tr('AI 模型')}
                disabled={busy}
                value={external ? 'external' : 'local'}
                onValueChange={(v) => chooseModel(v === 'external')}
                options={[
                  { value: 'local', label: info.ai.local ? tr('本地语义模型') : tr('未安装本地模型') },
                  { value: 'external', label: 'API · ' + info.ai.model },
                ]}
              />
            ) : (
              <span className="local-indicator">
                <Cpu size={15} />
                {info.ai.local ? tr('BGE 中文语义模型 · 本机 GPU') : tr('尚未安装本地模型')}
              </span>
            )}
            {activeRequest ? (
              <Button
                key="stop"
                variant="secondary"
                type="button"
                className="button studio-control arc-ui"
                aria-label={tr('停止等待')}
                title={tr('停止等待')}
                onClick={() => {
                  stopWaiting(activeRequest)
                  input.current?.focus()
                }}
              >
                <Square size={13} fill="currentColor" />
              </Button>
            ) : (
              <Button
                key="send"
                variant="primary"
                type="submit"
                className="arc-ui studio-control button primary"
                disabled={!text.trim()}
                title={tr('发送')}
                aria-label={tr('发送')}
              >
                <ArrowUp size={18} />
              </Button>
            )}
          </div>
        </div>
        <p className="fine" role="status">
          {external ? (
            tr(
              '向 {0} 发送问题和本对话最近 6 轮问答，按需读取策略和指标。每条最多请求 3 次。',
              new URL(info.ai.baseUrl).host,
            )
          ) : !info.ai.local ? (
            tr('请配置 API 并选择模型，或安装本机 GPU 语义模型。')
          ) : (
            <>
              {locale !== 'zh-CN' && <>{tr('本机模型支持中文提问，也可使用快捷操作。')} </>}
              {tr('本机支持常用指令。自由问答请选 API 模型。')}
            </>
          )}
        </p>
      </form>
    </>
  )

  return (
    <Modal
      title={tr('AI 助手')}
      icon={Sparkles}
      drawer={AssistantDrawer}
      close={close}
      cancel={history ? backToChat : undefined}
      tools={
        <ChatNavigation
          history={history}
          busy={busy}
          configure={configure}
          newChat={() => openChat()}
          toggle={() => (history ? backToChat() : showHistory(true))}
        />
      }
    >
      {unavailable && (
        <p className="chat-warning" role="alert">
          {tr('无法访问聊天记录。新消息可能在刷新后丢失。')}
        </p>
      )}
      <div className="chat-workspace">
        {history && (
          <ChatHistory
            open={openChat}
            back={backToChat}
            busy={busy}
            studies={() => {
              backToChat()
              send(tr('查看研究记录'), '查看研究记录')
            }}
          />
        )}
        <div className="current-chat">{chat}</div>
      </div>
      {replacement !== null && (
        <Modal title={tr('替换当前草稿')} close={() => setReplacement(null)}>
          <div className="modal-body">
            <p>{tr('输入框中有未发送的内容。用之前的问题替换后，当前草稿将丢失。')}</p>
          </div>
          <div className="actions">
            <Button
              data-focus=""
              variant="secondary"
              type="button"
              className="arc-ui studio-control button"
              onClick={() => setReplacement(null)}
            >
              {tr('保留草稿')}
            </Button>
            <Button
              type="button"
              variant="danger"
              className="arc-ui studio-control button"
              onClick={() => {
                editDraft(replacement)
                setReplacement(null)
                requestAnimationFrame(() => input.current?.focus())
              }}
            >
              {tr('替换当前草稿')}
            </Button>
          </div>
        </Modal>
      )}
    </Modal>
  )
}
