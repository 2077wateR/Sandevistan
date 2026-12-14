import { useDeferredValue, useLayoutEffect, useRef, useState } from 'react'
import {
  ChevronRight,
  History,
  FlaskConical,
  LoaderCircle,
  MessageSquare,
  Pencil,
  Search,
  Settings2,
  Trash2,
} from 'lucide-react'
import { ChatHeader } from './prism/fragments/ChatHeader'
import { Button } from './prism/shared/arc/free/button/button'
import { Input } from './prism/shared/arc/free/input/input'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { Actions, ConfirmDelete, Empty, IconButton, Loading, Modal } from './ui.tsx'
import { chatTitle, deleteChat, pending, renameChat, type Chat, useChats } from './assistantChats.ts'
import { locale, tr } from './i18n.ts'
import { localAnswer } from './serviceText.ts'

type OpenChat = (chat?: Chat) => void

export function ChatNavigation({
  history,
  toggle,
  newChat,
  configure,
  busy,
}: {
  history: boolean
  toggle: () => void
  newChat: () => void
  configure: () => void
  busy: boolean
}) {
  const show = tr('聊天记录')
  const create = tr('新建聊天')
  return (
    <ChatHeader
      className="studio-control agent-navigation"
      labels={{
        'Add region to orders': show,
        'Chats, current: Add region to orders': show,
        'New chat': create,
      }}
      slots={{
        'model-claude-opus-5-5': (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="api-link"
            title={tr('API 设置')}
            aria-label={tr('API 设置')}
            disabled={busy}
            onClick={configure}
          >
            <Settings2 size={16} aria-hidden="true" />
            <span className="api-label">{tr('API 设置')}</span>
          </Button>
        ),
      }}
      bind={({ tag, event, args, children }) => {
        if (tag === 'header') args.role = 'presentation'
        if (event === 'chats-current-add-region-to-orders') {
          delete args['aria-haspopup']
          args['aria-expanded'] = history
          args.title = history ? tr('收起记录') : show
          args.className += ' chats-link'
          children.unshift(<History size={16} aria-hidden="true" />)
        } else if (event === 'new-chat') {
          args.title = create
          args.className += ' new-chat'
          children.push(<span>{create}</span>)
        }
      }}
      onAction={({ action }) => {
        if (action === 'new-chat') newChat()
        if (action === 'chats-current-add-region-to-orders') toggle()
      }}
    />
  )
}

function RenameChat({ chat, close }: { chat: Chat; close: () => void }) {
  const [name, setName] = useState(() => chatTitle(chat))
  return (
    <Modal title={tr('重命名聊天')} close={close} icon={Pencil}>
      <form
        onSubmit={(event) => {
          event.preventDefault()
          if (!name.trim()) return
          renameChat(chat.id, name)
          close()
        }}
      >
        <div className="modal-body arc-ui studio-control">
          <Input
            data-focus
            label={tr('聊天标题')}
            autoComplete="off"
            maxLength={100}
            value={name}
            onFocus={(e) => e.target.select()}
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <Actions close={close}>
          <Button type="submit" disabled={!name.trim()} className="arc-ui studio-control button primary">
            {tr('保存')}
          </Button>
        </Actions>
      </form>
    </Modal>
  )
}

export function RecentChats({ items, open, all }: { items: Chat[]; open: OpenChat; all: () => void }) {
  if (!items.length) return null
  return (
    <section className="agent-recent">
      <div className="row">
        <h3>{tr('最近对话')}</h3>
        <Button variant="ghost" type="button" className="end" onClick={all}>
          {tr('查看全部聊天')}
          <ChevronRight size={14} />
        </Button>
      </div>
      {items.slice(0, 2).map((chat) => (
        <Button key={chat.id} variant="ghost" type="button" onClick={() => open(chat)}>
          {chat.turns.some(pending) ? (
            <LoaderCircle className="spin" size={15} />
          ) : (
            <MessageSquare size={15} />
          )}
          <span>{chatTitle(chat)}</span>
        </Button>
      ))}
    </section>
  )
}

function preview(chat: Chat, query: string) {
  const latest = chat.turns.at(-1)
  if (query && !chatTitle(chat).toLowerCase().includes(query)) {
    const match = [
      chat.draft,
      ...chat.turns.flatMap((turn) => [
        turn.ask,
        turn.reply && (turn.model ? turn.reply.text : localAnswer(turn.reply.text)),
        turn.reply?.patch?.code,
      ]),
    ].find((line) => line && line.toLowerCase().includes(query))
    if (!match) return null
    const start = Math.max(0, match.toLowerCase().indexOf(query) - 10)
    return (start ? '…' : '') + match.slice(start)
  }
  if (chat.draft.trim()) return tr('草稿') + ' · ' + chat.draft
  if (!latest) return ''
  if (latest.reply)
    return latest.model && !latest.reply.trace?.planned ? latest.reply.text : localAnswer(latest.reply.text)
  if (latest.error) return tr('请求失败')
  if (latest.stopped) return latest.stopped === 'cancelled' ? tr('已停止等待') : tr('上次请求已中断')
  return tr('正在分析…')
}

export function ChatHistory({
  open,
  back,
  studies,
  busy,
}: {
  open: OpenChat
  back: () => void
  studies: () => void
  busy: boolean
}) {
  const { items, loading, current, unavailable } = useChats()
  const [query, setQuery] = useState('')
  const filter = useDeferredValue(query.trim().toLowerCase())
  const [rename, setRename] = useState<Chat>()
  const [deleting, setDeleting] = useState<Chat>()
  const field = useRef<HTMLInputElement>(null)
  useLayoutEffect(() => {
    field.current?.focus()
  }, [])
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const yesterday = new Date(today)
  yesterday.setDate(today.getDate() - 1)
  const groups = [tr('今天'), tr('昨天'), tr('更早')].map((name) => ({
    name,
    entries: [] as { chat: Chat; summary: string }[],
  }))
  const clock = new Intl.DateTimeFormat(locale, { hour: '2-digit', minute: '2-digit' })
  const date = new Intl.DateTimeFormat(locale, { month: 'short', day: 'numeric', year: 'numeric' })
  for (const chat of items) {
    const summary = preview(chat, filter)
    if (summary == null) continue
    const index = chat.updated >= today.getTime() ? 0 : chat.updated >= yesterday.getTime() ? 1 : 2
    groups[index].entries.push({ chat, summary })
  }
  return (
    <section className="chat-history" aria-label={tr('聊天记录')}>
      <div className="row history-heading">
        <h2>{tr('聊天记录')}</h2>
        <Button variant="ghost" type="button" className="end" onClick={back}>
          <span className="history-back">{tr('返回对话')}</span>
          <span className="history-collapse">{tr('收起记录')}</span>
          <ChevronRight size={15} />
        </Button>
      </div>
      <div className="arc-ui studio-control search">
        <SearchField
          ref={field}
          label={tr('搜索聊天')}
          clearLabel={tr('清空搜索')}
          autoComplete="off"
          value={query}
          placeholder={tr('搜索标题或聊天内容')}
          onValueChange={setQuery}
        />
      </div>
      <Button type="button" variant="ghost" className="study-history" onClick={studies} disabled={busy}>
        <FlaskConical size={15} />
        {tr('查看研究记录')}
      </Button>
      <div className="chat-results">
        {loading ? (
          <Loading />
        ) : groups.every((group) => !group.entries.length) ? (
          <Empty
            title={filter ? tr('没有匹配的聊天') : tr('暂无聊天记录')}
            icon={filter ? Search : MessageSquare}
          />
        ) : (
          groups.map(
            ({ name, entries }, index) =>
              !!entries.length && (
                <section key={index}>
                  <h3>{name}</h3>
                  <ul>
                    {entries.map(({ chat, summary }) => {
                      const pendingReply = chat.turns.some(pending)
                      return (
                        <li key={chat.id} data-selected={chat.id === current.id || undefined}>
                          <Button
                            type="button"
                            variant="ghost"
                            className="history-open"
                            aria-current={chat.id === current.id || undefined}
                            onClick={() => open(chat)}
                          >
                            {pendingReply ? (
                              <LoaderCircle size={16} className="spin" />
                            ) : (
                              <MessageSquare size={16} />
                            )}
                            <span className="history-summary">
                              <strong>{chatTitle(chat)}</strong>
                              <span>{summary}</span>
                              <time dateTime={new Date(chat.updated).toISOString()}>
                                {(index === 2 ? date : clock).format(chat.updated)}
                              </time>
                            </span>
                          </Button>
                          <IconButton
                            label={tr('重命名聊天')}
                            icon={Pencil}
                            size={15}
                            onClick={() => setRename(chat)}
                          />
                          <IconButton
                            label={tr('删除聊天')}
                            icon={Trash2}
                            size={15}
                            disabled={pendingReply}
                            onClick={() => setDeleting(chat)}
                          />
                        </li>
                      )
                    })}
                  </ul>
                </section>
              ),
          )
        )}
      </div>
      {!unavailable && <p className="fine">{tr('聊天记录只保存在此浏览器。')}</p>}
      {rename && <RenameChat chat={rename} close={() => setRename(undefined)} />}
      {deleting && (
        <ConfirmDelete
          title={tr('删除聊天')}
          detail={tr('将从此浏览器删除“{0}”及其中的消息。此操作无法撤销。', chatTitle(deleting))}
          close={() => setDeleting(undefined)}
          remove={() => {
            deleteChat(deleting)
            requestAnimationFrame(() => field.current?.focus())
          }}
        />
      )}
    </section>
  )
}
