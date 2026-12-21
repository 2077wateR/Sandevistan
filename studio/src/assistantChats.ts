import { useSyncExternalStore } from 'react'
import { api, errorText, type Config, type Proposal } from './model.ts'

import { skillNames, type MiningDraft, type TaskLink } from './mining.ts'

export type Turn = {
  task?: TaskLink
  // A viewed report is a reference, not permission to replay the job.
  reportId?: string
  reportPeriod?: 1 | 2
  expiredPlan?: boolean
  // Bind a cancellation to the task that was active when the user asked.
  activeJobId?: string
  id: string
  ask: string
  model?: string
  profileId?: string
  reply?: Proposal
  error?: string
  stopped?: 'cancelled' | 'interrupted'
  started: number
  elapsed?: number
  strategy: string
  // Only live suggestions can be used as actions. Never hydrate this snapshot from storage.
  config?: Config
  runId?: string
  rangeIndex: number
  rowId?: number
  applied?: boolean
}

export type Chat = {
  id: string
  title?: string
  updated: number
  draft: string
  turns: Turn[]
}

export function chatTitle(chat: Chat) {
  return (
    chat.title ??
    Array.from((chat.turns[0]?.ask || chat.draft).trim().replace(/\s+/g, ' '))
      .slice(0, 48)
      .join('')
  )
}

export function pending(turn: Turn) {
  return !(turn.reply || turn.error || turn.stopped)
}

// Only completed plain answers from the same provider configuration belong in a prompt.
// A local-only turn or a provider change ends the context, even if the model name matches.
export function conversation(turns: Turn[], profileId: string) {
  const pairs: { question: string; answer: string }[] = []
  let remaining = 6000
  for (let i = turns.length - 1; i >= 0 && pairs.length < 6; --i) {
    const turn = turns[i]
    if (!profileId || turn.profileId !== profileId) break
    const reply = turn.reply
    if (
      !reply?.trace?.modelCalls ||
      reply.trace.planned ||
      reply.tool ||
      reply.patch ||
      reply.target ||
      turn.task ||
      turn.reportId ||
      turn.expiredPlan ||
      turn.stopped ||
      turn.error
    )
      continue
    const question = Array.from(turn.ask).slice(0, 1500)
    const answer = Array.from(reply.text).slice(0, 1500)
    remaining -= question.length + answer.length
    if (remaining < 0) break
    if (question.length && answer.length)
      pairs.unshift({ question: question.join(''), answer: answer.join('') })
  }
  return pairs
}

const blank = (): Chat => ({ id: crypto.randomUUID(), updated: Date.now(), draft: '', turns: [] })
const activeKey = 'sdv-assistant-chat'
const table = 'chats'
const subscribers = new Set<() => void>()
const requests = new Map<string, AbortController>()
let state = { current: blank(), items: [] as Chat[], unavailable: false, loading: true }

function publish(changes: Partial<typeof state>) {
  state = { ...state, ...changes }
  subscribers.forEach((notify) => notify())
}

function subscribe(notify: () => void) {
  subscribers.add(notify)
  return () => subscribers.delete(notify)
}

export function useChats() {
  return useSyncExternalStore(subscribe, () => state)
}

// One record per chat keeps a request finishing in the background independent
// from the active chat. Unsent drafts, credentials and full configs stay out of IndexedDB.
function openDatabase() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('sdv-assistant', 1)
    request.onupgradeneeded = () => request.result.createObjectStore(table, { keyPath: 'id' })
    request.onerror = () => reject(request.error)
    request.onblocked = () => reject(new Error('Blocked'))
    request.onsuccess = () => {
      const db = request.result
      db.onversionchange = () => db.close()
      resolve(db)
    }
  })
}

function unavailable() {
  publish({ unavailable: true, loading: false })
}

const database = openDatabase()

// Keep only the fields that the chat can display or act on. A broken preview
// must not prevent the rest of the conversation from opening.
function readReply(raw?: Proposal, live = false): Proposal | undefined {
  if (typeof raw?.text !== 'string' || !raw.text.trim()) return
  const { text, trace, patch, target, rowId } = raw
  const reply: Proposal = { text }
  // A skill menu only fills the composer. It carries no live plan or execution rights.
  const menu = raw.tool
  if (menu?.name === 'list_skills' && Array.isArray(menu.skills)) {
    reply.tool = { name: 'list_skills', skills: skillNames.filter((name) => menu.skills.includes(name)) }
  }
  if (
    live &&
    raw.tool &&
    [
      'run_research',
      'run_backtest',
      'run_grid_search',
      'list_datasets',
      'list_devices',
      'get_current_strategy',
      'compare_strategies',
      'get_backtest_result',
      'list_research',
      'cancel_task',
    ].includes(raw.tool.name)
  ) {
    reply.tool = raw.tool
  }
  if (trace && Number.isFinite(trace.contextMs) && Number.isFinite(trace.answerMs)) {
    const { contextMs, answerMs, validationMs, rowId } = trace
    reply.trace = { contextMs, answerMs }
    if (trace.planned === true) reply.trace.planned = true
    if (trace.skill && skillNames.includes(trace.skill)) reply.trace.skill = trace.skill
    if (trace.inspected === true) reply.trace.inspected = true
    if (trace.modelCalls && [1, 2, 3].includes(trace.modelCalls)) reply.trace.modelCalls = trace.modelCalls
    if (
      trace.historyTurns != null &&
      Number.isInteger(trace.historyTurns) &&
      trace.historyTurns >= 0 &&
      trace.historyTurns <= 6
    )
      reply.trace.historyTurns = trace.historyTurns
    if (Number.isFinite(validationMs)) reply.trace.validationMs = validationMs
    if (Number.isSafeInteger(rowId)) reply.trace.rowId = rowId
  }
  if (patch && typeof patch === 'object' && Object.keys(patch).length) {
    for (const [key, value] of Object.entries(patch)) {
      if (key === 'axes') {
        if (
          !Array.isArray(patch.axes) ||
          !patch.axes.every(
            (axis) =>
              typeof axis?.name === 'string' &&
              Array.isArray(axis.values) &&
              axis.values.every(Number.isFinite),
          )
        )
          return reply
      } else if (['rebalance', 'topK', 'longPct', 'shortPct', 'lag', 'feeBps'].includes(key)) {
        if (!Number.isFinite(value)) return reply
      } else if (
        !['code', 'name', 'dataset', 'mode', 'start', 'end'].includes(key) ||
        typeof value !== 'string'
      ) {
        return reply
      }
    }
    reply.patch = { ...patch }
    if (patch.axes) reply.patch.axes = patch.axes.map(({ name, values }) => ({ name, values }))
    if (raw.new === true) reply.new = true
  } else if (typeof target === 'string') {
    reply.target = target
    if (Number.isSafeInteger(rowId)) reply.rowId = rowId
  }
  return reply
}

function persist(chat: Chat, remove = false) {
  void database
    .then((db) => {
      const tx = db.transaction(table, 'readwrite')
      tx.onabort = unavailable
      const store = tx.objectStore(table)
      if (remove) store.delete(chat.id)
      else if (chat.turns.length) {
        const turns = chat.turns.map(({ config, activeJobId, reply, ...turn }) => ({
          ...turn,
          // Job IDs can reopen a report. Settings, pending plans and approvals cannot be replayed.
          expiredPlan:
            !turn.task &&
            !turn.reportId &&
            ((!!reply?.tool && reply.tool.name !== 'list_skills') || turn.expiredPlan),
          reply: reply && readReply(reply),
        }))
        store.put({ id: chat.id, title: chat.title, updated: chat.updated, turns })
      }
      // Start committing before a quick refresh can discard outstanding request events.
      tx.commit?.()
    })
    .catch(unavailable)
}

const validTime = (ms: number) => Number.isFinite(ms) && Number.isFinite(new Date(ms).getTime())

function readTask(task?: TaskLink): TaskLink | undefined {
  if (
    task &&
    (task.kind === 'research' || task.kind === 'backtest') &&
    typeof task.id === 'string' &&
    /^[a-f0-9]{32}$/.test(task.id)
  )
    return { id: task.id, kind: task.kind }
}

function restore(chat: Chat) {
  if (
    !chat ||
    typeof chat.id !== 'string' ||
    !validTime(chat.updated) ||
    (chat.title != null && typeof chat.title !== 'string') ||
    !Array.isArray(chat.turns) ||
    !chat.turns.length
  )
    return []
  const turns = chat.turns
    .filter(
      (turn) =>
        turn &&
        typeof turn.id === 'string' &&
        typeof turn.ask === 'string' &&
        typeof turn.strategy === 'string' &&
        validTime(turn.started) &&
        Number.isSafeInteger(turn.rangeIndex) &&
        (!turn.model || typeof turn.model === 'string') &&
        (!turn.error || typeof turn.error === 'string') &&
        (!turn.reply || (typeof turn.reply.text === 'string' && !!turn.reply.text.trim())) &&
        (turn.elapsed == null || Number.isFinite(turn.elapsed)),
    )
    .map((turn): Turn => ({
      id: turn.id,
      task: readTask(turn.task),
      reportId:
        typeof turn.reportId === 'string' && /^[a-f0-9]{32}$/.test(turn.reportId) ? turn.reportId : undefined,
      reportPeriod: turn.reportPeriod === 1 || turn.reportPeriod === 2 ? turn.reportPeriod : undefined,
      expiredPlan: turn.expiredPlan === true,
      ask: turn.ask,
      strategy: turn.strategy,
      model: turn.model,
      profileId:
        typeof turn.profileId === 'string' && /^[a-f0-9]{32}$/.test(turn.profileId)
          ? turn.profileId
          : undefined,
      started: turn.started,
      elapsed: turn.elapsed,
      runId: typeof turn.runId === 'string' ? turn.runId : undefined,
      rangeIndex: turn.rangeIndex,
      rowId: Number.isSafeInteger(turn.rowId) ? turn.rowId : undefined,
      applied: turn.applied === true,
      reply: readReply(turn.reply),
      error: turn.error,
      stopped: pending(turn) ? 'interrupted' : turn.stopped,
    }))
  return turns.length ? [{ ...chat, draft: '', turns }] : []
}

const initial = state.current
void database
  .then((db) => {
    const read = db.transaction(table).objectStore(table).getAll()
    read.onerror = unavailable
    read.onsuccess = () => {
      const saved = (read.result as Chat[]).flatMap(restore).sort((a, b) => b.updated - a.updated)
      const items = [...state.items, ...saved]
      let current = state.current
      if (current === initial) {
        try {
          const id = sessionStorage.getItem(activeKey)
          current = items.find((c) => c.id === id) ?? current
        } catch {
          /* Per-tab selection is optional. */
        }
      }
      publish({ current, items, loading: false })
    }
  })
  .catch(unavailable)

export function selectChat(chat = blank()) {
  try {
    sessionStorage.setItem(activeKey, chat.id)
  } catch {
    /* The thread itself is stored independently. */
  }
  publish({ current: chat })
}

function change(id: string, modify: (chat: Chat) => Chat, save = true) {
  const active = state.current.id === id
  const previous = active ? state.current : state.items.find((item) => item.id === id)
  if (!previous) return
  const chat = modify(previous)
  const items = state.items.filter((item) => item.id !== id)
  if (chat.turns.length || chat.draft.trim()) {
    const index = items.findIndex((item) => item.updated <= chat.updated)
    items.splice(index < 0 ? items.length : index, 0, chat)
  }
  if (save) persist(chat)
  publish({ current: active ? chat : state.current, items })
}

export function editDraft(text: string) {
  change(state.current.id, (chat) => ({ ...chat, draft: text }), false)
}

export function renameChat(id: string, title: string) {
  change(id, (chat) => ({ ...chat, title: title.trim() }))
}

export function deleteChat(chat: Chat) {
  if (chat.turns.some(pending)) return
  persist(chat, true)
  if (state.current.id === chat.id) selectChat()
  publish({ items: state.items.filter((item) => item.id !== chat.id) })
}

export function markApplied(turn: Turn) {
  change(state.current.id, (chat) => ({
    ...chat,
    turns: chat.turns.map((item) => (item.id === turn.id ? { ...item, applied: true } : item)),
  }))
}

export function stopWaiting(turn: Turn) {
  requests.get(turn.id)?.abort()
}

export function attachTask(id: string, task: TaskLink) {
  const owner = state.items.find((chat) => chat.turns.some((t) => t.id === id))
  if (!owner || !readTask(task)) return
  change(owner.id, (chat) => ({
    ...chat,
    updated: Date.now(),
    turns: chat.turns.map((t) => (t.id === id ? { ...t, task, reply: readReply(t.reply) } : t)),
  }))
}

export function updateResearch(id: string, draft: MiningDraft) {
  change(
    state.current.id,
    (chat) => ({
      ...chat,
      turns: chat.turns.map((t) =>
        t.id === id && t.reply?.tool?.name === 'run_research'
          ? { ...t, reply: { ...t.reply, tool: { ...t.reply.tool, draft } } }
          : t,
      ),
    }),
    false,
  )
}

export function openTask(task: TaskLink, title: string) {
  if (!readTask(task)) return
  const existing = state.items.find((chat) => chat.turns.some((turn) => turn.task?.id === task.id))
  if (existing) return selectChat(existing)
  const chat = blank()
  selectChat(chat)
  change(chat.id, (c) => ({
    ...c,
    turns: [
      {
        id: crypto.randomUUID(),
        ask: title,
        strategy: '',
        started: Date.now(),
        rangeIndex: 0,
        task,
        reply: { text: '以下是已保存的回测结果。' },
      },
    ],
  }))
}

export async function askAssistant(turn: Turn, body: object, keepDraft: boolean) {
  const { current } = state
  if (current.turns.some(pending)) return
  if (!current.turns.length) selectChat(current)
  const controller = new AbortController()
  requests.set(turn.id, controller)
  const start = performance.now()
  change(current.id, (chat) => ({
    ...chat,
    turns: [...chat.turns, turn],
    draft: keepDraft ? chat.draft : '',
    updated: turn.started,
  }))
  let result: Partial<Turn>
  try {
    const reply = readReply(await api<Proposal>('assistant', body, controller.signal), true)
    if (!reply) throw Error('请求失败')
    result = { reply }
    if (
      reply.tool?.name === 'get_backtest_result' &&
      reply.tool.reportId &&
      /^[a-f0-9]{32}$/.test(reply.tool.reportId)
    ) {
      result.reportId = reply.tool.reportId
      result.reportPeriod = reply.tool.reportPeriod
    }
  } catch (error) {
    result = controller.signal.aborted ? { stopped: 'cancelled' } : { error: errorText(error) || '请求失败' }
  }
  requests.delete(turn.id)
  const elapsed = Math.round(performance.now() - start)
  change(current.id, (chat) => ({
    ...chat,
    updated: Date.now(),
    turns: chat.turns.map((item) => (item.id === turn.id ? { ...item, ...result, elapsed } : item)),
  }))
}
