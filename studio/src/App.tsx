import Toast from './prism/shared/arc/free/toast/toast'
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react'
import {
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  CircleAlert,
  CircleHelp,
  CodeXml,
  Database,
  Gpu,
  History as HistoryIcon,
  Layers3,
  LayoutDashboard,
  Menu,
  Moon,
  PanelTop,
  Play,
  Plus,
  RefreshCw,
  Settings2,
  Sparkles,
  Sun,
  X,
} from 'lucide-react'
import {
  api,
  type Bootstrap,
  type Config,
  type Devices,
  type DialogName,
  type GPU,
  type Job,
  type NodeConfig,
  type Page,
  type Run,
  type Saved,
  type Summary,
  type Tab,
  type Template,
  type Choice,
  bestRow,
  cardName,
  countGrid,
  dataIssue,
  datasetSelection,
  dateWindows,
  exportCsv,
  isStale,
  keyOf,
  jobPayload,
  noTransferOptions,
  distinctCards,
  message,
  periodView,
  rangeText,
} from './model.ts'
import { Empty, IconButton, Loading, Modal, Actions, Segmented } from './ui.tsx'
import { GpuPicker, RunTargets, type Picker } from './GpuPicker.tsx'
import { Performance, Plot, type ChartMode, MetricsStrip } from './Chart.tsx'
import { Reports } from './Reports.tsx'
import { PeriodSwitch } from './PeriodSwitch.tsx'
import { Editor, StudioEditor, WorkHeading } from './Workspace.tsx'
import { useStrategyCheck } from './useStrategyCheck.ts'
import type { Turn } from './Assistant.tsx'
import type { EditorMethods } from './Editor.tsx'

const GridForm = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.GridForm })))
const NameForm = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.NameForm })))
const OperatorList = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.OperatorList })))
const Settings = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.Settings })))
const Templates = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.Templates })))
const Library = lazy(() => import('./Library.tsx').then((m) => ({ default: m.Library })))
const History = lazy(() => import('./Library.tsx').then((m) => ({ default: m.History })))
const DevicePage = lazy(() => import('./Devices.tsx').then((m) => ({ default: m.DevicePage })))
const Assistant = lazy(() => import('./Assistant.tsx').then((m) => ({ default: m.Assistant })))
const ApiSettings = lazy(() => import('./ApiSettings.tsx').then((m) => ({ default: m.ApiSettings })))
const NodeForm = lazy(() => import('./NodeForm.tsx'))
const DatabasePage = lazy(() => import('./Database.tsx'))

const pages = [
  ['work', '策略工作台', LayoutDashboard],
  ['library', '策略库', Layers3],
  ['database', '数据库', Database],
  ['history', '回测记录', HistoryIcon],
  ['devices', '计算资源', Gpu],
] as const

const systemScheme = matchMedia('(prefers-color-scheme: dark)')
function subscribeToSystemScheme(change: () => void) {
  systemScheme.addEventListener('change', change)
  return () => systemScheme.removeEventListener('change', change)
}

function currentPage(): Page {
  return pages.find(([key]) => location.hash === '#' + key)?.[0] ?? 'work'
}
function getStorage<T>(key: string, initial: T) {
  try {
    return (JSON.parse(localStorage.getItem(key) ?? 'null') as T) ?? initial
  } catch {
    return initial
  }
}
function setStorage(key: string, data: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(data))
    return true
  } catch {
    return false
  }
}
const draft = (config: Config, runId?: string): Saved => ({
  id: crypto.randomUUID(),
  config,
  runId,
  updated: Date.now(),
})
function initialize(info: Bootstrap) {
  const previous = getStorage<{ list: Saved[]; id: string } | null>('sdv-studio-1', null)
  if (previous?.list?.some((s) => s.id === previous.id)) return previous
  const latest = info.history[0]
  const item = draft(latest?.config ?? info.defaults, latest?.id)
  return { list: [item], id: item.id }
}

export default function App() {
  const [info, setInfo] = useState<Bootstrap | null>(null),
    [error, setError] = useState('')
  const load = useCallback(async () => {
    setError('')
    try {
      setInfo(await api<Bootstrap>('bootstrap'))
    } catch (e) {
      setError(message(e))
    }
  }, [])
  useEffect(() => {
    void load()
  }, [load])
  if (!info)
    return (
      <div className="start-page">
        <img src="/mark.svg" alt="" width={46} height={46} />
        <h1>Sandevistan</h1>
        {error ? (
          <Empty
            title="本机服务连接失败"
            detail={error + '。可在项目根目录运行 ./studio/start.sh。'}
            icon={CircleAlert}
          >
            <button className="button" type="button" onClick={load}>
              <RefreshCw size={15} />
              重试
            </button>
          </Empty>
        ) : (
          <Loading label="正在打开策略工作台" />
        )}
      </div>
    )
  return <Studio initial={info} />
}

function Studio({ initial }: { initial: Bootstrap }) {
  const [info, setInfo] = useState(initial)
  const [page, navigate] = useState(currentPage)
  const [store, save] = useState(() => initialize(initial))
  const [stored, setStored] = useState(true)
  const active = store.list.find((s) => s.id === store.id)!
  const cfg = active.config
  const [undo, setUndo] = useState<Config | null>(null)
  const [modal, open] = useState<DialogName | null>(null)
  const [axisIndex, focusAxis] = useState(0)
  const [node, editNode] = useState<NodeConfig | undefined>()
  const [probes, setProbes] = useState<Record<string, GPU[]>>({})
  const [hardware, local] = useState<Devices | null>(null),
    [refreshing, refresh] = useState(false)
  const [deviceKey, setKey] = useState(() => getStorage('sdv-local-card', ''))
  // null keeps the legacy single-device mode. An empty list is an explicit
  // deselection. Never restore an SSH choice from browser storage.
  const [pool, setPool] = useState<string[] | null>(() => {
    const saved = getStorage<unknown>('sdv-local-pool', null)
    return Array.isArray(saved)
      ? [...new Set(saved.filter((k) => typeof k === 'string' && k.startsWith('local:')))]
      : null
  })
  useEffect(() => {
    setStorage('sdv-local-pool', pool?.filter((k) => k.startsWith('local:')) ?? null)
  }, [pool])
  const [job, setJob] = useState<Job | null>(initial.job)
  const [starting, setStarting] = useState(false)
  const [transferOptions, setTransferOptions] = useState(noTransferOptions)
  const [report, setRun] = useState<Run | null>(null)
  const [rangeIndex, setRangeIndex] = useState(0)
  const run = report && periodView(report, rangeIndex)
  const [rowId, setRowId] = useState(0)
  const [tab, setTab] = useState<Tab>('grid')
  const [mode, setMode] = useState<ChartMode>('gain')
  const check = useStrategyCheck(cfg)
  const validation = check?.error ?? null
  const checked = check?.result ?? null
  const [notice, notify] = useState<{ text: string; bad: boolean } | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [apiSettings, showApiSettings] = useState(false)
  // Consent to use an API is scoped to this tab and this exact saved configuration.
  const [apiVersion, selectApi] = useState<string | null>(null)
  const [theme, setTheme] = useState(document.documentElement.dataset.preference ?? 'dark')
  const prefersDark = useSyncExternalStore(subscribeToSystemScheme, () => systemScheme.matches)
  const dark = theme === 'dark' || (theme === 'system' && prefersDark)
  const [mobileMenu, menu] = useState(false)
  const handle = useRef<EditorMethods | null>(null)
  const full = useRef<EditorMethods | null>(null)
  const [fullOperators, showOperators] = useState(false)
  const deviceRequest = useRef(0)
  const toast = useCallback((text: string, bad = false) => notify({ text, bad }), [])
  const fail = useCallback((e: unknown) => toast(message(e), true), [toast])
  const close = () => {
    showApiSettings(false)
    showOperators(false)
    open(null)
  }
  function go(dest: Page) {
    close()
    menu(false)
    location.hash = dest
    navigate(dest)
    window.scrollTo(0, 0)
  }
  function switchTheme(value: string) {
    try {
      localStorage.setItem('sdv-theme', value)
    } catch {
      toast('主题将仅用于当前页面')
    }
    setTheme(value)
  }
  useLayoutEffect(() => {
    document.documentElement.dataset.preference = theme
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#080a12' : '#ffffff')
  }, [theme, dark])
  useEffect(() => {
    const listener = () => navigate(currentPage())
    const sync = (event: StorageEvent) => {
      if (event.key !== null && event.key !== 'sdv-theme') return
      const value = event.newValue
      setTheme(value === 'light' || value === 'system' ? value : 'dark')
    }
    window.addEventListener('storage', sync)
    window.addEventListener('hashchange', listener)
    return () => {
      window.removeEventListener('storage', sync)
      window.removeEventListener('hashchange', listener)
    }
  }, [])
  useEffect(() => {
    document.title = pages.find(([p]) => page === p)?.[1] + ' · Sandevistan'
  }, [page])
  useEffect(() => {
    if (!notice) return
    const tid = setTimeout(() => notify(null), notice.bad ? 9000 : 3400)
    return () => clearTimeout(tid)
  }, [notice])
  useEffect(() => {
    setStored(setStorage('sdv-studio-1', store))
  }, [store])
  const getCards = useCallback(async (force = false) => {
    const index = ++deviceRequest.current
    refresh(true)
    try {
      const reply = await api<Devices>('devices', force ? {} : undefined)
      if (index === deviceRequest.current) local(reply)
    } catch (e) {
      if (index === deviceRequest.current) local({ cards: [], error: message(e), cuda: null })
    } finally {
      if (index === deviceRequest.current) refresh(false)
    }
  }, [])
  useEffect(() => {
    void getCards()
  }, [getCards])
  useEffect(() => {
    if (page !== 'devices' && modal !== 'devices') return
    void getCards()
    const tid = setInterval(() => {
      if (document.visibilityState === 'visible') void getCards()
    }, 6000)
    return () => clearInterval(tid)
  }, [page, modal, getCards])
  const choices = useMemo<Choice[]>(
    () => [
      ...(hardware?.cards ?? []).filter((g) => g.available).map((gpu) => ({ gpu })),
      ...info.nodes.flatMap((n) =>
        (probes[n.id] ?? []).filter((g) => g.available).map((gpu) => ({ node: n, gpu })),
      ),
    ],
    [hardware, probes, info.nodes],
  )
  const single =
    choices.find((d) => keyOf(d) === deviceKey) ??
    (deviceKey && !deviceKey.startsWith('local:') ? undefined : choices.find((c) => !c.node))
  const byKey = new Map(choices.map((c) => [keyOf(c), c]))
  const selected = pool === null ? (single ? [single] : []) : pool.flatMap((key) => byKey.get(key) ?? [])
  const tasks = countGrid(cfg.axes) * dateWindows(cfg).length
  const participating = selected.slice(0, tasks)
  const hasRemote = participating.some((c) => c.node)
  const usePackage = participating.some((c) => c.node && c.gpu.usePackage)
  const localData = participating.some((c) => !c.node || c.gpu.usePackage)
  const staleCards = pool !== null && pool.length !== selected.length
  const chooseSingle = (c: Choice) => {
    setKey(keyOf(c))
    if (!c.node) setStorage('sdv-local-card', keyOf(c))
  }
  const picker: Picker = {
    parallel: pool !== null,
    choices,
    selected,
    tasks,
    changeMode(parallel) {
      if (parallel) setPool(selected.map(keyOf))
      else {
        if (selected.length) chooseSingle(selected[0])
        else setKey('')
        setPool(null)
      }
    },
    replace(cards) {
      setPool(distinctCards(cards).map(keyOf))
    },
    choose(c) {
      if (pool !== null) {
        const key = keyOf(c)
        setPool(pool.includes(key) ? pool.filter((k) => k !== key) : [...pool, key])
        return
      }
      chooseSingle(c)
      close()
      toast('已选择 ' + (c.node?.name ?? '本机') + ' · ' + cardName(c.gpu.name))
    },
  }
  const updateProbes = (id: string, cards: GPU[]) => {
    setProbes((old) => ({ ...old, [id]: cards }))
    const available = new Set(cards.filter((g) => g.available).map((g) => id + ':' + (g.uuid || g.index)))
    setPool((keys) => keys?.filter((k) => !k.startsWith(id + ':') || available.has(k)) ?? null)
  }
  const showGrid = (index: number) => {
    focusAxis(index)
    open('grid')
  }
  const openDialog = (d: DialogName) => open(d)
  const update = (data: Partial<Config>, reversible = false, id = store.id) => {
    if (id === store.id) setUndo(reversible ? cfg : null)
    save((s) => ({
      ...s,
      list: s.list.map((item) =>
        item.id !== id ? item : { ...item, config: { ...item.config, ...data }, updated: Date.now() },
      ),
    }))
  }
  const apply = (data: Partial<Config>) => {
    update(data, true)
    close()
  }
  const create = (config: Config, runId?: string) => {
    const item = draft(config, runId)
    save((s) => ({ id: item.id, list: [item, ...s.list] }))
    setUndo(null)
    go('work')
  }
  const fromTemplate = (t: Template) => create({ ...cfg, name: t.name, code: t.code, axes: t.axes })
  const pick = (item: Saved) => {
    save((s) => ({ ...s, id: item.id }))
    setUndo(null)
    go('work')
  }
  const openSummary = (summary: Summary) => {
    const match = store.list.find(
      (s) => s.runId === summary.id && JSON.stringify(s.config) === JSON.stringify(summary.config),
    )
    if (match) pick(match)
    else create(summary.config, summary.id)
  }
  const updateItems = (items: Saved[]) => {
    if (!items.length) items = [draft(info.defaults)]
    if (!items.some((s) => s.id === store.id)) setUndo(null)
    save({ list: items, id: items.some((s) => s.id === store.id) ? store.id : items[0].id })
  }
  const refreshNodes = (nodes: NodeConfig[], changedId?: string) => {
    const valid = nodes.filter(
      (n) => n.id !== changedId && info.nodes.some((p) => JSON.stringify(n) === JSON.stringify(p)),
    )
    setProbes(Object.fromEntries(valid.map((n) => [n.id, probes[n.id] ?? []])))
    const keep = (key: string) => key.startsWith('local:') || valid.some((n) => key.startsWith(n.id + ':'))
    if (!keep(deviceKey)) setKey('')
    setPool((keys) => keys?.filter(keep) ?? null)
    setInfo((i) => ({ ...i, nodes }))
    close()
  }
  const updateHistory = (history: Summary[]) => setInfo((i) => ({ ...i, history }))
  const removeSummary = async (id: string) => {
    try {
      updateHistory(await api<Summary[]>('runs/remove', { id }))
      save((s) => ({ ...s, list: s.list.map((d) => (d.runId === id ? { ...d, runId: undefined } : d)) }))
      toast('已移除回测记录')
    } catch (e) {
      fail(e)
    }
  }
  useEffect(() => {
    const controller = new AbortController()
    setRun(null)
    setRangeIndex(0)
    setRowId(0)
    setMode('gain')
    setTab('grid')
    if (active.runId) {
      api<Run>('runs/' + active.runId, undefined, controller.signal)
        .then((report) => {
          if (controller.signal.aborted) return
          setRun(report)
          setRowId(bestRow(report).id)
          if (report.extraResults?.length) setTab('ranges')
        })
        .catch((e) => {
          if (!controller.signal.aborted) fail(e)
        })
    }
    return () => controller.abort()
  }, [active.runId, store.id, fail])
  const row = run?.rows.find((r) => r.id === rowId)
  const source = info.datasets.find((d) => d.id === cfg.dataset)
  const inputIssue =
    usePackage && hardware && !hardware.cards.some((g) => g.available)
      ? '自动准备需要本机 CUDA 显卡处理行情，请改用远端已有项目。'
      : dataIssue(cfg, source, checked, hasRemote, usePackage, localData || !hasRemote)
  const disabled = starting
    ? '正在提交任务'
    : !hardware
      ? '正在检测 GPU'
      : staleCards
        ? '已选显卡不可用，请重新选择'
        : !participating.length
          ? '需要可用的 CUDA 显卡'
          : inputIssue || (validation ?? '正在校验策略')
  const [pending] = useState(() => getStorage<{ job: string; strategy: string } | null>('sdv-job', null))
  const owner = useRef(pending)
  useEffect(() => {
    if (!pending || pending.job === initial.job?.id) return
    // A job may have finished while the tab was closed or reloading.
    if (initial.history.some((r) => r.id === pending.job)) {
      save((s) => ({
        ...s,
        list: s.list.map((d) => (d.id === pending.strategy ? { ...d, runId: pending.job } : d)),
      }))
    }
    owner.current = null
    setStorage('sdv-job', null)
  }, [pending, initial])
  async function submit(confirmed = false) {
    if (job || starting) return
    if (!participating.length || disabled) {
      toast(disabled || '请选择可用显卡', true)
      return
    }
    if ((hasRemote || selected.length > 1) && !confirmed) {
      setTransferOptions(noTransferOptions)
      open('run')
      return
    }
    setStarting(true)
    close()
    try {
      const task = await api<Job>(
        'jobs',
        jobPayload(cfg, participating, confirmed ? transferOptions : undefined),
      )
      owner.current = { job: task.id, strategy: store.id }
      setStorage('sdv-job', owner.current)
      setJob(task)
    } catch (e) {
      fail(e)
    } finally {
      setStarting(false)
    }
  }
  const cancel = async () => {
    if (!job) return
    try {
      await api<Job>('jobs/cancel', { id: job.id })
    } catch (e) {
      fail(e)
    }
  }
  useEffect(() => {
    if (!job?.id) return
    let stop = false,
      tid: number
    const poll = async () => {
      try {
        const next = await api<Job>('jobs/' + job.id)
        if (stop) return
        if (next.state === 'running') {
          setJob(next)
          tid = window.setTimeout(poll, 450)
          return
        }
        if (next.state === 'done') {
          const state = owner.current
          if (state && state.job === next.id) {
            save((s) => ({
              ...s,
              list: s.list.map((x) => (x.id === state.strategy ? { ...x, runId: next.id } : x)),
            }))
          }
          toast(next.name + ' · ' + next.total + ' 次回测已完成')
          api<Summary[]>('runs').then(updateHistory).catch(fail)
        } else toast(next.message, next.state === 'error')
        setJob(null)
        owner.current = null
        setStorage('sdv-job', null)
      } catch (e) {
        if (!stop) {
          setJob(null)
          fail(e)
        }
      }
    }
    tid = window.setTimeout(poll, 150)
    return () => {
      stop = true
      clearTimeout(tid)
    }
  }, [job?.id, toast, fail])
  function act(t: Turn) {
    const a = t.reply!
    if (a.patch) {
      if (a.new) create({ ...cfg, ...a.patch })
      else apply(a.patch)
      setTurns((list) => list.map((item) => (item.id === t.id ? { ...item, applied: true } : item)))
      toast('已应用助手建议')
      return
    }
    if (!a.target) return
    close()
    if (a.target === 'history' || a.target === 'devices') {
      go(a.target)
      return
    }
    go('work')
    switch (a.target) {
      case 'heat':
        setTab('heat')
        requestAnimationFrame(() => document.querySelector('.reports')?.scrollIntoView({ block: 'nearest' }))
        break
      case 'draw':
        setRowId(t.rowId ?? 0)
        setMode('draw')
        break
      case 'ic':
        setRowId(t.rowId ?? 0)
        setMode('ic')
        setTab('ic')
        break
      case 'select':
        setRowId(a.rowId!)
        setMode('gain')
        break
      case 'grid':
        showGrid(0)
        break
      case 'export':
        if (report && row) exportCsv(report, row, 'grid', rangeIndex)
        break
      default:
        openDialog(a.target)
    }
  }
  useEffect(() => {
    const shortcut = (e: KeyboardEvent) => {
      if (e.isComposing) return
      if (e.key === 'Escape') menu(false)
      if (!(e.ctrlKey || e.metaKey)) return
      if (e.key === 'Enter' && page === 'work' && (!modal || (modal === 'editor' && !fullOperators))) {
        e.preventDefault()
        void submit()
      }
      if (e.key.toLowerCase() === 's' && !modal) {
        e.preventDefault()
        if (document.querySelector('dialog[open]')) return
        toast(setStorage('sdv-studio-1', store) ? '已保存至本机浏览器' : '浏览器存储不可用', !stored)
      }
    }
    document.addEventListener('keydown', shortcut)
    return () => document.removeEventListener('keydown', shortcut)
  })
  const editorProps = { config: cfg, info, onEdit: (code: string) => update({ code }) }
  return (
    <>
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main')?.focus()
        }}
      >
        跳到工作区
      </a>
      <header className="site-head">
        <div className="shell nav-shell">
          <a href="#work" className="brand" onClick={() => go('work')}>
            <img src="/mark.svg" width={34} height={34} alt="" />
            <span>Sandevistan</span>
          </a>
          <nav aria-label="主导航" id="navigation" className={mobileMenu ? 'opened' : ''}>
            {pages.map(([key, label, Icon]) => (
              <a
                key={key}
                href={'#' + key}
                aria-current={page === key ? 'page' : undefined}
                onClick={() => go(key)}
              >
                <Icon size={17} />
                {label}
              </a>
            ))}
            <button
              className="mobile-help"
              type="button"
              onClick={() => {
                menu(false)
                open('help')
              }}
            >
              <CircleHelp size={17} />
              帮助与偏好
            </button>
          </nav>
          <div className="nav-actions">
            <button
              type="button"
              className="device-btn"
              onClick={() => open('devices')}
              aria-label="选择计算设备"
            >
              <i className={'dot' + (selected.length && !staleCards ? '' : ' unavailable')} />
              <span>
                {!hardware
                  ? '检测显卡…'
                  : staleCards
                    ? '重新选择显卡'
                    : picker.parallel
                      ? selected.length + ' 张已选'
                      : single
                        ? cardName(single.gpu.name)
                        : '无可用 GPU'}
              </span>
              <ChevronDown size={13} />
            </button>
            <i className="divider" />
            <IconButton
              label={dark ? '切换浅色模式' : '切换深色模式'}
              icon={dark ? Sun : Moon}
              onClick={() => switchTheme(dark ? 'light' : 'dark')}
              size={18}
            />
            <IconButton
              label="帮助与偏好"
              icon={CircleHelp}
              className="help"
              onClick={() => open('help')}
              size={18}
            />
            <button type="button" className="ai-btn" onClick={() => open('ai')}>
              <Sparkles size={17} />
              AI 助手
            </button>
            <IconButton
              label="导航菜单"
              icon={mobileMenu ? X : Menu}
              className="menu-button"
              aria-expanded={mobileMenu}
              aria-controls="navigation"
              onClick={() => menu(!mobileMenu)}
            />
          </div>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="shell stage">
        {page === 'work' && (
          <>
            <WorkHeading
              config={cfg}
              info={info}
              open={openDialog}
              saved={stored}
              job={job}
              cancel={cancel}
              submit={() => submit()}
              disabled={disabled}
              rangeDays={hasRemote && !localData ? undefined : checked?.rangeDays}
              undo={undo ? () => update({ extraRanges: undefined, ...undo }) : undefined}
            />
            {picker.parallel && selected.length > 0 && !staleCards && (
              <div className="gpu-work-summary">
                <Gpu size={16} />
                <strong>
                  {job && '下次回测 · '}
                  {participating.length > 1 ? participating.length + ' 卡并行' : '单卡执行'}
                </strong>
                <span>
                  {participating
                    .map(
                      (c) =>
                        (c.node?.name || '本机') + ' · GPU ' + c.gpu.index + ' · ' + cardName(c.gpu.name),
                    )
                    .join('　+　')}
                </span>
                {selected.length > participating.length && (
                  <span>
                    仅 {tasks} 份任务，另有 {selected.length - participating.length} 张待命
                  </span>
                )}
                <button type="button" className="plain accent end" onClick={() => open('devices')}>
                  调整显卡
                </button>
              </div>
            )}
            {!job && hardware && (staleCards || !selected.length) && (
              <div className="warning">
                <CircleAlert size={16} />
                {staleCards
                  ? '部分已选显卡不可用。'
                  : picker.parallel
                    ? '请勾选至少一张可用显卡。'
                    : hardware.error || '当前选择的显卡不可用。'}
                {staleCards && (
                  <button type="button" className="plain" onClick={() => picker.replace(selected)}>
                    移除失效选择
                  </button>
                )}
                <button type="button" className="plain" onClick={() => go('devices')}>
                  管理计算资源 <ArrowRight size={14} />
                </button>
              </div>
            )}
            {inputIssue && (
              <div className="warning" role="alert">
                <CircleAlert size={16} />
                {inputIssue}
                <button type="button" className="plain" onClick={() => open('settings')}>
                  调整配置 <ArrowRight size={14} />
                </button>
              </div>
            )}
            <div className="workspace">
              <StudioEditor
                key={active.id}
                config={cfg}
                info={info}
                validation={validation}
                handle={handle}
                change={editorProps.onEdit}
                open={openDialog}
                grid={showGrid}
              />
              <Performance
                run={run}
                rangeIndex={rangeIndex}
                changeRange={setRangeIndex}
                row={row}
                stale={!!run && isStale(cfg, run)}
                mode={mode}
                change={setMode}
                select={setRowId}
                expand={() => open('chart')}
                job={job}
                revert={() => run && apply({ extraRanges: undefined, ...run.config })}
              />
            </div>
            <Reports
              key={run?.id}
              report={report}
              rangeIndex={rangeIndex}
              changeRange={setRangeIndex}
              row={row}
              select={setRowId}
              tab={tab}
              setTab={setTab}
              onApply={(r) =>
                run &&
                create({
                  ...run.config,
                  name: (run.config.name + ' · 组合 ' + (r.id + 1)).slice(0, 60),
                  axes: Object.entries(r.params).map(([name, v]) => ({ name, values: [v] })),
                })
              }
            />
          </>
        )}
        <Suspense fallback={<Loading label="正在打开页面" />}>
          {page === 'library' && (
            <Library
              items={store.list}
              info={info}
              stored={stored}
              edit={(id, config) => update(config, true, id)}
              create={() => open('new')}
              template={() => open('templates')}
              restore={create}
              update={updateItems}
              copy={(s) => create({ ...s.config, name: s.config.name.slice(0, 54) + ' · 副本' }, s.runId)}
            />
          )}
          {page === 'database' && (
            <DatabasePage
              datasets={info.datasets}
              current={cfg.dataset}
              imported={(item) =>
                setInfo((prev) => ({
                  ...prev,
                  datasets: [...prev.datasets.filter((d) => d.id !== item.id), item],
                }))
              }
              onUse={(item) => {
                if (cfg.dataset !== item.id) {
                  apply(datasetSelection(item, cfg.topK))
                  toast('已选用' + item.name + '，回测区间已切换为全部交易日')
                }
                go('work')
              }}
            />
          )}
          {page === 'history' && <History items={info.history} open={openSummary} remove={removeSummary} />}
          {page === 'devices' && (
            <DevicePage
              local={hardware}
              nodes={info.nodes}
              picker={picker}
              refresh={() => getCards(true)}
              busy={refreshing}
              probes={probes}
              updateProbes={updateProbes}
              save={refreshNodes}
              edit={(n) => {
                editNode(n)
                open('node')
              }}
            />
          )}
        </Suspense>
      </main>
      <Suspense fallback={<Loading label="正在打开对话框" />}>
        {modal === 'node' && <NodeForm node={node} close={close} saved={refreshNodes} />}
        {modal === 'ai' && (
          <Assistant
            config={cfg}
            info={info}
            external={apiVersion === info.ai.version}
            chooseModel={(useApi) => selectApi(useApi ? info.ai.version : null)}
            configure={() => showApiSettings(true)}
            run={run}
            rangeIndex={rangeIndex}
            rowId={row?.id}
            turns={turns}
            update={setTurns}
            close={close}
            act={act}
          />
        )}
        {modal === 'name' && <NameForm config={cfg} apply={apply} close={close} />}
        {modal === 'new' && (
          <NameForm
            config={cfg}
            create
            apply={(p) =>
              create({
                ...cfg,
                ...p,
                axes: [],
                code: '# 在下方编写因子，最后一行输出 score\nscore = cs_rank(pct_change(close, 20))',
              })
            }
            close={close}
          />
        )}
        {modal === 'templates' && <Templates info={info} create={fromTemplate} close={close} />}
        {modal === 'grid' && (
          <GridForm config={cfg} info={info} focus={axisIndex} apply={apply} close={close} />
        )}
        {(modal === 'settings' || modal === 'dates') && (
          <Settings
            config={cfg}
            apply={apply}
            datasets={info.datasets}
            changeDatasets={(datasets) => setInfo((i) => ({ ...i, datasets }))}
            datesOnly={modal === 'dates'}
            close={close}
          />
        )}
        {modal === 'operators' && (
          <OperatorList
            info={info}
            close={close}
            insert={(text) => {
              close()
              requestAnimationFrame(() => handle.current?.insert(text))
            }}
          />
        )}
      </Suspense>
      {modal === 'editor' && (
        <Modal title={'因子编辑器 · ' + cfg.name} style="expanded" icon={CodeXml} close={close}>
          <Suspense fallback={<Loading />}>
            <Editor {...editorProps} full handle={full} />
          </Suspense>
          <div className="actions">
            <span className={validation ? 'error-text' : 'positive'}>
              {validation ?? '正在校验'}
              {validation === '' ? '语法通过' : ''}
            </span>
            <button type="button" className="button end" onClick={() => showOperators(true)}>
              算子库
            </button>
            <button type="button" className="button primary" onClick={close}>
              完成
            </button>
          </div>
        </Modal>
      )}
      {modal === 'editor' && fullOperators && (
        <Suspense fallback={<Loading label="正在打开算子库" />}>
          <OperatorList
            info={info}
            close={() => showOperators(false)}
            insert={(text) => {
              showOperators(false)
              requestAnimationFrame(() => full.current?.insert(text))
            }}
          />
        </Suspense>
      )}
      {modal === 'chart' && run && row && (
        <Modal title={'回测概览 · ' + run.config.name} style="expanded" icon={PanelTop} close={close}>
          <PeriodSwitch run={run} index={rangeIndex} change={setRangeIndex} />
          <MetricsStrip row={row} />
          <Plot run={run} row={row} mode={mode} change={setMode} />
        </Modal>
      )}
      {modal === 'devices' && (
        <GpuPicker picker={picker} error={hardware?.error} close={close} manage={() => go('devices')} />
      )}
      {modal === 'pick' && (
        <Modal title="切换策略" close={close} icon={Layers3}>
          <div className="modal-body">
            <div className="operator-list">
              {store.list.map((s) => (
                <button key={s.id} type="button" onClick={() => pick(s)}>
                  <CodeXml size={18} />
                  <div>
                    <b>{s.config.name}</b>
                    <span>{countGrid(s.config.axes)} 组参数</span>
                  </div>
                  {s.id === store.id && <Check size={17} />}
                </button>
              ))}
            </div>
            <button type="button" className="button dashed" onClick={() => open('new')}>
              <Plus size={16} />
              新建策略
            </button>
          </div>
        </Modal>
      )}
      {modal === 'run' && (
        <Modal title="确认运行回测" close={close} icon={Play}>
          <div className="modal-body">
            <p>
              {cfg.name} · {countGrid(cfg.axes)} 组 × {dateWindows(cfg).length} 个时段
            </p>
            <ul>
              {dateWindows(cfg).map((r) => (
                <li key={rangeText(r)}>{rangeText(r)}</li>
              ))}
            </ul>
            <RunTargets
              cards={participating}
              tasks={tasks}
              source={source?.name}
              options={transferOptions}
              change={setTransferOptions}
            />
            {selected.length > participating.length && (
              <p>
                仅有 {tasks} 份独立任务。其余 {selected.length - participating.length}{' '}
                张显卡待命，不会收到任务或数据。
              </p>
            )}
            {disabled && <p className="error-text">{disabled}</p>}
          </div>
          <Actions close={close}>
            <button
              type="button"
              disabled={!!disabled || !!job}
              className="button primary"
              onClick={() => submit(true)}
            >
              确认运行
            </button>
          </Actions>
        </Modal>
      )}
      {modal === 'help' && (
        <Modal title="帮助与偏好" icon={BookOpen} close={close}>
          <div className="modal-body instructions">
            <h3>界面主题</h3>
            <Segmented
              label="主题"
              items={[
                ['system', '跟随系统'],
                ['light', '浅色'],
                ['dark', '深色'],
              ]}
              value={theme}
              change={switchTheme}
            />
            <h3>AI 助手</h3>
            <div className="row api-preference">
              <span>{info.ai.model || '尚未配置模型服务'}</span>
              <button className="button compact end" type="button" onClick={() => showApiSettings(true)}>
                <Settings2 size={15} />
                API 设置
              </button>
            </div>
            <h3>编写策略</h3>
            <p>
              使用行情字段、算子和算术运算组合因子。支持多行赋值，使用 <code>score = ...</code>{' '}
              输出分数。参数值在网格中填写，未参与输出的参数需移除。
            </p>
            <p>
              <kbd>Ctrl</kbd> + <kbd>Enter</kbd> 运行回测　<kbd>Ctrl</kbd> + <kbd>Space</kbd> 代码补全
            </p>
            <h3>读取报告</h3>
            <p>
              在参数网格下方点「设置时段」，可添加自定义日期范围，或按年、按季生成对比时段。每段独立回测，切换时段时保留当前组合。「时段对比」的
              CSV 包含全部时段和组合。
            </p>
            <p>
              默认显示夏普比率最高的组合。选择表格行切换曲线，方向键可逐日查看。收益按实际结算日记录，不包含截止日之后的收益。
            </p>
            <p>
              基准是可交易标的的等权收益。模拟组合忽略借券成本、冲击成本与涨跌停约束，停牌时保留原有权重，缺失收益按零处理。输入价格不自动复权。
            </p>
            <h3>本机数据</h3>
            <p>
              草稿保存在此浏览器，报告、行情副本与节点配置在本机服务目录。保存远程节点不会自动连接。所有回测均需兼容的
              NVIDIA GPU。
            </p>
          </div>
        </Modal>
      )}
      {apiSettings && (
        <Suspense fallback={<Loading label="正在打开 API 设置" />}>
          <ApiSettings
            close={(latest) => {
              if (latest && latest.version !== info.ai.version) {
                setInfo((prev) => ({ ...prev, ai: latest }))
                selectApi(null)
              }
              showApiSettings(false)
            }}
            saved={(ai, useApi) => {
              setInfo((prev) => ({ ...prev, ai }))
              selectApi(useApi ? ai.version : null)
              showApiSettings(false)
              if (useApi && modal === 'help') open('ai')
            }}
          />
        </Suspense>
      )}
      <div className="arc-ui studio-control toast-region" data-error={notice?.bad || undefined}>
        {notice && (
          <Toast
            title={notice.text}
            duration={0}
            closeLabel="关闭提示"
            icon={notice.bad ? <CircleAlert size={16} /> : undefined}
            onOpenChange={(open) => {
              if (!open) notify(null)
            }}
          />
        )}
      </div>
    </>
  )
}
