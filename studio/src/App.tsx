import { strategyName, datasetLabel, datasetName, templateName } from './display.ts'
import { serviceText } from './serviceText.ts'
import { tr, getLocale, languages, setLanguage, subscribeLanguage, type Locale } from './i18n.ts'
import Toast from './prism/shared/arc/free/toast/toast'
import { Alert } from './prism/shared/arc/free/alert/alert'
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
  ChevronDown,
  CircleAlert,
  CircleHelp,
  CodeXml,
  Database,
  Gpu,
  History as HistoryIcon,
  Layers3,
  LayoutDashboard,
  Languages,
  Menu,
  Moon,
  PanelTop,
  Play,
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
  type Dataset,
  type Devices,
  type DialogName,
  type GPU,
  type Job,
  type LibraryStrategy,
  type NodeConfig,
  type Page,
  type RiskFreeCurve,
  type RunView as Run,
  type Saved,
  type Summary,
  type Tab,
  type Template,
  type Choice,
  bestRow,
  cardName,
  changeStrategy,
  countGrid,
  dataIssue,
  datasetSelection,
  strategyDatasets,
  dateWindows,
  editableStrategy,
  exportCsv,
  isStale,
  keyOf,
  jobPayload,
  noTransferOptions,
  distinctCards,
  message,
  errorText,
  periodView,
  rangeIssue,
  rangeText,
} from './model.ts'
import { Empty, IconButton, Loading, Modal, Actions, Segmented, SelectField } from './ui.tsx'
import { GpuPicker, RunTargets, type Picker } from './GpuPicker.tsx'
import { Performance, Plot, type ChartMode, MetricsStrip } from './Chart.tsx'
import { Reports } from './Reports.tsx'
import { PeriodSwitch } from './PeriodSwitch.tsx'
import { Editor, StudioEditor, WorkHeading } from './Workspace.tsx'
import { useStrategyCheck } from './useStrategyCheck.ts'
import { RunMarketStatus } from './MarketSync.tsx'
import { useMarketSync } from './useMarketSync.ts'
import { useDetail } from './useStream.ts'
import { Checkpoint, JobProgress } from './StreamControls.tsx'
import type { Turn } from './assistantChats.ts'
import type { EditorMethods } from './Editor.tsx'
import { getStorage, setStorage } from './storage.ts'

const BacktestGpu = lazy(() => import('./BacktestGpu.tsx').then((m) => ({ default: m.BacktestGpu })))
const GridForm = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.GridForm })))
const NameForm = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.NameForm })))
const OperatorList = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.OperatorList })))
const Settings = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.Settings })))
const Templates = lazy(() => import('./Forms.tsx').then((m) => ({ default: m.Templates })))
const Library = lazy(() => import('./Library.tsx').then((m) => ({ default: m.Library })))
const StrategyPicker = lazy(() => import('./Library.tsx').then((m) => ({ default: m.StrategyPicker })))
const History = lazy(() => import('./Library.tsx').then((m) => ({ default: m.History })))
const DevicePage = lazy(() => import('./Devices.tsx').then((m) => ({ default: m.DevicePage })))
const Assistant = lazy(() => import('./Assistant.tsx').then((m) => ({ default: m.Assistant })))
const ApiSettings = lazy(() => import('./ApiSettings.tsx').then((m) => ({ default: m.ApiSettings })))
const NodeForm = lazy(() => import('./NodeForm.tsx'))
const DatabasePage = lazy(() => import('./Database.tsx'))

const pages = () =>
  [
    ['work', tr('策略工作台'), LayoutDashboard],
    ['library', tr('策略库'), Layers3],
    ['database', tr('数据库'), Database],
    ['history', tr('回测记录'), HistoryIcon],
    ['devices', tr('计算资源'), Gpu],
  ] as const

const systemScheme = matchMedia('(prefers-color-scheme: dark)')
function subscribeToSystemScheme(change: () => void) {
  systemScheme.addEventListener('change', change)
  return () => systemScheme.removeEventListener('change', change)
}

function currentPage(): Page {
  return pages().find(([key]) => location.hash === '#' + key)?.[0] ?? 'work'
}
const draft = (config: Config, runId?: string): Saved => ({
  id: crypto.randomUUID(),
  config: editableStrategy(config),
  runId,
  updated: Date.now(),
})
function initialize(info: Bootstrap) {
  const previous = getStorage<{ list: Saved[]; id: string } | null>('sdv-studio-1', null)
  if (previous?.list?.some((s) => s.id === previous.id)) {
    // A report may have been deleted in a different tab or browser.
    const available = new Set(info.history.map((s) => s.id))
    return {
      ...previous,
      list: previous.list.map((s) => ({
        ...s,
        config: editableStrategy(s.config),
        runId: s.runId && available.has(s.runId) ? s.runId : undefined,
      })),
    }
  }
  // A fresh browser should not adopt an automatically generated research candidate as its draft.
  const latest = info.history.find((item) => !item.mining)
  const item = draft(latest?.config ?? info.defaults, latest?.id)
  return { list: [item], id: item.id }
}

function LanguagePicker({
  language,
  compact = false,
  onFailure,
}: {
  language: Locale
  compact?: boolean
  onFailure?: (message: string) => void
}) {
  return (
    <div className={compact ? 'language-picker compact' : 'language-picker'}>
      {compact && <Languages size={17} aria-hidden="true" />}
      <SelectField
        label={tr('界面语言')}
        className={compact ? 'label-hidden' : ''}
        value={language}
        options={languages.map(({ value, label }) => ({ value, label, lang: value }))}
        onValueChange={(next) => {
          if (!setLanguage(next)) onFailure?.(tr('语言设置仅对当前页面生效'))
        }}
      />
    </div>
  )
}

export default function App() {
  const language = useSyncExternalStore(subscribeLanguage, getLocale)
  useLayoutEffect(() => {
    document.documentElement.lang = language
  }, [language])
  const [info, setInfo] = useState<Bootstrap | null>(null),
    [error, setError] = useState('')
  const load = useCallback(async () => {
    setError('')
    try {
      setInfo(await api<Bootstrap>('bootstrap'))
    } catch (e) {
      setError(errorText(e))
    }
  }, [])
  useEffect(() => {
    void load()
  }, [load])
  useLayoutEffect(() => {
    if (!info) document.title = tr('策略工作台') + ' · Sandevistan'
  }, [info, language])
  if (!info)
    return (
      <div className="start-page">
        <img src="/mark.svg" alt="" width={46} height={46} />
        <h1>Sandevistan</h1>
        {error && <LanguagePicker language={language} />}
        {error ? (
          <Empty
            title={tr('本机服务连接失败')}
            detail={tr(
              '{0}。可在项目根目录运行 ./studio/start.sh。',
              serviceText(error).replace(/[。.]$/, ''),
            )}
            icon={CircleAlert}
          >
            <button className="button" type="button" onClick={load}>
              <RefreshCw size={15} />
              {tr('重试')}
            </button>
          </Empty>
        ) : (
          <Loading label={tr('正在打开策略工作台')} />
        )}
      </div>
    )
  return <Studio initial={info} language={language} />
}

function Studio({ initial, language }: { initial: Bootstrap; language: Locale }) {
  const [info, setInfo] = useState(initial)
  const [page, navigate] = useState(currentPage)
  const [store, save] = useState(() => initialize(initial))
  const [stored, setStored] = useState(true)
  const active = store.list.find((s) => s.id === store.id)!
  const draftConfig = active.config
  const [undo, setUndo] = useState<Config | null>(null)
  const [modal, open] = useState<DialogName | null>(null)
  const [axisIndex, focusAxis] = useState(0)
  const [node, editNode] = useState<NodeConfig | undefined>()
  const [probes, setProbes] = useState<Record<string, GPU[]>>({})
  const [hardware, local] = useState<Devices | null>(null),
    [refreshing, refresh] = useState(false)
  // Only an uninitialized selection may default to the first available local GPU.
  // An empty list is deliberate. Never restore SSH targets from storage.
  const [pool, setPool] = useState<string[] | null>(() => {
    const saved = getStorage<unknown>('sdv-local-pool', null)
    if (Array.isArray(saved))
      return [...new Set(saved.filter((k) => typeof k === 'string' && k.startsWith('local:')))]
    const legacy = getStorage<unknown>('sdv-local-card', null)
    return typeof legacy === 'string' && legacy.startsWith('local:') ? [legacy] : null
  })
  useEffect(() => {
    if (pool !== null)
      setStorage(
        'sdv-local-pool',
        pool.filter((k) => k.startsWith('local:')),
      )
  }, [pool])
  const [job, setJob] = useState<Job | null>(initial.job)
  const [starting, setStarting] = useState(false)
  const [transferOptions, setTransferOptions] = useState(noTransferOptions)
  const [snapshot, setRun] = useState<Run | null>(null)
  const [pending] = useState(() => getStorage<{ job: string; strategy: string } | null>('sdv-job', null))
  const owner = useRef(pending)
  const [resumeId, setResumeId] = useState<string>()
  const live =
    job?.stream && (active.runId === job.id || !owner.current || owner.current.strategy === store.id)
      ? job
      : null
  const reportId = live && live.done > 0 ? live.id : active.runId
  const chartJob =
    job && (!reportId || reportId === job.id || owner.current?.strategy === store.id) ? job : null
  const openWindows = live?.counts?.filter((n) => n > 0).length ?? 0
  const report =
    snapshot?.id !== reportId
      ? null
      : live && snapshot?.id === live.id
        ? { ...snapshot, counts: live.counts ?? snapshot.counts, done: live.done, state: 'running' as const }
        : snapshot
  const [rangeIndex, setRangeIndex] = useState(0)
  const run = report && periodView(report, rangeIndex)
  const [rowId, setRowId] = useState(0)
  const chosen = useRef(false)
  const selectRow = (id: number) => {
    chosen.current = true
    setRowId(id)
  }
  const selectRange = (index: number) => {
    chosen.current = true
    setRangeIndex(index)
  }
  const [tab, setTab] = useState<Tab>('grid')
  const [mode, setMode] = useState<ChartMode>('gain')
  const dataset =
    info.datasets.find((d) => d.id === draftConfig.dataset) ??
    info.draftDatasets?.find((d) => d.id === draftConfig.dataset)
  const check = useStrategyCheck(draftConfig, dataset?.revision)
  const validation = check?.error ?? null
  const checked = check?.result ?? null
  const strategy = checked?.strategy
  const cfg = useMemo(
    () => (strategy ? { ...draftConfig, ...strategy } : draftConfig),
    [draftConfig, strategy],
  )
  const source = strategyDatasets(info, cfg.mode).find((d) => d.id === cfg.dataset)
  const [notice, notify] = useState<{ text: string; bad: boolean; copyId?: string } | null>(null)
  const copied =
    notice?.copyId && page === 'library' ? store.list.find((s) => s.id === notice.copyId) : undefined
  const [apiSettings, showApiSettings] = useState(false)
  // Consent to use an API is scoped to this tab and this exact saved configuration.
  const [apiVersion, selectApi] = useState<string | null>(() => {
    try {
      const saved = sessionStorage.getItem('sdv-chat-api')
      return saved === initial.ai.version && initial.ai.model && !initial.ai.error ? saved : null
    } catch {
      return null
    }
  })
  useEffect(() => {
    try {
      if (apiVersion) sessionStorage.setItem('sdv-chat-api', apiVersion)
      else sessionStorage.removeItem('sdv-chat-api')
    } catch {
      // Without tab storage a reload returns to local mode.
    }
  }, [apiVersion])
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
      toast(tr('主题将仅用于当前页面'))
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
    document.title = pages().find(([p]) => page === p)?.[1] + ' · Sandevistan'
  }, [page, language])
  useEffect(() => {
    if (!notice) return
    const tid = setTimeout(() => notify(null), notice.bad || notice.copyId ? 9000 : 3400)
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
      if (index !== deviceRequest.current) return
      local(reply)
      const first = reply.cards.find((gpu) => gpu.available)
      if (first) setPool((keys) => keys ?? [keyOf({ gpu: first })])
    } catch (e) {
      if (index === deviceRequest.current) local({ cards: [], error: errorText(e), cuda: null })
    } finally {
      if (index === deviceRequest.current) refresh(false)
    }
  }, [])
  useEffect(() => {
    void getCards()
  }, [getCards])
  useEffect(() => {
    // The inventory page samples sensors separately, without changing GPU selection.
    if (page === 'devices' || modal !== 'devices') return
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
  const byKey = new Map(choices.map((c) => [keyOf(c), c]))
  const selected = (pool ?? []).flatMap((key) => byKey.get(key) ?? [])
  const tasks = countGrid(cfg.axes) * dateWindows(cfg).length
  const participating = selected.slice(0, tasks)
  const hasRemote = participating.some((c) => c.node)
  const usePackage = participating.some((c) => c.node && c.gpu.usePackage)
  const syncView = modal === 'run' && hasRemote
  const sync = useMarketSync(
    syncView ? 'run' : page === 'devices' ? 'devices' : null,
    info,
    cfg.dataset,
    participating,
  )
  const runOptions = syncView
    ? {
        ...transferOptions,
        replicas: sync.loading ? undefined : sync.replicas,
      }
    : transferOptions
  const waitingForCopy = syncView && sync.blocked
  const localData = participating.some((c) => !c.node || c.gpu.usePackage)
  const staleCards = pool !== null && pool.length !== selected.length
  const picker: Picker = {
    choices,
    selected,
    tasks,
    replace(cards) {
      setPool(distinctCards(cards).map(keyOf))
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
        item.id !== id ? item : { ...item, config: changeStrategy(item.config, data), updated: Date.now() },
      ),
    }))
  }
  const apply = (data: Partial<Config>) => {
    update(data, true)
    close()
  }
  const selectDataset = (item: Dataset, periods: 'keep' | 'all') => {
    if (cfg.dataset === item.id && cfg.topK <= item.count && !rangeIssue(cfg, item)) return
    const selection = datasetSelection(item, cfg.topK)
    if (periods === 'keep' && !rangeIssue(cfg, item)) {
      update({ dataset: item.id, topK: selection.topK }, true)
    } else {
      update(selection, true)
      toast(tr('已选用{0}，回测区间已切换为全部交易日', datasetName(item)))
    }
  }
  const create = (config: Config, runId?: string) => {
    const item = draft(config, runId)
    save((s) => ({ id: item.id, list: [item, ...s.list] }))
    setUndo(null)
    go('work')
  }
  const fromTemplate = (t: Template, data?: Dataset) =>
    create({
      ...cfg,
      ...(data ? datasetSelection(data, cfg.topK) : {}),
      name: t.name,
      code: t.code,
      axes: t.axes,
      strategyId: undefined,
      runtimePeriods: undefined,
      warmupBars: undefined,
      mode: t.mode ?? info.defaults.mode,
      rebalance: t.mode === 'signals' ? 1 : info.defaults.rebalance,
    })
  const duplicate = (source: Saved) => {
    const names = new Set(store.list.map((item) => strategyName(item.config)))
    const base = tr('{0} · 副本', strategyName(source.config).slice(0, 48))
    let name = base
    for (let n = 2; names.has(name); n++) name = base + ' ' + n
    const item = { ...draft({ ...source.config, name }, source.runId), star: source.star }
    save((s) => ({ ...s, list: [item, ...s.list] }))
    notify({ text: tr('已复制策略“{0}”', name), bad: false, copyId: item.id })
  }
  const pick = (item: Saved) => {
    save((s) => ({ ...s, id: item.id }))
    setUndo(null)
    go('work')
  }
  const openBuiltin = ({ strategyId, name, code, axes, runtimePeriods, warmupBars }: LibraryStrategy) => {
    const existing = store.list.find(
      (item) => item.config.strategyId === strategyId && item.config.name === name,
    )
    if (existing) return pick(existing)
    create({
      ...cfg,
      strategyId,
      name,
      code,
      axes,
      runtimePeriods,
      warmupBars,
      mode: 'long_short',
      rebalance: info.defaults.rebalance,
    })
  }
  const openSummary = (summary: Summary) => {
    const match = store.list.find(
      (s) =>
        s.runId === summary.id &&
        JSON.stringify(s.config) === JSON.stringify(editableStrategy(summary.config)),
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
    setPool((keys) => keys?.filter(keep) ?? null)
    setInfo((i) => ({ ...i, nodes }))
    close()
  }
  const updateHistory = (history: Summary[]) => setInfo((i) => ({ ...i, history }))
  const library = useMemo(
    () => [...info.datasets, ...(info.draftDatasets ?? [])],
    [info.datasets, info.draftDatasets],
  )
  function changeDatasets(next: Dataset[]) {
    setInfo((prev) => ({
      ...prev,
      datasets: next.filter((d) => !d.draft),
      draftDatasets: next.filter((d) => d.draft),
    }))
  }
  function addRiskFreeCurve(curve: RiskFreeCurve) {
    setInfo((prev) => ({
      ...prev,
      riskFreeCurves: [...(prev.riskFreeCurves ?? []).filter((item) => item.id !== curve.id), curve],
    }))
  }
  const datasetReferences = (id: string) => store.list.filter((s) => s.config.dataset === id).length
  const removeSummaries = async (ids: string[]) => {
    const history = await api<Summary[]>('runs/remove', ids.length === 1 ? { id: ids[0] } : { ids })
    const removed = new Set(ids)
    updateHistory(history)
    save((s) => ({
      ...s,
      list: s.list.map((d) => (d.runId && removed.has(d.runId) ? { ...d, runId: undefined } : d)),
    }))
    toast(ids.length === 1 ? tr('已移除回测记录') : tr('已删除 {0} 条回测记录', ids.length))
  }
  useEffect(() => {
    chosen.current = false
    setRun(null)
    setRangeIndex(0)
    setRowId(0)
    setMode('gain')
    setTab('grid')
  }, [reportId, store.id])
  const streaming = live?.id === reportId && !!live
  useEffect(() => {
    const controller = new AbortController()
    if (reportId && (!streaming || openWindows)) {
      api<Run>('runs/' + reportId, undefined, controller.signal, { 'X-Studio-View': 'summary' })
        .then((report) => {
          if (controller.signal.aborted) return
          setRun(report)
          if (!chosen.current) {
            setRowId(report.bestId ?? (report.rows.length ? bestRow(report).id : 0))
            if (report.state !== 'paused' && !streaming && report.extraResults?.length) setTab('ranges')
          }
        })
        .catch((e) => {
          if (!controller.signal.aborted) fail(e)
        })
    }
    return () => controller.abort()
  }, [reportId, store.id, streaming, openWindows, fail])
  const { row, loading: loadingRow, error: rowError, retry: retryRow } = useDetail(run, rangeIndex, rowId)
  const inputIssue =
    usePackage && hardware && !hardware.cards.some((g) => g.available)
      ? tr('自动准备需要本机有可用的 CUDA 显卡来处理行情。')
      : dataIssue(
          cfg,
          source,
          checked,
          hasRemote,
          usePackage,
          localData || !hasRemote,
          participating.every((c) => !c.node || c.gpu.usePackage),
        )
  const disabled = starting
    ? tr('正在提交任务')
    : !hardware
      ? tr('正在检测 GPU')
      : staleCards
        ? tr('已选显卡不可用，请重新选择')
        : !participating.length
          ? choices.length
            ? tr('请选择可用显卡')
            : tr('需要可用的 CUDA 显卡')
          : inputIssue || (validation ?? tr('正在校验策略'))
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
  async function submit(confirmed = false, resume?: string) {
    if (job || starting || (confirmed && waitingForCopy)) return
    if (
      resume &&
      (!report || report.id !== resume || isStale(cfg, report, source) || cfg.name !== report.config.name)
    )
      return
    if (!participating.length || disabled) {
      toast(disabled || tr('请选择可用显卡'), true)
      return
    }
    if ((hasRemote || selected.length > 1) && !confirmed) {
      setResumeId(resume)
      setTransferOptions(noTransferOptions)
      open('run')
      return
    }
    setStarting(true)
    if (!syncView) close()
    try {
      const task = await api<Job>('jobs', {
        ...jobPayload(
          resume && report ? report.config : cfg,
          participating,
          confirmed ? runOptions : undefined,
        ),
        ...(info.streamLimit ? { stream: true, resume } : {}),
      })
      if (syncView) close()
      owner.current = { job: task.id, strategy: store.id }
      setStorage('sdv-job', owner.current)
      setJob(task)
    } catch (e) {
      if (syncView) {
        if (sync.rejectMarket(e)) return
        close()
      }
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
  const pause = async () => {
    if (!job?.stream) return
    try {
      await api<Job>('jobs/pause', { id: job.id })
      setJob((current) => (current?.id === job.id ? { ...current, pausing: true } : current))
    } catch (e) {
      fail(e)
    }
  }
  useEffect(() => {
    if (!job?.id) return
    let stop = false,
      tid: number,
      failures = 0
    const controller = new AbortController()
    const poll = async () => {
      try {
        const started = performance.now()
        const next = await api<Job>('jobs/' + job.id, undefined, controller.signal, {
          'X-Studio-Wait': '1',
        })
        if (stop) return
        failures = 0
        if (next.state === 'running') {
          setJob(next)
          // The server wakes on completion. Keep older servers and immediate
          // responses at the same bounded polling rate.
          tid = window.setTimeout(poll, Math.max(0, 450 - (performance.now() - started)))
          return
        }
        if (next.kind === 'mining') {
          toast(serviceText(next.message), next.state === 'error')
          api<Summary[]>('runs').then(updateHistory).catch(fail)
          setJob(null)
          return
        }
        if (
          next.state === 'done' ||
          next.state === 'paused' ||
          (next.stream && next.state === 'error' && next.done > 0)
        ) {
          const state = owner.current
          if (state && state.job === next.id) {
            save((s) => ({
              ...s,
              list: s.list.map((x) => (x.id === state.strategy ? { ...x, runId: next.id } : x)),
            }))
          }
          if (next.state === 'done') toast(tr('{0} · {1} 次回测已完成', templateName(next.name), next.total))
          else toast(serviceText(next.message), next.state === 'error')
          api<Summary[]>('runs').then(updateHistory).catch(fail)
        } else {
          toast(serviceText(next.message), next.state === 'error')
          if (next.stream) api<Summary[]>('runs').then(updateHistory).catch(fail)
        }
        setJob(null)
        owner.current = null
        setStorage('sdv-job', null)
      } catch (e) {
        if (!stop) {
          if ((job.kind === 'mining' || job.stream) && ++failures <= 3) {
            tid = window.setTimeout(poll, failures * 800)
            return
          }
          setJob(null)
          fail(e)
        }
      }
    }
    void poll()
    return () => {
      stop = true
      controller.abort()
      clearTimeout(tid)
    }
  }, [job?.id, toast, fail])
  function act(t: Turn) {
    const a = t.reply!
    if (a.patch) {
      if (a.new) create({ ...cfg, ...a.patch })
      else apply(a.patch)
      toast(tr('已应用助手建议'))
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
      case 'trades':
        setRowId(t.rowId ?? 0)
        setTab('trades')
        requestAnimationFrame(() => document.querySelector('.reports')?.scrollIntoView({ block: 'nearest' }))
        break
      case 'ic':
        setRowId(t.rowId ?? 0)
        setMode(run?.config.mode === 'signals' ? 'gain' : 'ic')
        setTab(run?.config.mode === 'signals' ? 'trades' : 'ic')
        break
      case 'select':
        setRowId(a.rowId!)
        setMode('gain')
        break
      case 'grid':
        showGrid(0)
        break
      case 'export':
        if (report) exportCsv(report, row, 'grid', rangeIndex)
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
        toast(setStorage('sdv-studio-1', store) ? tr('已保存至本机浏览器') : tr('浏览器存储不可用'), !stored)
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
        {tr('跳到工作区')}
      </a>
      <header className="site-head">
        <div className="shell nav-shell">
          <a href="#work" className="brand" onClick={() => go('work')}>
            <img src="/mark.svg" width={34} height={34} alt="" />
            <span>Sandevistan</span>
          </a>
          <nav aria-label={tr('主导航')} id="navigation" className={mobileMenu ? 'opened' : ''}>
            {pages().map(([key, label, Icon]) => (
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
              {tr('帮助与偏好')}
            </button>
          </nav>
          <div className="nav-actions">
            <button
              type="button"
              className="device-btn"
              onClick={() => open('devices')}
              aria-label={tr('选择计算设备')}
              aria-haspopup="dialog"
            >
              <i className={'dot' + (selected.length && !staleCards ? '' : ' unavailable')} />
              <b className="device-abbr" aria-hidden="true">
                GPU
              </b>
              <span>
                {!hardware
                  ? tr('检测显卡…')
                  : staleCards
                    ? tr('重新选择显卡')
                    : selected.length === 1
                      ? cardName(selected[0].gpu.name)
                      : choices.length
                        ? tr('{0} 张已选', selected.length)
                        : tr('无可用 GPU')}
              </span>
              <ChevronDown size={13} />
            </button>
            <i className="divider" />
            <LanguagePicker compact language={language} onFailure={toast} />
            <IconButton
              label={dark ? tr('切换浅色模式') : tr('切换深色模式')}
              icon={dark ? Sun : Moon}
              onClick={() => switchTheme(dark ? 'light' : 'dark')}
              size={18}
            />
            <IconButton
              label={tr('帮助与偏好')}
              icon={CircleHelp}
              className="help"
              onClick={() => open('help')}
              size={18}
            />
            <button type="button" className="ai-btn" onClick={() => open('ai')}>
              <Sparkles size={17} />
              {tr('AI 助手')}
            </button>
            <IconButton
              label={tr('导航菜单')}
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
        {!stored && page !== 'devices' && (
          <Alert
            className="arc-ui studio-control studio-alert storage-warning"
            tone="danger"
            title={tr('浏览器存储不可用，刷新后修改会丢失。请导出策略 JSON 备份。')}
          />
        )}
        {page === 'work' && (
          <>
            <WorkHeading
              config={cfg}
              info={info}
              open={openDialog}
              selectMarket={(item) => selectDataset(item, 'keep')}
              saved={stored}
              job={job}
              cancel={cancel}
              submit={() => submit()}
              disabled={disabled}
              rangeDays={hasRemote && !localData ? undefined : checked?.rangeDays}
              undo={undo ? () => update({ extraRanges: undefined, ...undo }) : undefined}
            />
            <Checkpoint
              job={job}
              report={report}
              pause={pause}
              resume={() => void submit(false, report?.id)}
              disabled={disabled}
              stale={!!report && (isStale(cfg, report, source) || cfg.name !== report.config.name)}
              restore={() => report && apply({ extraRanges: undefined, ...report.config })}
            />
            {selected.length > 0 && !staleCards && (
              <div className="gpu-work-summary">
                <Gpu size={16} />
                <strong>
                  {job && tr('下次回测 · ')}
                  {participating.length > 1
                    ? tr('智能多卡') + ' · ' + tr('已选 {0} 张', selected.length)
                    : tr('单卡执行')}
                </strong>
                <span>
                  {participating
                    .map(
                      (c) =>
                        (c.node?.name || tr('本机')) + ' · GPU ' + c.gpu.index + ' · ' + cardName(c.gpu.name),
                    )
                    .join('　+　')}
                </span>
                {selected.length > participating.length && (
                  <span>
                    {tr('仅 {0} 份任务，另有 {1} 张待命', tasks, selected.length - participating.length)}
                  </span>
                )}
                <button type="button" className="plain accent end" onClick={() => open('devices')}>
                  {tr('调整显卡')}
                </button>
              </div>
            )}
            {!job && hardware && (staleCards || !selected.length) && (
              <div className="warning">
                <CircleAlert size={16} />
                {staleCards
                  ? tr('部分已选显卡不可用。')
                  : choices.length
                    ? tr('请勾选至少一张可用显卡。')
                    : hardware.error
                      ? serviceText(hardware.error)
                      : tr('当前选择的显卡不可用。')}
                {staleCards && (
                  <button type="button" className="plain" onClick={() => picker.replace(selected)}>
                    {tr('移除失效选择')}
                  </button>
                )}
                <button type="button" className="plain" onClick={() => go('devices')}>
                  {tr('管理计算资源')} <ArrowRight size={14} />
                </button>
              </div>
            )}
            {inputIssue && (
              <div className="warning" role="alert">
                <CircleAlert size={16} />
                {inputIssue}
                {source && cfg.mode === 'top_k' && cfg.topK > source.count ? (
                  <button type="button" className="plain" onClick={() => handle.current?.focus()}>
                    {tr('因子编辑器')} <ArrowRight size={14} />
                  </button>
                ) : (
                  <button type="button" className="plain" onClick={() => open('settings')}>
                    {tr('调整配置')} <ArrowRight size={14} />
                  </button>
                )}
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
                changeRange={selectRange}
                rowId={rowId}
                row={row}
                stale={!!run && isStale(cfg, run, source)}
                mode={mode}
                change={setMode}
                select={selectRow}
                expand={() => open('chart')}
                job={job}
                loading={loadingRow}
                error={rowError}
                retry={retryRow}
                revert={() => run && apply({ extraRanges: undefined, ...run.config })}
              />
            </div>
            <section className="panel reports" aria-label={tr('回测报表')}>
              <Reports
                key={run?.id}
                report={report}
                rangeIndex={rangeIndex}
                changeRange={selectRange}
                rowId={rowId}
                row={row}
                select={selectRow}
                tab={tab}
                setTab={(value) => {
                  chosen.current = true
                  setTab(value)
                }}
                onApply={(r) =>
                  run &&
                  create({
                    ...run.config,
                    name: tr('{0} · 组合 {1}', strategyName(run.config), r.id + 1).slice(0, 60),
                    axes: Object.entries(r.params).map(([name, v]) => ({ name, values: [v] })),
                  })
                }
              />
              {job && job.kind !== 'mining' && <JobProgress job={job} />}
              {(job || reportId) && (
                <Suspense fallback={null}>
                  <BacktestGpu job={chartJob} run={run} reportId={reportId} />
                </Suspense>
              )}
            </section>
          </>
        )}
        <Suspense fallback={<Loading label={tr('正在打开页面')} />}>
          {page === 'library' && (
            <Library
              items={store.list}
              info={info}
              onCurveImported={addRiskFreeCurve}
              edit={(id, config) => update(config, true, id)}
              create={() => open('new')}
              template={() => open('templates')}
              restore={create}
              openBuiltin={openBuiltin}
              update={updateItems}
              copy={duplicate}
            />
          )}
          {page === 'database' && (
            <DatabasePage
              datasets={library}
              current={cfg.dataset}
              references={datasetReferences}
              removed={(datasets) => {
                changeDatasets(datasets)
                toast(tr('已删除本机行情副本'))
              }}
              imported={(item) => changeDatasets([...library.filter((d) => d.id !== item.id), item])}
              onUse={(item) => {
                const entry = info.templates.find((t) => t.mode === 'signals')
                if (item.draft && cfg.mode !== 'signals' && entry) return fromTemplate(entry, item)
                selectDataset(item, 'all')
                go('work')
              }}
            />
          )}
          {page === 'history' && <History items={info.history} open={openSummary} remove={removeSummaries} />}
          {page === 'devices' && (
            <DevicePage
              local={hardware}
              sync={sync}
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
      <Suspense fallback={<Loading label={tr('正在打开对话框')} />}>
        {modal === 'node' && <NodeForm node={node} close={close} saved={refreshNodes} />}
        {modal === 'ai' && (
          <Assistant
            config={cfg}
            info={info}
            tools={{
              job,
              setJob,
              cancel,
              choices,
              cards: hardware?.cards.filter((g) => g.available) ?? [],
              preferred: selected.find((c) => !c.node)?.gpu,
              create,
              report: openSummary,
            }}
            external={apiVersion === info.ai.version}
            chooseModel={(useApi) => selectApi(useApi ? info.ai.version : null)}
            configure={() => showApiSettings(true)}
            run={run}
            rangeIndex={rangeIndex}
            rowId={row?.id}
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
              create(
                changeStrategy(cfg, {
                  ...p,
                  axes: [],
                  code:
                    cfg.mode === 'signals'
                      ? 'a = rolling_mean(close, 5)\nb = rolling_mean(close, 20)\nbuy = cross_up(a, b)\nsell = cross_down(a, b)'
                      : 'score = cs_rank(pct_change(close, 20))\n\nportfolio = long_top_k(score, k=10, rebalance_every=5)',
                }),
              )
            }
            close={close}
          />
        )}
        {modal === 'templates' && (
          <Modal title={tr('策略模板')} close={close} icon={BookOpen}>
            <Suspense fallback={<Loading label={tr('正在打开对话框')} />}>
              <Templates info={info} create={fromTemplate} />
            </Suspense>
          </Modal>
        )}
        {modal === 'grid' && (
          <GridForm config={cfg} info={info} focus={axisIndex} apply={apply} close={close} />
        )}
        {(modal === 'settings' || modal === 'dates') && (
          <Settings
            config={cfg}
            apply={apply}
            datasets={library}
            changeDatasets={changeDatasets}
            curves={info.riskFreeCurves}
            onCurveImported={addRiskFreeCurve}
            references={datasetReferences}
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
        <Modal
          title={tr('因子编辑器 · {0}', strategyName(cfg))}
          style="expanded"
          icon={CodeXml}
          close={close}
        >
          <Suspense fallback={<Loading />}>
            <Editor {...editorProps} full handle={full} />
          </Suspense>
          <div className="actions">
            <span className={validation ? 'error-text' : 'positive'}>
              {validation ?? tr('正在校验')}
              {validation === '' ? tr('语法通过') : ''}
            </span>
            <button type="button" className="button end" onClick={() => showOperators(true)}>
              {tr('算子库')}
            </button>
            <button type="button" className="button primary" onClick={close}>
              {tr('完成')}
            </button>
          </div>
        </Modal>
      )}
      {modal === 'editor' && fullOperators && (
        <Suspense fallback={<Loading label={tr('正在打开算子库')} />}>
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
        <Modal
          title={tr('回测概览 · {0}', strategyName(run.config))}
          style="expanded"
          icon={PanelTop}
          close={close}
        >
          <PeriodSwitch run={run} index={rangeIndex} change={selectRange} />
          <MetricsStrip row={row} />
          <Plot run={run} row={row} mode={mode} change={setMode} />
        </Modal>
      )}
      {modal === 'devices' && (
        <GpuPicker
          picker={picker}
          error={hardware?.error && serviceText(hardware.error)}
          close={close}
          manage={() => go('devices')}
        />
      )}
      {modal === 'pick' && (
        <Suspense fallback={<Loading label={tr('正在打开对话框')} />}>
          <StrategyPicker
            items={store.list}
            builtins={info.worldAlpha ?? []}
            active={store.id}
            pick={pick}
            openBuiltin={openBuiltin}
            create={() => open('new')}
            close={close}
          />
        </Suspense>
      )}
      {modal === 'run' && (
        <Modal title={tr('确认运行回测')} close={close} icon={Play} busy={starting}>
          <div className="modal-body">
            <p>
              {tr(
                '{0} · {1} 组 × {2} 个时段',
                strategyName(cfg),
                countGrid(cfg.axes),
                dateWindows(cfg).length,
              )}
            </p>
            {syncView && <RunMarketStatus control={sync} checking={starting} />}
            <ul>
              {dateWindows(cfg).map((r) => (
                <li key={rangeText(r)}>{rangeText(r)}</li>
              ))}
            </ul>
            <RunTargets
              statusFor={sync.statusFor}
              disabled={starting}
              cards={participating}
              tasks={tasks}
              source={source && datasetLabel(source, strategyDatasets(info, cfg.mode))}
              options={runOptions}
              change={setTransferOptions}
            />
            {selected.length > participating.length && (
              <p>
                {tr(
                  '仅有 {0} 份独立任务。其余 {1} 张显卡待命，不会收到任务或数据。',
                  tasks,
                  selected.length - participating.length,
                )}
              </p>
            )}
            {disabled && !starting && <p className="error-text">{disabled}</p>}
          </div>
          <Actions close={close} busy={starting}>
            <button
              type="button"
              disabled={!!disabled || !!job || waitingForCopy}
              className="button primary"
              onClick={() => submit(true, resumeId)}
            >
              {tr('确认运行')}
            </button>
          </Actions>
        </Modal>
      )}
      {modal === 'help' && (
        <Modal title={tr('帮助与偏好')} icon={BookOpen} close={close}>
          <div className="modal-body instructions">
            <LanguagePicker language={language} onFailure={toast} />
            <h3>{tr('界面主题')}</h3>
            <Segmented
              label={tr('主题')}
              items={[
                ['system', tr('跟随系统')],
                ['light', tr('浅色')],
                ['dark', tr('深色')],
              ]}
              value={theme}
              change={switchTheme}
            />
            <h3>{tr('AI 助手')}</h3>
            <div className="row api-preference">
              <span>{info.ai.model || tr('尚未配置模型服务')}</span>
              <button className="button compact end" type="button" onClick={() => showApiSettings(true)}>
                <Settings2 size={15} />
                {tr('API 设置')}
              </button>
            </div>
            <h3>{tr('编写策略')}</h3>
            <p>
              {tr('使用行情字段、算子和算术运算组合因子。支持多行赋值，使用')} <code>score = ...</code>{' '}
              {tr('输出分数。参数值在网格中填写，未参与输出的参数需移除。')}
            </p>
            <p>
              {tr('条件交易用 buy 和 sell 分别输出买入和卖出条件。可用 &、|、~ 组合条件，比较式需加括号。')}
            </p>
            <p>
              {tr(
                'stop_loss 和 take_profit 按价格涨跌幅填写，max_hold_days 按交易日填写。设为 0 或省略即可关闭。',
              )}
            </p>
            <p>
              <kbd>Ctrl</kbd> + <kbd>Enter</kbd> {tr('运行回测')}　<kbd>Ctrl</kbd> + <kbd>Space</kbd>{' '}
              {tr('代码补全')}
            </p>
            <h3>{tr('读取报告')}</h3>
            <p>
              {tr(
                '在参数网格下方点「设置时段」，可添加自定义日期范围，或按年、按季生成对比时段。每段独立回测，切换时段时保留当前组合。「时段对比」的 CSV 包含全部时段和组合。',
              )}
            </p>
            <p>
              {tr(
                '默认显示夏普比率最高的组合。选择表格行切换曲线，方向键可逐日查看。收益按实际结算日记录，不包含截止日之后的收益。',
              )}
            </p>
            <p>
              {tr(
                '基准是可交易标的的等权收益。模拟组合忽略借券成本、冲击成本与涨跌停约束，停牌时保留原有权重，缺失收益按零处理。输入价格不自动复权。',
              )}
            </p>
            <h3>{tr('本机数据')}</h3>
            <p>
              {tr(
                '草稿保存在此浏览器，报告、行情副本与节点配置在本机服务目录。保存远程节点不会自动连接。所有回测均需兼容的 NVIDIA GPU。',
              )}
            </p>
          </div>
        </Modal>
      )}
      {apiSettings && (
        <Suspense fallback={<Loading label={tr('正在打开 API 设置')} />}>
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
            action={
              copied && (
                <button
                  type="button"
                  className="plain accent"
                  onClick={() => {
                    notify(null)
                    pick(copied)
                  }}
                >
                  {tr('打开工作台')}
                </button>
              )
            }
            duration={0}
            closeLabel={tr('关闭提示')}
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
