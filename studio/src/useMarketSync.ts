import { useEffect, useMemo, useState } from 'react'
import {
  api,
  autoPrepare,
  availableDatasets,
  message,
  MarketCheckError,
  singleInstrument,
  type MarketIssues,
  type Bootstrap,
  type Choice,
  type Dataset,
} from './model.ts'
import { serviceText } from './serviceText.ts'
import { datasetLabel } from './display.ts'
import { listSeparator, tr } from './i18n.ts'
import { marketDatasetCatalog } from './marketData.ts'

export type SyncAction = 'sync' | 'verify' | 'clear'
export type Replica = {
  state: 'ready' | 'stale' | 'invalid'
  size?: number
  version?: string
  checked?: number
}
export type SyncItem = {
  state: 'waiting' | 'checking' | 'running' | 'done' | 'failed' | 'cancelled'
  done: number
  uploaded: number
  error?: string
}
export type SyncStatus = {
  dataset?: string
  source: (Dataset & { stamp: string; size: number }) | null
  copies: Record<string, Replica>
  error?: string
  task: {
    id: string
    dataset?: string
    running: boolean
    cancelled: boolean
    action: SyncAction
    items: Record<string, SyncItem>
  } | null
}
export type SyncControl = ReturnType<typeof useMarketSync>

function statusLabel(copy?: Replica, item?: SyncItem, action?: SyncAction) {
  switch (item?.state) {
    case 'failed':
      return tr('操作失败')
    case 'cancelled':
      return tr('已取消')
    case 'waiting':
      return tr('等待处理')
    case 'checking':
      return tr('正在连接')
    case 'running':
      return action === 'clear' ? tr('正在清除') : action === 'verify' ? tr('正在校验') : tr('正在同步')
  }
  if (copy?.state === 'invalid') return tr('需重新同步')
  if (copy?.state === 'stale') return tr('需更新')
  if (copy?.state === 'ready') return tr('已同步')
  return tr('未同步')
}

// GET reads local receipts only. Only an explicit POST may open an SSH session.
export function useMarketSync(
  view: 'devices' | 'run' | null,
  { nodes, datasets: registered, draftDatasets }: Pick<Bootstrap, 'datasets' | 'draftDatasets' | 'nodes'>,
  strategyDataset: string,
  cards: Choice[],
) {
  const [selection, selectDataset] = useState<string>()
  const [generation, setGeneration] = useState(0)
  const datasets = useMemo(
    () => marketDatasetCatalog([...registered, ...(draftDatasets ?? []).filter(singleInstrument)]),
    [registered, draftDatasets],
  )
  const current = availableDatasets(datasets)
  // Choosing a copy to manage must never change the strategy or its run confirmation.
  const strategy = datasets.find((d) => d.id === strategyDataset)
  const selected =
    datasets.find((d) => d.id === selection) ??
    current.find((d) => d.id === strategyDataset) ??
    current.find((d) => d.supersedes?.includes(strategyDataset)) ??
    current.find((d) => d.id === 'daily') ??
    current[0]
  const dataset = view === 'run' ? strategyDataset : selected?.id
  const revision = (view === 'run' ? strategy : selected)?.revision
  // Several GPUs may share one replica. Use the probed execution mode, since
  // legacy installations can support both a package and an existing project.
  const remote = [
    ...new Map(
      cards.flatMap(({ node, gpu }) =>
        node ? [[node.id, { node, managed: !!gpu.usePackage }] as const] : [],
      ),
    ).values(),
  ]
  const hasProjects = view === 'run' && cards.length > 1 && remote.some((r) => !r.managed)
  const eligible =
    view === 'run' ? remote.filter((r) => r.managed).map((r) => r.node) : nodes.filter(autoPrepare)
  const scope =
    view && dataset
      ? JSON.stringify([view, dataset, revision, view === 'run' ? remote : eligible, generation])
      : ''
  const [failure, setFailure] = useState<{ scope: string; issues: MarketIssues }>()
  const readCopies = !!scope && eligible.length > 0
  const [snapshot, setSnapshot] = useState<{ scope: string; data?: SyncStatus; error?: string }>()
  useEffect(() => {
    setFailure(undefined)
    if (!readCopies || !dataset) {
      setSnapshot(undefined)
      return
    }
    const controller = new AbortController()
    const path = 'market-sync?dataset=' + encodeURIComponent(dataset)
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const timeout = setTimeout(() => {
          setSnapshot({ scope, error: tr('读取同步记录超时，请重试。') })
          controller.abort()
        }, 15000)
        const data = await api<SyncStatus>(path, undefined, controller.signal).finally(() =>
          clearTimeout(timeout),
        )
        if (controller.signal.aborted) return
        if (
          (data.dataset ?? data.source?.id ?? 'daily') !== dataset ||
          (data.source && data.source.id !== dataset)
        )
          throw Error('本机行情已变化，请刷新后再确认')
        setSnapshot({ scope, data })
        if (data.task?.running) timer = setTimeout(load, 600)
      } catch (e) {
        if (!controller.signal.aborted) setSnapshot({ scope, error: message(e) })
      }
    }
    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [scope, dataset, readCopies])
  const ready = scope && snapshot?.scope === scope ? snapshot : undefined
  const data = ready?.data
  const issues = failure?.scope === scope ? failure.issues : {}
  const replicas: Record<string, string> = {}
  const task = data?.task
  const currentTask = (task?.dataset ?? 'daily') === dataset ? task : null
  for (const node of eligible) {
    const copy = data?.copies?.[node.id]
    // A failed repair can leave its old, still current receipt on disk.
    const last = currentTask?.items[node.id]?.state
    if (last && last !== 'done') continue
    if (
      data?.source &&
      copy?.state === 'ready' &&
      copy.version &&
      /^[0-9a-f]{64}$/.test(copy.version) &&
      issues[node.id] !== 'sync'
    )
      replicas[node.id] = copy.version
  }
  const loading = readCopies && !ready
  const required = view === 'run'
  const syncing = !!(required && currentTask?.running && eligible.some((n) => currentTask.items[n.id]))
  const error = ready?.error || (data?.error && serviceText(data.error))
  const missing = required && !loading && !error && !syncing ? eligible.filter((n) => !replicas[n.id]) : []
  const label = strategy ? datasetLabel(strategy, datasets) : strategyDataset
  const hostLabel = (node: Bootstrap['nodes'][number]) =>
    remote.some(({ node: n }) => n.name === node.name && n.id !== node.id)
      ? node.name + ' (' + node.host + ':' + node.port + ')'
      : node.name
  const names = (reason: MarketIssues[string]) =>
    remote
      .filter(({ node }) => issues[node.id] === reason)
      .map(({ node }) => hostLabel(node))
      .join(listSeparator())
  const projects = names('project')
  const unavailable = names('unavailable')
  const replicaIssue =
    required && !loading && !syncing
      ? [
          error || (readCopies && !data?.source && tr('本机行情已变化，请刷新后再确认')),
          missing.length &&
            data?.source &&
            tr('请先将「{0}」同步到 {1}。', label, missing.map(hostLabel).join(listSeparator())),
          projects && tr('请手动将「{0}」同步到已有项目节点 {1}，然后重试。', label, projects),
          unavailable && tr('无法核验 {0} 的行情，请检查连接和读取权限后重试。', unavailable),
        ]
          .filter(Boolean)
          .join(' ')
      : ''
  function statusFor(id: string) {
    if (loading) return '…'
    if (error) return '—'
    const copy = data?.copies[id]
    const item = currentTask?.items[id]
    // A newer local receipt or a failed operation can invalidate a displayed copy.
    if ((!item || item.state === 'done') && copy?.state === 'ready' && !replicas[id]) return tr('需重新同步')
    return statusLabel(copy, item, currentTask?.action)
  }
  function rejectMarket(e: unknown) {
    if (!(e instanceof MarketCheckError)) return false
    if (Object.values(e.issues).includes('busy')) setGeneration((g) => g + 1)
    else setFailure({ scope, issues: e.issues })
    return true
  }
  return {
    data,
    datasets,
    selected,
    selectDataset,
    replicas,
    statusFor,
    replicaIssue,
    eligible,
    loading,
    error,
    hasProjects,
    missing,
    syncing,
    blocked: loading || syncing || !!replicaIssue,
    rejectMarket,
    refresh: () => setGeneration((g) => g + 1),
  }
}
