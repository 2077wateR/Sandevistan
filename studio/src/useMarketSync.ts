import { useEffect, useState } from 'react'
import { api, autoPrepare, message, type Bootstrap, type Choice, type Dataset } from './model.ts'
import { datasetLabel } from './display.ts'
import { listSeparator, tr } from './i18n.ts'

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

// GET reads local receipts only. Only an explicit POST may open an SSH session.
export function useMarketSync(
  view: 'devices' | 'run' | null,
  { nodes, datasets }: Pick<Bootstrap, 'datasets' | 'nodes'>,
  strategyDataset: string,
  cards: Choice[],
) {
  const [selection, selectDataset] = useState<string>()
  const [generation, setGeneration] = useState(0)
  // Choosing a copy to manage must never change the strategy or its run confirmation.
  const strategy = datasets.find((d) => d.id === strategyDataset)
  const selected = datasets.find((d) => d.id === selection) ?? strategy ?? datasets[0]
  const dataset = view === 'run' ? strategyDataset : selected?.id
  const eligible = nodes.filter(autoPrepare)
  const scope =
    view && eligible.length && dataset ? JSON.stringify([view, dataset, eligible, generation]) : ''
  const [snapshot, setSnapshot] = useState<{ scope: string; data?: SyncStatus; error?: string }>()
  useEffect(() => {
    if (!scope || !dataset) {
      setSnapshot(undefined)
      return
    }
    const controller = new AbortController()
    const path = 'market-sync?dataset=' + encodeURIComponent(dataset)
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const data = await api<SyncStatus>(path, undefined, controller.signal)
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
  }, [scope, dataset])
  const ready = scope && snapshot?.scope === scope ? snapshot : undefined
  const data = ready?.data
  const replicas: Record<string, string> = {}
  for (const node of eligible) {
    const copy = data?.copies[node.id]
    if (data?.source && copy?.state === 'ready' && copy.version) replicas[node.id] = copy.version
  }
  const loading = !!scope && !ready
  const requiresReplica = strategyDataset.startsWith('csv-')
  const missing =
    view === 'run' && requiresReplica && !loading
      ? [...new Set(cards.flatMap(({ node }) => (node && !replicas[node.id] ? [node.name] : [])))]
      : []
  const replicaIssue =
    missing.length && strategy
      ? tr(
          '请先在计算资源的「行情预同步」中将「{0}」同步到 {1}。',
          datasetLabel(strategy, datasets),
          missing.join(listSeparator()),
        )
      : ''
  return {
    data,
    datasets,
    selected,
    selectDataset,
    replicas,
    requiresReplica,
    replicaIssue,
    eligible,
    loading,
    error: ready?.error,
    refresh: () => setGeneration((g) => g + 1),
  }
}
