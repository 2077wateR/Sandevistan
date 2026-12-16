import { useEffect, useState } from 'react'
import { api, autoPrepare, message, type NodeConfig } from './model.ts'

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
  source: {
    id: string
    stamp: string
    name: string
    start: string
    end: string
    count: number
    days: number
    fields: string[]
    size: number
  } | null
  copies: Record<string, Replica>
  error?: string
  task: {
    id: string
    running: boolean
    cancelled: boolean
    action: SyncAction
    items: Record<string, SyncItem>
  } | null
}
export type SyncControl = ReturnType<typeof useMarketSync>

// GET reads local receipts only. Only an explicit POST may open an SSH session.
export function useMarketSync(view: 'devices' | 'run' | null, nodes: NodeConfig[]) {
  const [generation, setGeneration] = useState(0)
  const eligible = nodes.filter(autoPrepare)
  const scope = view && eligible.length ? JSON.stringify([view, eligible, generation]) : ''
  const [snapshot, setSnapshot] = useState<{ scope: string; data?: SyncStatus; error?: string }>()
  useEffect(() => {
    if (!scope) {
      setSnapshot(undefined)
      return
    }
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const data = await api<SyncStatus>('market-sync', undefined, controller.signal)
        if (controller.signal.aborted) return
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
  }, [scope])
  const ready = scope && snapshot?.scope === scope ? snapshot : undefined
  const data = ready?.data
  const replicas: Record<string, string> = {}
  for (const node of eligible) {
    const copy = data?.copies[node.id]
    if (copy?.state === 'ready' && copy.version) replicas[node.id] = copy.version
  }
  return {
    data,
    replicas,
    eligible,
    loading: !!scope && !ready,
    error: ready?.error,
    refresh: () => setGeneration((g) => g + 1),
  }
}
