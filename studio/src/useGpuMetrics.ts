import { useEffect, useState } from 'react'
import { api, needsPassword, nodePlatform, type GPU, type NodeConfig } from './model.ts'

export type GpuReading = {
  sampledAt: number
  total: number | null
  used: number | null
  utilization: number | null
  temperature: number | null
}
type Snapshot = {
  state: 'starting' | 'live' | 'retry' | 'recheck'
  readings?: Record<string, GpuReading>
}

// One request per host, independent of other nodes and of the selection state.
export function useGpuMetrics(cards: GPU[], node?: NodeConfig) {
  const [sample, setSample] = useState<{ cards: GPU[]; data: Snapshot }>()
  useEffect(() => {
    const uuids = cards.map((g) => g.uuid).filter(Boolean)
    const monitorId = cards[0]?.monitorId
    if (!uuids.length || (node && (!monitorId || needsPassword(node)))) return
    const target = node
      ? {
          id: node.id,
          monitorId,
          confirmHost: node.host,
          confirmPort: node.port,
          confirmPlatform: nodePlatform(node),
        }
      : {}
    let controller: AbortController | undefined
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      const active = new AbortController()
      controller = active
      const timeout = setTimeout(() => active.abort(), 3500)
      const start = performance.now()
      let data: Snapshot
      try {
        data = await api<Snapshot>('devices/metrics', { ...target, uuids }, active.signal)
      } catch {
        data = { state: 'retry' }
      } finally {
        clearTimeout(timeout)
      }
      if (controller !== active) return
      controller = undefined
      setSample({ cards, data })
      if (data.state === 'recheck') return
      const interval = data.state === 'starting' ? 300 : 1000
      timer = setTimeout(read, Math.max(100, interval - (performance.now() - start)))
    }
    function stop() {
      controller?.abort()
      controller = undefined
      clearTimeout(timer)
    }
    function resume() {
      stop()
      setSample(undefined)
      if (document.visibilityState !== 'visible') return
      void read()
    }
    resume()
    document.addEventListener('visibilitychange', resume)
    return () => {
      stop()
      document.removeEventListener('visibilitychange', resume)
    }
  }, [cards, node])
  return sample?.cards === cards ? sample.data : undefined
}
