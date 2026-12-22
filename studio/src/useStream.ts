import { useEffect, useRef, useState } from 'react'
import { api, message, type Brief, type Row, type RunView } from './model.ts'

export function preview(row: Brief | Row) {
  return 'curves' in row ? row.curves.gain : (row.preview ?? [])
}

// Query changes abort stale reads. Progress changes coalesce behind a slow query instead of
// continually cancelling a global sort when the writer commits faster than the browser reads.
export function useStreamQuery<T>(
  path: string,
  query: object | null,
  revision = 0,
  immutable = false,
  retainKey?: string,
) {
  const key = query ? JSON.stringify(query) : ''
  const [snapshot, setSnapshot] = useState<{
    result?: { key: string; value: T; retainKey?: string }
    failure?: { key: string; message: string }
  }>()
  const refresh = useRef<() => void>(null)
  useEffect(() => {
    if (!key) return
    const controller = new AbortController()
    let resolved = false,
      busy = false,
      pending = false
    const update = async () => {
      if (resolved) return
      if (busy) {
        pending = true
        return
      }
      busy = true
      do {
        pending = false
        try {
          const value = await api<T>(path, JSON.parse(key), controller.signal)
          resolved = immutable
          if (!controller.signal.aborted) setSnapshot({ result: { key, value, retainKey } })
        } catch (e) {
          if (!controller.signal.aborted) {
            setSnapshot((previous) => ({
              result: retainKey === undefined ? undefined : previous?.result,
              failure: { key, message: message(e) },
            }))
          }
        }
      } while (pending && !resolved && !controller.signal.aborted)
      busy = false
    }
    refresh.current = update
    return () => {
      controller.abort()
      refresh.current = null
    }
  }, [key, path, immutable, retainKey])
  useEffect(() => {
    refresh.current?.()
  }, [key, path, revision, immutable, retainKey])
  const result = snapshot?.result
  const error = snapshot?.failure?.key === key ? snapshot.failure.message : undefined
  return {
    data: !error && result?.key === key ? result.value : undefined,
    previousData: retainKey !== undefined && result?.retainKey === retainKey ? result.value : undefined,
    error,
    retry: () => refresh.current?.(),
  }
}

export function useDetail(run: RunView | null, window: number, index: number) {
  const local = run?.rows.find((r) => r.id === index)
  const visible = run?.stream && !!run.counts?.[window] && run.dates.length > 0 && index >= 0
  const { data, error, retry } = useStreamQuery<Row>(
    'runs/row',
    visible ? { id: run.id, window, index } : null,
    run?.counts?.[window],
    true, // Pending sets retry on the next commit. A saved curve never changes.
  )
  const row = run?.stream ? data : local && 'curves' in local ? local : undefined
  // Keep the current plot while the next choice is in flight, but never show it for another period.
  const [previous, setPrevious] = useState<{ runId: string; window: number; row: Row }>()
  const id = run?.id
  useEffect(() => {
    if (id && row) setPrevious({ runId: id, window, row })
    else if (!id) setPrevious(undefined)
  }, [id, window, row])
  return {
    row:
      row ??
      (!error && visible && previous && previous.runId === id && previous.window === window
        ? previous.row
        : undefined),
    loading: !!visible && !row && !error,
    error,
    retry,
  }
}

export function combinationId(run: RunView, params: Record<string, number>) {
  return run.config.axes.reduce(
    (index, axis) => index * axis.values.length + axis.values.indexOf(params[axis.name]),
    0,
  )
}
