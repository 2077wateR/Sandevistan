import { useEffect, useState } from 'react'
import { api, errorText, type Check, type Config } from './model.ts'
import { serviceText } from './serviceText.ts'

export function useStrategyCheck(config: Config, revision?: string) {
  const [check, setCheck] = useState<{
    config: Config
    revision?: string
    result: Check | null
    error: string
  } | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    const id = setTimeout(() => {
      api<Check>('validate', { ...config, stream: config.mode !== 'top_10_lots' }, controller.signal)
        .then((result) => {
          if (!controller.signal.aborted) setCheck({ config, revision, result, error: '' })
        })
        .catch((e) => {
          if (!controller.signal.aborted) setCheck({ config, revision, result: null, error: errorText(e) })
        })
    }, 320)
    return () => {
      clearTimeout(id)
      controller.abort()
    }
  }, [config, revision])
  // A new draft must not inherit the previous draft's "ready" state, even for one render.
  return check?.config === config && check.revision === revision
    ? { ...check, error: serviceText(check.error) }
    : null
}
