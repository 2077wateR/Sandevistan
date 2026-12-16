import { Pause, Play, ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { tr, locale } from './i18n.ts'
import type { Job, RunView } from './model.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { Input } from './prism/shared/dashboardcn/primitives/input'

export function Checkpoint({
  job,
  report,
  pause,
  resume,
  disabled,
  restore,
  stale,
}: {
  job: Job | null
  report: RunView | null
  pause: () => void
  resume: () => void
  disabled: string
  restore: () => void
  stale: boolean
}) {
  const active = job?.stream ? job : null
  const item = active ?? (report?.state === 'paused' ? report : null)
  if (!item) return null
  return (
    <div className="arc-ui studio-control checkpoint">
      <span role="status">
        {active?.pausing ? tr('正在保存当前批次') : active ? tr('回测进行中') : tr('已暂停')}
      </span>
      <strong>
        {tr(
          '已保存 {0} / {1} 次',
          (item.done ?? 0).toLocaleString(locale),
          (item.total ?? 0).toLocaleString(locale),
        )}
      </strong>
      <span className="subtle">{active ? tr('排名随保存进度更新') : tr('继续时只计算剩余组合')}</span>
      <div className="end">
        {active ? (
          <Button type="button" variant="secondary" size="sm" disabled={active.pausing} onClick={pause}>
            <Pause size={14} aria-hidden="true" />
            {tr('暂停回测')}
          </Button>
        ) : stale ? (
          <Button type="button" variant="secondary" size="sm" onClick={restore}>
            {tr('恢复断点配置')}
          </Button>
        ) : (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={!!job || !!disabled}
            title={disabled || undefined}
            onClick={resume}
          >
            <Play size={14} aria-hidden="true" />
            {tr('继续回测')}
          </Button>
        )}
      </div>
    </div>
  )
}

export function JumpToRow({
  index,
  count,
  select,
}: {
  index: number
  count: number
  select: (id: number) => void
}) {
  const [draft, setDraft] = useState(String(index + 1))
  useEffect(() => setDraft(String(index + 1)), [index])
  return (
    <form
      className="arc-ui studio-control row-jump"
      onSubmit={(e) => {
        e.preventDefault()
        select(Number(draft) - 1)
      }}
    >
      <label>
        #{' '}
        <Input
          aria-label={tr('组合编号')}
          type="number"
          min={1}
          max={count}
          step={1}
          required
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
        />
      </label>
      <Button size="sm" variant="secondary" type="submit" aria-label={tr('查看曲线')} title={tr('查看曲线')}>
        <ArrowRight size={15} aria-hidden="true" />
      </Button>
    </form>
  )
}
