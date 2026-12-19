import { Pause, Play, ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { tr, locale } from './i18n.ts'
import { deviceSpeed, policyName, type Job, type RunView } from './model.ts'
import { templateName } from './display.ts'
import { serviceText } from './serviceText.ts'
import { Progress } from './prism/shared/arc/free/progress/progress'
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

export function JobProgress({ job }: { job: Job }) {
  // Guided dispatch has no fixed per-device target. The bar shows the card's share of the job.
  const guided = job.scheduling?.dispatch === 'guided'
  return (
    <>
      <div className="jobprogress">
        <progress
          aria-label={job.kind === 'mining' ? tr('研究进度') : tr('回测进度')}
          value={job.done}
          max={job.total}
        />
        <span>
          {job.scheduling?.live && job.scheduling.mode && !job.pausing
            ? policyName(job.scheduling.mode) +
              ' · ' +
              tr('已测速 {0}/{1} 张', job.scheduling.measured, job.scheduling.selected)
            : templateName(job.name) + ' · ' + serviceText(job.message)}
        </span>
      </div>
      {job.devices && job.devices.length > 1 && (
        <ul className="gpu-progress arc-ui studio-control" aria-label={tr('各显卡进度')}>
          {job.devices.map((d, i) => (
            <li key={i}>
              <Progress
                label={(d.node || tr('本机')) + ' · GPU ' + d.ordinal}
                value={d.done}
                max={guided ? job.total : d.total}
                showValue={!guided}
              />
              <small>
                {guided ? (
                  <>
                    {tr('已完成 {0} 次', d.done)}
                    {d.phase ? (
                      <> · {deviceSpeed(d)}</>
                    ) : (
                      d.message !== '已完成' && <> · {serviceText(d.message)}</>
                    )}
                  </>
                ) : (
                  tr('{0} / {1} 次 · {2}', d.done, d.total, serviceText(d.message))
                )}
              </small>
            </li>
          ))}
        </ul>
      )}
    </>
  )
}
