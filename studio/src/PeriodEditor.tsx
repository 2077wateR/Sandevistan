import { lazy, Suspense, useId, useRef, useState } from 'react'
import { CalendarDays, Keyboard, Plus, Trash2 } from 'lucide-react'
import {
  type Config,
  type Dataset,
  type DateWindow,
  countGrid,
  maxRanges,
  rangeIssue,
  rangeLabel,
  rangeText,
  splitRange,
} from './model.ts'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { Button } from './prism/shared/arc/free/button/button'
import { IconButton } from './ui.tsx'

const CalendarRange = lazy(() => import('./RangeCalendar.tsx'))

function DateFields({
  index,
  value,
  source,
  change,
}: {
  index: number
  value: DateWindow
  source: Dataset
  change: (window: DateWindow) => void
}) {
  const id = useId()
  return (
    <div className="fields period-fields">
      {(
        [
          ['start', '开始日期'],
          ['end', '结束日期'],
        ] as const
      ).map(([key, name]) => (
        <label className="field" htmlFor={id + key} key={key}>
          {index > 0 && <span className="sr-only">{rangeLabel(index)} </span>}
          {name}
          <Input
            type="date"
            id={id + key}
            name={key + index}
            required
            min={source.start}
            max={source.end}
            value={value[key]}
            onChange={(e) => change({ start: value.start, end: value.end, [key]: e.target.value })}
          />
        </label>
      ))}
    </div>
  )
}

function PeriodRange({
  index,
  value,
  source,
  change,
  remove,
}: {
  index: number
  value: DateWindow
  source: Dataset
  change: (window: DateWindow) => void
  remove?: () => void
}) {
  const [manual, setManual] = useState(false)
  const name = rangeLabel(index)
  const area = useRef<HTMLDivElement>(null)
  const toggle = () => {
    setManual(!manual)
    requestAnimationFrame(() => area.current?.querySelector<HTMLElement>('input, button')?.focus())
  }
  return (
    <div className={index ? 'period-row' : 'period-main'} role="group" aria-label={name} tabIndex={-1}>
      {index > 0 && <span className="period-name">{name}</span>}
      <div ref={area} className="period-value">
        {manual ? (
          <DateFields index={index} source={source} value={value} change={change} />
        ) : (
          <Suspense
            fallback={
              <span className="period-loading" role="status">
                正在加载日历…
              </span>
            }
          >
            <CalendarRange name={name} source={source} value={value} change={change} />
          </Suspense>
        )}
      </div>
      <div className="row period-actions">
        <IconButton
          icon={manual ? CalendarDays : Keyboard}
          size={16}
          label={(manual ? '日历选择' : '手动输入') + name}
          onClick={toggle}
        />
        {remove && <IconButton icon={Trash2} label={'移除' + name} size={15} onClick={remove} />}
      </div>
    </div>
  )
}

function recentRange(source: Dataset, years: number) {
  const { start, end } = source
  if (!years) return { start, end }
  const year = +end.slice(0, 4) - years
  if (year < +start.slice(0, 4)) return { start, end }
  const suffix = end.slice(4) === '-02-29' ? '-02-28' : end.slice(4)
  const from = String(year).padStart(4, '0') + suffix
  return { start: from < start ? start : from, end }
}

export function PeriodEditor({
  config,
  source,
  update,
  warn,
}: {
  config: Config
  source: Dataset
  update: (patch: Partial<Config>) => void
  warn: (text: string) => void
}) {
  const extra = config.extraRanges ?? []
  const total = extra.length + 1
  const grid = countGrid(config.axes)
  const add = useRef<HTMLButtonElement>(null)
  const list = useRef<HTMLDivElement>(null)
  // Form-only keys keep calendar drafts and manual entry modes with the right row after removal.
  const [keys, setKeys] = useState<string[]>(() => extra.map(() => crypto.randomUUID()))
  function setRanges(ranges: DateWindow[], ids: string[]) {
    setKeys(ids)
    update({ extraRanges: ranges.length ? ranges : undefined })
  }
  function append(by?: 'year' | 'quarter') {
    let additions: DateWindow[] = [{ start: '', end: '' }]
    if (by) {
      const issue = rangeIssue({ ...config, extraRanges: undefined }, source)
      if (issue) return warn(issue)
      const used = new Set([config, ...extra].map(rangeText))
      additions = splitRange(config, by).filter((r) => r.start < r.end && !used.has(rangeText(r)))
      if (!additions.length) return warn('主时段内没有新的可添加时段，请调整起止日期。')
    }
    if (total + additions.length > maxRanges)
      return warn('含主时段最多可设置 ' + maxRanges + ' 段，请减少时段或缩短主时段。')
    setRanges([...extra, ...additions], [...keys, ...additions.map(() => crypto.randomUUID())])
    requestAnimationFrame(() => {
      const target = list.current?.children[extra.length]
      if (!(target instanceof HTMLElement)) return
      const focus = target.querySelector<HTMLElement>('.period-value button:enabled') ?? target
      target.scrollIntoView({ block: 'nearest' })
      focus.focus({ preventScroll: true })
    })
  }
  function remove(at: number) {
    setRanges(
      extra.filter((_, i) => i !== at),
      keys.filter((_, i) => i !== at),
    )
    requestAnimationFrame(() => add.current?.focus())
  }
  return (
    <div className="period-editor">
      <fieldset>
        <legend>主时段</legend>
        <PeriodRange index={0} value={config} source={source} change={update} />
        <div className="arc-ui studio-control quick-dates">
          {[1, 2, 3, 0].map((year) => (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="chip"
              key={year}
              onClick={() => update(recentRange(source, year))}
            >
              {year ? '近 ' + year + ' 年' : '全部区间'}
            </Button>
          ))}
        </div>
      </fieldset>
      <section className="extra-periods">
        <div className="arc-ui studio-control period-tools">
          <h2>对比时段</h2>
          <Button type="button" variant="ghost" size="sm" className="chip" onClick={() => append('year')}>
            按年添加
          </Button>
          <Button type="button" variant="ghost" size="sm" className="chip" onClick={() => append('quarter')}>
            按季添加
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            ref={add}
            className="button compact active"
            onClick={() => append()}
          >
            <Plus size={14} />
            添加时段
          </Button>
        </div>
        <p className="subtle">按年或按季从主时段内生成，也可以自选日期。各段独立建仓、计算收益。</p>
        <div ref={list}>
          {extra.map((range, i) => (
            <PeriodRange
              key={keys[i]}
              index={i + 1}
              value={range}
              source={source}
              change={(next) => update({ extraRanges: extra.map((r, j) => (i === j ? next : r)) })}
              remove={() => remove(i)}
            />
          ))}
        </div>
        {extra.length > 0 && (
          <div className="period-summary">
            <span role="status">
              {grid} 组参数 × {total} 个时段，共 {grid * total} 次回测
            </span>
            <button
              type="button"
              className="plain small"
              onClick={() => {
                setRanges([], [])
                add.current?.focus()
              }}
            >
              清空对比时段
            </button>
          </div>
        )}
      </section>
    </div>
  )
}
