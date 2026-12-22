import { tr } from './i18n.ts'
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react'
import { Grid2x2 } from 'lucide-react'
import {
  idLabel,
  metric,
  reportLabel,
  reportFields,
  paramsText,
  tone,
  type Field,
  type Metric,
  type Row,
  type Brief,
  type RunView as Run,
} from './model.ts'
import { Empty, SelectField } from './ui.tsx'
import { ScrollArea } from './prism/shared/arc/free/scroll-area/scroll-area'
import { combinationId, useStreamQuery } from './useStream.ts'

const factorFields: Field[] = [
  'sharpe',
  'total',
  'annual_return',
  'max_drawdown',
  'win_rate',
  'ic_mean',
  'rank_ic_mean',
  'icir',
  'calmar',
]
type Props = { run: Run; row: Row; select: (id: number) => void; rangeIndex: number }

function heatMetric(field: Field, raw: Metric) {
  if (raw == null || !Number.isFinite(raw)) return { value: null, label: '—' }
  // Reports store drawdown as a magnitude. The table and its scale both show the signed loss.
  const value = field === 'max_drawdown' ? -raw : raw
  const label = metric(field, raw)
  return { value, label: value > 0 && !label.startsWith('+') ? '+' + label : label }
}

function heatColor(value: Metric, low: number, high: number) {
  if (value == null) return 'var(--surface)'
  if (value === 0) return 'var(--subtle)'
  const nearest = Math.max(0, low, -high)
  const farthest = Math.max(high, -low)
  const strength = farthest === nearest ? 0.5 : (Math.abs(value) - nearest) / (farthest - nearest)
  const color = value > 0 ? 'var(--cyan)' : 'var(--red)'
  return `color-mix(in srgb, ${color} ${Math.round(9 + strength * 27)}%, var(--surface))`
}

const columnWidth = 112
const rowHeight = 68
const labelWidth = 108
const headerHeight = 41
const chunk = 4

function windowStart(pixels: number, size: number) {
  return Math.max(0, Math.floor(pixels / (size * chunk)) * chunk - 1)
}

export function Sensitivity({ run, row, select, rangeIndex }: Props) {
  const { axes, mode } = run.config
  const fields = mode === 'signals' ? reportFields(mode) : factorFields
  const [field, changeField] = useState<Field>('sharpe')
  const [[x, y], setAxes] = useState([axes[0]?.name, axes[1]?.name])
  const [focus, focusCell] = useState<number | null>(null)
  const [start, setStart] = useState({ left: 0, top: 0 })
  const viewport = useRef<HTMLDivElement>(null)
  const horizontal = axes.find((a) => a.name === x)
  const vertical = axes.find((a) => a.name === y)
  const across = horizontal?.values ?? []
  const down = vertical?.values ?? [0]
  const paged = !!run.paged
  const left = paged ? Math.min(start.left, Math.max(0, across.length - 1)) : 0
  const top = paged ? Math.min(start.top, down.length - 1) : 0
  // Cover the 1800×520 viewport and the scroll distance between window updates.
  const shown = paged ? across.slice(left, left + 22) : across
  const levels = paged ? down.slice(top, top + 14) : down
  const afterRight = across.length - left - shown.length
  const afterBottom = down.length - top - levels.length
  const renderedColumns = 1 + Number(left > 0) + shown.length + Number(afterRight > 0)

  function trackScroll(el: HTMLDivElement) {
    const left = windowStart(el.scrollLeft, columnWidth)
    const top = windowStart(el.scrollTop, rowHeight)
    setStart((previous) => (previous.left === left && previous.top === top ? previous : { left, top }))
  }

  const selectedColumn = across.indexOf(row.params[x])
  const selectedRow = vertical ? down.indexOf(row.params[y]) : 0
  useLayoutEffect(() => {
    const el = viewport.current
    if (!paged || !el) return
    function reveal(index: number, size: number, offset: number, visible: number) {
      if (index < 0) return offset
      const first = index * size
      return first < offset ? first : Math.max(offset, first + size - visible)
    }
    el.scrollLeft = reveal(selectedColumn, columnWidth, el.scrollLeft, el.clientWidth - labelWidth - 12)
    el.scrollTop = reveal(selectedRow, rowHeight, el.scrollTop, el.clientHeight - headerHeight - 12)
    trackScroll(el)
  }, [paged, x, y, selectedColumn, selectedRow])
  const fixed = axes.filter((a) => a.name !== x && a.name !== y)
  const scope = JSON.stringify([run.id, rangeIndex, x, y, fixed.map(({ name }) => row.params[name])])
  const ids = paged
    ? levels.flatMap((b) =>
        shown.map((a) => combinationId(run, { ...row.params, [x]: a, ...(vertical ? { [y]: b } : {}) })),
      )
    : []
  const queryKey = JSON.stringify({ scope, ids })
  const [requestKey, setRequestKey] = useState(queryKey)
  useEffect(() => {
    if (!paged || queryKey === requestKey) return
    const timer = window.setTimeout(() => setRequestKey(queryKey), 70)
    return () => window.clearTimeout(timer)
  }, [paged, queryKey, requestKey])
  const requested: { scope: string; ids: number[] } = JSON.parse(requestKey)
  const { data, previousData, error, retry } = useStreamQuery<Brief[][]>(
    'runs/selection',
    paged && requested.scope === scope && requested.ids.length
      ? { id: run.id, ids: requested.ids, window: rangeIndex }
      : null,
    run.counts?.[rangeIndex],
    false,
    paged ? scope : undefined,
  )
  if (!axes.length)
    return (
      <Empty
        title={tr('当前策略没有可变参数')}
        detail={tr('在参数网格中增加候选值，重新运行回测后即可比较各个组合。')}
        icon={Grid2x2}
      />
    )
  const showing = new Set(shown)
  const showingLevels = new Set(levels)
  const loading = paged && (queryKey !== requestKey || (!data && !error))
  const slice = paged
    ? (data?.[0] ?? previousData?.[0] ?? [])
    : run.rows.filter((r) => fixed.every(({ name }) => r.params[name] === row.params[name]))
  const position = (a: number, b: number) => a + ',' + b
  const cells = slice.map((r) => ({ row: r, ...heatMetric(field, r.metrics[field]) }))
  const lookup = new Map(
    cells.map((cell) => {
      const { params } = cell.row
      return [position(params[x], vertical ? params[y] : 0), cell]
    }),
  )
  const values = cells.map((cell) => cell.value).filter((v): v is number => v !== null)
  const low = Math.min(...values)
  const high = Math.max(...values)
  const fill = (v: Metric) => heatColor(v, low, high)
  const zeroAt = low < 0 && high > 0 ? `${(-low / (high - low)) * 100}%` : null
  const zeroStop = zeroAt ? `, ${fill(0)} ${zeroAt}` : ''
  const inWindow = paged
    ? slice.filter((r) => showing.has(r.params[x]) && showingLevels.has(vertical ? r.params[y] : 0))
    : slice
  const tabStop =
    inWindow.find((r) => r.id === focus)?.id ?? inWindow.find((r) => r.id === row.id)?.id ?? inWindow[0]?.id
  const options = axes.map(({ name }) => ({ value: name, label: name }))
  function fixAxis(name: string, value: number) {
    select(combinationId(run, { ...row.params, [name]: value }))
    focusCell(null)
  }
  function move(e: KeyboardEvent<HTMLButtonElement>, i: number, j: number) {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
    const to: Record<string, [number, number]> = {
      ArrowRight: [i, j + 1],
      ArrowLeft: [i, j - 1],
      ArrowUp: [i - 1, j],
      ArrowDown: [i + 1, j],
      Home: [i, 0],
      End: [i, shown.length - 1],
    }
    if (!Object.hasOwn(to, e.key)) return
    const [r, c] = to[e.key]
    const next = e.currentTarget
      .closest('table')
      ?.querySelector<HTMLButtonElement>(`tr[data-heat-row="${r}"] button[data-heat-column="${c}"]`)
    if (!next || c < 0) return
    e.preventDefault()
    next.focus({ preventScroll: true })
    next.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
  return (
    <>
      <div className="filters heat-controls">
        <SelectField
          className="inline-select"
          label={tr('指标')}
          value={field}
          onValueChange={(v) => changeField(v as Field)}
          options={fields.map((f) => ({ value: f, label: reportLabel(f, mode) }))}
        />
        <SelectField
          className="inline-select"
          label={tr('横轴')}
          value={x}
          options={options}
          onValueChange={(next) => {
            setAxes([next, next === y ? x : y])
            focusCell(null)
          }}
        />
        {vertical && (
          <SelectField
            className="inline-select"
            label={tr('纵轴')}
            value={y}
            options={options}
            onValueChange={(next) => {
              setAxes([next === x ? y : x, next])
              focusCell(null)
            }}
          />
        )}
        {fixed.map((a) => (
          <SelectField
            key={a.name}
            className="inline-select"
            label={tr('固定 {0}', a.name)}
            value={String(row.params[a.name])}
            options={a.values.map((v) => ({ value: String(v), label: String(v) }))}
            onValueChange={(next) => fixAxis(a.name, +next)}
          />
        ))}
        {high > low && (
          <div className="heat-key" role="group" aria-label={tr('{0}色标', reportLabel(field, mode))}>
            <span>{cells.find((cell) => cell.value === low)?.label}</span>
            <i
              aria-hidden="true"
              style={{ background: `linear-gradient(90deg, ${fill(low)}${zeroStop}, ${fill(high)})` }}
            >
              {zeroAt && <b style={{ left: zeroAt }} />}
            </i>
            <span>{cells.find((cell) => cell.value === high)?.label}</span>
          </div>
        )}
      </div>
      {error && queryKey === requestKey && (
        <p className="warning" role="alert">
          {error}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </p>
      )}
      <ScrollArea
        className="arc-ui studio-control heat-window"
        viewportClassName="table-scroll heat-scroll"
        viewportRef={viewport}
        label={tr('参数热图')}
        orientation="both"
        scrollbars="always"
        fade={0}
        maxHeight={520}
        onScroll={(event) => {
          if (paged) trackScroll(event.currentTarget)
        }}
      >
        <table
          className="sensitivity"
          role="grid"
          data-virtual={paged || undefined}
          aria-rowcount={down.length + 1}
          aria-colcount={across.length + 1}
          style={
            paged
              ? ({
                  width: labelWidth + across.length * columnWidth,
                  '--heat-row-height': `${rowHeight}px`,
                } as CSSProperties)
              : undefined
          }
          aria-busy={loading}
          aria-label={tr('{0}参数热图，方向键移动，回车选中组合', reportLabel(field, mode))}
        >
          {paged && (
            <colgroup>
              <col style={{ width: labelWidth }} />
              {left > 0 && <col style={{ width: left * columnWidth }} />}
              <col span={shown.length} style={{ width: columnWidth }} />
              {afterRight > 0 && <col style={{ width: afterRight * columnWidth }} />}
            </colgroup>
          )}
          <thead>
            <tr>
              <th scope="col">
                {vertical && <span>{y} ↓</span>}
                <span>{x} →</span>
              </th>
              {left > 0 && <th aria-hidden="true" className="heat-spacer" />}
              {shown.map((v, j) => (
                <th key={v} scope="col" aria-colindex={j + left + 2}>
                  {v}
                </th>
              ))}
              {afterRight > 0 && <th aria-hidden="true" className="heat-spacer" />}
            </tr>
          </thead>
          <tbody>
            {top > 0 && (
              <tr aria-hidden="true">
                <td className="heat-spacer" colSpan={renderedColumns} style={{ height: top * rowHeight }} />
              </tr>
            )}
            {levels.map((level, i) => (
              <tr key={level} data-heat-row={i} aria-rowindex={i + top + 2}>
                <th scope="row">{vertical ? level : reportLabel(field, mode)}</th>
                {left > 0 && <td aria-hidden="true" className="heat-spacer" />}
                {shown.map((v, j) => {
                  const cell = lookup.get(position(v, level))
                  if (!cell)
                    return (
                      <td key={v} aria-colindex={j + left + 2}>
                        —
                      </td>
                    )
                  const { row: r, value, label } = cell
                  const title = tr(
                    '组合 #{0} · {1} · {2} {3}',
                    idLabel(r.id),
                    paramsText(r.params),
                    reportLabel(field, mode),
                    label,
                  )
                  return (
                    <td key={r.id} aria-colindex={j + left + 2}>
                      <button
                        type="button"
                        title={title}
                        aria-label={title}
                        aria-pressed={row.id === r.id}
                        tabIndex={tabStop === r.id ? 0 : -1}
                        data-heat-column={j}
                        onFocus={() => focusCell(r.id)}
                        onKeyDown={(e) => move(e, i, j)}
                        onClick={() => select(r.id)}
                        data-sign={value == null ? 'missing' : tone(value) || 'zero'}
                        style={{ backgroundColor: fill(value) }}
                      >
                        <small>#{idLabel(r.id)}</small>
                        {label}
                      </button>
                    </td>
                  )
                })}
                {afterRight > 0 && <td aria-hidden="true" className="heat-spacer" />}
              </tr>
            ))}
            {afterBottom > 0 && (
              <tr aria-hidden="true">
                <td
                  className="heat-spacer"
                  colSpan={renderedColumns}
                  style={{ height: afterBottom * rowHeight }}
                />
              </tr>
            )}
          </tbody>
        </table>
      </ScrollArea>
      <p className="table-note heat-note">
        <span data-sign="positive">{tr('正值')}</span>
        <span data-sign="negative">{tr('负值')}</span>
        <span data-sign="zero">{tr('零值')}</span>
        <span>{tr('颜色越浓，绝对值越大。横线表示缺失。点选组合查看曲线，导出包含全部组合。')}</span>
      </p>
    </>
  )
}
