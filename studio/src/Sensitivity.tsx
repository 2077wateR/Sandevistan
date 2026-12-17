import { tr } from './i18n.ts'
import { useState, type KeyboardEvent } from 'react'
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
import { Empty, Pages, SelectField } from './ui.tsx'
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

export function Sensitivity({ run, row, select, rangeIndex }: Props) {
  const { axes, mode } = run.config
  const fields = mode === 'signals' ? reportFields(mode) : factorFields
  const [field, changeField] = useState<Field>('sharpe')
  const [[x, y], setAxes] = useState([axes[0]?.name, axes[1]?.name])
  const [focus, focusCell] = useState<number | null>(null)
  const [tile, setTile] = useState<number>()
  const horizontal = axes.find((a) => a.name === x)
  const vertical = axes.find((a) => a.name === y)
  const across = horizontal?.values ?? []
  const down = vertical?.values ?? [0]
  const width = run.paged ? 16 : Math.max(1, across.length, down.length)
  const columns = Math.max(1, Math.ceil(across.length / width))
  const pages = columns * Math.ceil(down.length / width)
  const current =
    tile ??
    Math.floor(Math.max(0, across.indexOf(row.params[x])) / width) +
      columns * Math.floor(Math.max(0, down.indexOf(row.params[y])) / width)
  const left = (current % columns) * width,
    top = Math.floor(current / columns) * width
  const shown = across.slice(left, left + width)
  const levels = down.slice(top, top + width)
  const ids = run.paged
    ? levels.flatMap((b) =>
        shown.map((a) => combinationId(run, { ...row.params, [x]: a, ...(vertical ? { [y]: b } : {}) })),
      )
    : []
  const { data, error, retry } = useStreamQuery<Brief[][]>(
    'runs/selection',
    ids.length ? { id: run.id, ids, window: rangeIndex } : null,
    run.counts?.[rangeIndex],
  )
  if (!axes.length)
    return (
      <Empty
        title={tr('当前策略没有可变参数')}
        detail={tr('在参数网格中增加候选值，重新运行回测后即可比较各个组合。')}
        icon={Grid2x2}
      />
    )
  const fixed = axes.filter((a) => a.name !== x && a.name !== y)
  const slice = run.paged
    ? (data?.[0] ?? [])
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
  const tabStop =
    slice.find((r) => r.id === focus)?.id ?? slice.find((r) => r.id === row.id)?.id ?? slice[0]?.id
  const options = axes.map(({ name }) => ({ value: name, label: name }))
  function fixAxis(name: string, value: number) {
    select(combinationId(run, { ...row.params, [name]: value }))
    setTile(undefined)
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
    const next = e.currentTarget.closest('table')?.tBodies[0].rows[r]?.cells[c + 1]?.querySelector('button')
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
            setTile(undefined)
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
              setTile(undefined)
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
      {error && (
        <p className="warning" role="alert">
          {error}
          <button className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </p>
      )}
      <div className="table-scroll heat-scroll">
        <table
          className="sensitivity"
          role="grid"
          aria-label={tr('{0}参数热图，方向键移动，回车选中组合', reportLabel(field, mode))}
        >
          <thead>
            <tr>
              <th scope="col">
                {vertical && <span>{y} ↓</span>}
                <span>{x} →</span>
              </th>
              {shown.map((v) => (
                <th key={v} scope="col">
                  {v}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {levels.map((level, i) => (
              <tr key={level}>
                <th scope="row">{vertical ? level : reportLabel(field, mode)}</th>
                {shown.map((v, j) => {
                  const cell = lookup.get(position(v, level))
                  if (!cell) return <td key={v}>—</td>
                  const { row: r, value, label } = cell
                  const title = tr(
                    '组合 #{0} · {1} · {2} {3}',
                    idLabel(r.id),
                    paramsText(r.params),
                    reportLabel(field, mode),
                    label,
                  )
                  return (
                    <td key={r.id}>
                      <button
                        type="button"
                        title={title}
                        aria-label={title}
                        aria-pressed={row.id === r.id}
                        tabIndex={tabStop === r.id ? 0 : -1}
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
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pages > 1 && (
        <Pages
          count={pages}
          index={current}
          change={setTile}
          size={1}
          summary={tr('热图分区 {0} / {1}', current + 1, pages)}
        />
      )}
      <p className="table-note heat-note">
        <span data-sign="positive">{tr('正值')}</span>
        <span data-sign="negative">{tr('负值')}</span>
        <span data-sign="zero">{tr('零值')}</span>
        <span>{tr('颜色越浓，绝对值越大。横线表示缺失。点选组合查看曲线，导出包含全部组合。')}</span>
      </p>
    </>
  )
}
