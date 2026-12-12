import { Button } from './prism/shared/arc/free/button/button'
import { NumberField } from './prism/shared/arc/free/number-field/number-field'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { useMemo, useRef, useState, type FormEvent } from 'react'
import {
  BookOpen,
  Braces,
  CalendarDays,
  Check,
  ChevronRight,
  Database,
  FileUp,
  Grid2x2,
  Layers3,
  Plus,
  Search,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react'
import {
  type Axis,
  type Bootstrap,
  type Config,
  type Dataset,
  type Template,
  api,
  countGrid,
  datasetSelection,
  parseValues,
  message,
  rangeValues,
  rangeIssue,
  download,
} from './model.ts'
import { PeriodEditor } from './PeriodEditor.tsx'
import { Modal, IconButton, Actions, Segmented, Empty, SelectField } from './ui.tsx'

type Close = { close: () => void }
type Change = Close & { config: Config; apply: (changes: Partial<Config>) => void }

export function NameForm({ apply, close, config, create = false }: Change & { create?: boolean }) {
  const [value, setValue] = useState(create ? '' : config.name)
  return (
    <Modal title={create ? '新建策略' : '重命名策略'} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (value.trim()) apply({ name: value.trim() })
        }}
      >
        <div className="modal-body">
          <label className="field">
            策略名称
            <Input
              required
              value={value}
              maxLength={60}
              placeholder="例如，双均线动量"
              data-focus
              onFocus={(e) => e.currentTarget.select()}
              onChange={(e) => setValue(e.target.value)}
            />
          </label>
          {create && <p className="subtle">新策略会保留当前回测配置，并从一个可编辑的基础因子开始。</p>}
        </div>
        <Actions close={close}>
          <Button
            variant="primary"
            type="submit"
            disabled={!value.trim()}
            className="arc-ui studio-control button primary"
          >
            {create ? '创建策略' : '保存'}
          </Button>
        </Actions>
      </form>
    </Modal>
  )
}

type AxisEdit = {
  id: string
  name: string
  text: string
  kind: 'list' | 'range'
  from: string
  to: string
  step: string
}
const axisEdit = (a: Axis): AxisEdit => ({
  name: a.name,
  id: crypto.randomUUID(),
  text: a.values.join(', '),
  kind: 'list',
  from: String(a.values[0] ?? 1),
  to: String(a.values.at(-1) ?? 10),
  step: String(a.values.length > 1 ? Number((a.values[1] - a.values[0]).toPrecision(12)) : 1),
})

function axesPreview(list: AxisEdit[], info: Bootstrap) {
  let axes: Axis[] = []
  try {
    for (const e of list) {
      const name = e.name.trim()
      if (!/^[a-zA-Z][a-zA-Z0-9_]{0,31}$/.test(name))
        throw Error('参数名需以字母开头，只支持英文、数字和下划线，最多 32 个字符')
      if (
        axes.some((a) => a.name === name) ||
        [...info.fields, ...Object.keys(info.functions), 'score', 'factor'].includes(name)
      )
        throw Error('参数 ' + name + ' 重复或与已有字段冲突')
      axes.push({ name, values: e.kind === 'list' ? parseValues(e.text) : rangeValues(e.from, e.to, e.step) })
    }
    const n = countGrid(axes)
    if (n > info.limit) throw Error('共 ' + n.toLocaleString() + ' 组，超过上限 ' + info.limit + ' 组')
    return { axes, n, error: '' }
  } catch (e) {
    return { axes, n: 0, error: message(e) }
  }
}
export function GridForm({ config, apply, close, info, focus }: Change & { info: Bootstrap; focus: number }) {
  const [list, setList] = useState(() => config.axes.map(axisEdit))
  const [tried, setTried] = useState(false)
  const preview = useMemo(() => axesPreview(list, info), [list, info])
  const update = (i: number, p: Partial<AxisEdit>) =>
    setList(list.map((a, j) => (j === i ? { ...a, ...p } : a)))
  return (
    <Modal title="参数网格" icon={Grid2x2} close={close} style="wide">
      <form
        onSubmit={(e) => {
          e.preventDefault()
          setTried(true)
          if (!preview.error) apply({ axes: preview.axes })
        }}
      >
        <div className="modal-body grid-form">
          <p className="subtle">
            在代码中直接使用参数名。各参数取值自由组合，最多 {info.limit} 组。周期使用 1 至 504 的整数。
          </p>
          {list.map((a, i) => (
            <fieldset className="axis-edit" key={a.id}>
              <legend className="sr-only">参数 {i + 1}</legend>
              <div className="axis-top">
                <label className="field inline">
                  参数名
                  <Input
                    required
                    aria-label={'参数名 ' + (i + 1)}
                    value={a.name}
                    placeholder="window"
                    onChange={(e) => update(i, { name: e.target.value })}
                  />
                </label>
                <Segmented
                  value={a.kind}
                  change={(kind) => update(i, { kind })}
                  label={'参数 ' + (i + 1) + ' 取值方式'}
                  items={[
                    ['list', '枚举'],
                    ['range', '范围'],
                  ]}
                />
                <IconButton
                  icon={Trash2}
                  label={'删除参数 ' + a.name}
                  className="danger-text"
                  onClick={() => setList(list.filter((_, j) => i !== j))}
                />
              </div>
              {a.kind === 'list' ? (
                <label className="field inline">
                  候选值
                  <Input
                    data-focus={focus === i || undefined}
                    aria-label={a.name + ' 候选值'}
                    required
                    value={a.text}
                    placeholder="3, 5, 10"
                    onChange={(e) => update(i, { text: e.target.value })}
                  />
                </label>
              ) : (
                <div className="fields three">
                  {(
                    [
                      ['from', '起始值'],
                      ['to', '结束值'],
                      ['step', '步长'],
                    ] as const
                  ).map(([k, l]) => (
                    <label key={k} className="field">
                      {l}
                      <Input
                        required
                        type="number"
                        step="any"
                        value={a[k]}
                        onChange={(e) => update(i, { [k]: e.target.value })}
                      />
                    </label>
                  ))}
                </div>
              )}
              {a.kind === 'range' && preview.axes[i] && (
                <p className="subtle">
                  取值　{preview.axes[i].values.slice(0, 10).join('、')}
                  {preview.axes[i].values.length > 10 ? '…' : ''}
                </p>
              )}
            </fieldset>
          ))}
          {!list.length && <p className="subtle">当前按固定参数计算一次。</p>}
          <button
            type="button"
            className="button dashed"
            disabled={list.length >= 8}
            onClick={() => {
              setList([...list, axisEdit({ name: '', values: [] })])
            }}
          >
            <Plus size={16} />
            添加参数
          </button>
          {tried && preview.error && (
            <p role="alert" className="error-text">
              {preview.error}
            </p>
          )}
        </div>
        <div className="actions">
          <span className="combo-label">
            {preview.error
              ? '请检查取值'
              : (preview.axes.length > 1
                  ? preview.axes.map((a) => a.values.length).join(' × ') + ' = '
                  : '') +
                preview.n +
                ' 组组合'}
          </span>
          <Button variant="secondary" type="button" className="arc-ui studio-control button" onClick={close}>
            取消
          </Button>
          <Button variant="primary" className="arc-ui studio-control button primary" type="submit">
            应用网格
          </Button>
        </div>
      </form>
    </Modal>
  )
}

export function CsvImport({
  imported,
  error,
  busy,
}: {
  imported: (data: Dataset) => void
  error: (text: string) => void
  busy?: (loading: boolean) => void
}) {
  const file = useRef<HTMLInputElement>(null)
  const [loading, setLoading] = useState(false)
  async function upload(doc: File) {
    setLoading(true)
    busy?.(true)
    error('')
    try {
      if (doc.size > 16 * 1024 * 1024) throw Error('文件超过 16 MiB，请缩小范围')
      imported(await api<Dataset>('datasets', doc))
    } catch (e) {
      error(message(e))
    } finally {
      setLoading(false)
      busy?.(false)
    }
  }
  return (
    <>
      <input
        hidden
        ref={file}
        aria-label="选择本机 CSV"
        type="file"
        accept=".csv,text/csv"
        onChange={(e) => {
          const doc = e.target.files?.[0]
          if (doc) void upload(doc)
          e.target.value = ''
        }}
      />
      <Button
        variant="secondary"
        className="arc-ui studio-control button"
        type="button"
        disabled={loading}
        loading={loading}
        onClick={() => file.current?.click()}
      >
        <FileUp size={16} />
        导入 CSV
      </Button>
    </>
  )
}

export function Settings({
  config,
  apply,
  close,
  datasets,
  changeDatasets,
  datesOnly = false,
}: Change & {
  datasets: Dataset[]
  changeDatasets?: (d: Dataset[]) => void
  datesOnly?: boolean
}) {
  const [state, setState] = useState(config),
    [error, setError] = useState('')
  const [loading, setLoading] = useState(false),
    [del, setDel] = useState('')
  const errorBox = useRef<HTMLParagraphElement>(null)
  function warn(text: string) {
    setError(text)
    requestAnimationFrame(() => errorBox.current?.focus())
  }
  const source = datasets.find((d) => d.id === state.dataset)
  function update(v: Partial<Config>) {
    setError('')
    setState((s) => ({ ...s, ...v }))
  }
  function choose(d: Dataset) {
    setDel('')
    update(datasetSelection(d, state.topK))
  }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!source) {
      setError('请选择可用的行情数据集')
      return
    }
    const issue = rangeIssue(state, source)
    if (issue) return warn(issue)
    apply(state)
  }
  const numberField = (
    k: 'topK' | 'rebalance' | 'feeBps',
    name: string,
    min: number,
    max: number,
    step = 1,
  ) => (
    <div className="arc-ui studio-control studio-number">
      <NumberField
        key={state.dataset + k}
        label={name}
        min={min}
        max={max}
        step={step}
        value={state[k]}
        onValueChange={(v) => update({ [k]: v })}
        validateDraft={(text) => {
          const n = Number(text)
          if (!/^(?:\d+\.?\d*|\.\d+)$/.test(text) || !Number.isFinite(n)) return '请输入有效数字'
          if (n < min || n > max) return '请输入 ' + min + ' 至 ' + max + ' 的数值'
          if (step === 1 && !Number.isInteger(n)) return '请输入整数'
          if (step === 0.01 && Number(n.toFixed(2)) !== n) return '最多保留两位小数'
          return ''
        }}
        locale="zh-CN"
        formatOptions={{ useGrouping: false, minimumFractionDigits: 0 }}
        scrub={false}
      />
    </div>
  )
  return (
    <Modal
      title={datesOnly ? '回测区间' : '回测配置'}
      icon={datesOnly ? CalendarDays : SlidersHorizontal}
      close={close}
      style="wide"
    >
      <form onSubmit={submit}>
        <div className="modal-body settings">
          {!datesOnly && (
            <>
              <div className="source-row">
                <SelectField
                  label="行情数据 · 日线"
                  value={source?.id ?? ''}
                  placeholder="数据集不可用"
                  options={datasets.map((d) => ({
                    value: d.id,
                    label: d.name + '　·　' + d.count.toLocaleString() + ' 个标的',
                  }))}
                  onValueChange={(id) => {
                    const next = datasets.find((d) => d.id === id)
                    if (next) choose(next)
                  }}
                />
                {changeDatasets && (
                  <>
                    <CsvImport
                      error={setError}
                      busy={setLoading}
                      imported={(d) => {
                        changeDatasets([...datasets.filter((a) => a.id !== d.id), d])
                        choose(d)
                      }}
                    />
                    {source?.id.startsWith('csv-') && (
                      <IconButton icon={Trash2} label="移除已导入数据集" onClick={() => setDel(source.id)} />
                    )}
                  </>
                )}
              </div>
              {changeDatasets && del && (
                <div className="delete-note">
                  移除本机保存的行情副本？历史报告仍将保留。
                  <button className="plain" type="button" onClick={() => setDel('')}>
                    取消
                  </button>
                  <button
                    className="plain danger-text"
                    type="button"
                    onClick={async () => {
                      try {
                        const ds = await api<Dataset[]>('datasets/remove', { id: del })
                        changeDatasets(ds)
                        choose(ds[0])
                      } catch (e) {
                        setError(message(e))
                      }
                    }}
                  >
                    确认移除
                  </button>
                </div>
              )}
              {changeDatasets && (
                <details>
                  <summary>查看 CSV 格式</summary>
                  <p>
                    UTF-8 编码，每行一条日线，必填 date、code、close。可选
                    open、high、low、volume、amount。支持最多 20 万行、16 MiB。文件仅在本机保存。
                  </p>
                  <button
                    type="button"
                    className="plain accent"
                    onClick={() =>
                      download(
                        'date,code,close,volume\n2025-01-02,A,10.2,10000\n2025-01-02,B,21,13980\n2025-01-03,A,10.5,13000\n2025-01-03,B,20.6,12980\n2025-01-06,A,10.9,10500\n2025-01-06,B,20.1,13500\n',
                        '行情格式.csv',
                        'text/csv',
                      )
                    }
                  >
                    下载格式示例
                  </button>
                </details>
              )}
            </>
          )}
          {source && (
            <div className="data-note">
              <Database size={14} />
              {source.name} · {source.start} 至 {source.end} · {source.days.toLocaleString()} 日
            </div>
          )}
          {source && (
            <PeriodEditor key={source.id} config={state} source={source} update={update} warn={warn} />
          )}
          {!datesOnly && (
            <>
              <div className="fields">
                <SelectField
                  label="组合构建"
                  value={state.mode}
                  options={[
                    { value: 'long_short', label: '五分组多空' },
                    { value: 'top_k', label: 'Top K 多头' },
                  ]}
                  onValueChange={(value) => update({ mode: value as Config['mode'] })}
                />
                {state.mode === 'top_k' ? (
                  numberField('topK', '持仓数量', 1, source?.count ?? 10000)
                ) : (
                  <label className="field">
                    持仓规则
                    <Input value="最高 20% − 最低 20%" readOnly />
                  </label>
                )}
                {numberField('rebalance', '调仓周期（交易日）', 1, 252)}
                {numberField('feeBps', '单边费率（bp）', 0, 500, 0.01)}
                <SelectField
                  label="信号成交时间"
                  value={String(state.lag)}
                  options={[
                    { value: '1', label: '次日收盘' },
                    { value: '0', label: '当日收盘（研究假设）' },
                  ]}
                  onValueChange={(value) => update({ lag: value === '1' ? 1 : 0 })}
                />
                <label className="field">
                  对照基准
                  <Input value="可交易标的等权" readOnly />
                </label>
              </div>
              {!state.lag && (
                <Alert
                  className="arc-ui studio-control studio-alert"
                  tone="warning"
                  title="当日收盘信号假设可在同一收盘价成交，可能高估结果。"
                />
              )}
              <p className="subtle">
                年化按 252
                个交易日计算。输入价格按原样使用，费率按双边换手收取。区间只统计截止日内已经结算的收益，预热不足时自动推迟首笔交易。
              </p>
            </>
          )}
          {error && (
            <p className="error-text" role="alert" tabIndex={-1} ref={errorBox}>
              {error}
            </p>
          )}
        </div>
        <Actions close={close}>
          <Button
            variant="primary"
            type="submit"
            disabled={loading}
            className="arc-ui studio-control button primary"
          >
            <Check size={16} />
            应用{datesOnly ? '区间' : '配置'}
          </Button>
        </Actions>
      </form>
    </Modal>
  )
}

function operatorExample(name: string, sig: string) {
  if (name === 'where') return 'where(close > open, close, open)'
  const args = sig.split('').map((kind, i) => {
    if (kind === 'p') return String([0, 5, 20, 9][i])
    if (kind === 'x') return i ? 'volume' : 'close'
    return i ? 'open' : 'close'
  })
  return name + '(' + args.join(', ') + ')'
}
export function OperatorList({
  info,
  insert,
  close,
}: { info: Bootstrap; insert: (s: string) => void } & Close) {
  const [q, set] = useState('')
  const operators = Object.entries(info.functions).filter(([name, [, desc]]) =>
    (name + desc).includes(q.trim().toLowerCase()),
  )
  return (
    <Modal title="算子库" close={close} icon={Braces}>
      <div className="modal-body">
        <div className="arc-ui studio-control search">
          <SearchField
            label="搜索算子"
            data-focus
            clearLabel="清空搜索"
            autoComplete="off"
            value={q}
            placeholder="搜索函数或中文描述"
            onValueChange={set}
          />
        </div>
        <p className="subtle">x 表示行情序列，p 表示正整数周期，v 可为数字或序列。点击插入光标处。</p>
        <div className="quick-dates">
          {info.fields.map((k) => (
            <button type="button" className="chip mono" key={k} onClick={() => insert(k)}>
              {k}
            </button>
          ))}
        </div>
        <div className="operator-list">
          {operators.map(([name, [sig, desc]]) => (
            <button
              type="button"
              key={name}
              title={operatorExample(name, sig)}
              onClick={() => insert(operatorExample(name, sig))}
            >
              <div>
                <code>
                  {name}({sig.split('').join(', ')})
                </code>
                <span>{desc}</span>
              </div>
              <Plus size={16} />
            </button>
          ))}
          {!operators.length && <Empty icon={Search} title="没有匹配的算子" />}
        </div>
      </div>
    </Modal>
  )
}

export function Templates({
  info,
  create,
  close,
}: { info: Bootstrap; create: (t: Template) => void } & Close) {
  return (
    <Modal title="策略模板" close={close} icon={BookOpen}>
      <div className="modal-body">
        <p className="subtle">从模板新建一份策略，沿用当前回测配置。现有策略会继续保留。</p>
        <div className="operator-list">
          {info.templates.map((t) => (
            <button key={t.name} type="button" onClick={() => create(t)}>
              <Layers3 size={19} />
              <div>
                <b>
                  {t.name} · {countGrid(t.axes)} 组
                </b>
                <span>{t.description}</span>
              </div>
              <ChevronRight size={17} />
            </button>
          ))}
        </div>
      </div>
    </Modal>
  )
}
