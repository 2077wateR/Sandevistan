import { datasetLabel, description, strategyName } from './display.ts'
import { canDeleteDataset, DatasetDelete } from './DatasetDelete.tsx'
import { tr, locale, listSeparator } from './i18n.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { NumberField } from './prism/shared/arc/free/number-field/number-field'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { useMemo, useRef, useState, type FormEvent } from 'react'
import {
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
  defaultTailPct,
  selectionIssue,
  parseValues,
  message,
  rangeValues,
  rangeIssue,
  download,
} from './model.ts'
import { PeriodEditor } from './PeriodEditor.tsx'
import { Modal, IconButton, Actions, Segmented, Empty, SelectField } from './ui.tsx'
import { ValidatedField, validateFields } from './ValidatedField.tsx'

type Close = { close: () => void }
type Change = Close & { config: Config; apply: (changes: Partial<Config>) => void }

export function NameForm({ apply, close, config, create = false }: Change & { create?: boolean }) {
  const [value, setValue] = useState(create ? '' : strategyName(config))
  return (
    <Modal title={create ? tr('新建策略') : tr('重命名策略')} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (value.trim())
            apply({ name: !create && value.trim() === strategyName(config) ? config.name : value.trim() })
        }}
      >
        <div className="modal-body">
          <label className="field">
            {tr('策略名称')}
            <Input
              required
              value={value}
              maxLength={60}
              placeholder={tr('例如，双均线动量')}
              data-focus
              onFocus={(e) => e.currentTarget.select()}
              onChange={(e) => setValue(e.target.value)}
            />
          </label>
          {create && (
            <p className="subtle">{tr('新策略会保留当前回测配置，并从一个可编辑的基础因子开始。')}</p>
          )}
        </div>
        <Actions close={close}>
          <Button
            variant="primary"
            type="submit"
            disabled={!value.trim()}
            className="arc-ui studio-control button primary"
          >
            {create ? tr('创建策略') : tr('保存')}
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
  let field: keyof AxisEdit | undefined
  try {
    for (const e of list) {
      field = 'name'
      const name = e.name.trim()
      if (!/^[a-zA-Z][a-zA-Z0-9_]{0,31}$/.test(name))
        throw Error(tr('参数名需以字母开头，只支持英文、数字和下划线，最多 32 个字符'))
      if (
        axes.some((a) => a.name === name) ||
        [...info.fields, ...Object.keys(info.functions), 'score', 'factor'].includes(name)
      )
        throw Error(tr('参数 {0} 重复或与已有字段冲突', name))
      field = e.kind === 'list' ? 'text' : +e.to < +e.from ? 'to' : 'step'
      const values =
        e.kind === 'list' ? parseValues(e.text) : rangeValues(e.from, e.to, e.step, info.axisLimit)
      if (info.axisLimit && values.length > info.axisLimit)
        throw Error(tr('单个参数最多支持 {0} 个取值', info.axisLimit))
      axes.push({ name, values })
    }
    field = undefined
    const n = countGrid(axes)
    const limit = info.streamLimit ?? info.limit
    if (n > limit)
      throw Error(tr('共 {0} 组，超过上限 {1} 组', n.toLocaleString(locale), limit.toLocaleString(locale)))
    return { axes, n, error: '' }
  } catch (e) {
    return { axes, n: 0, error: message(e), field }
  }
}
export function GridForm({ config, apply, close, info, focus }: Change & { info: Bootstrap; focus: number }) {
  const [list, setList] = useState(() => config.axes.map(axisEdit))
  const [tried, setTried] = useState(false)
  const preview = useMemo(() => axesPreview(list, info), [list, info, locale])
  const issue = (i: number, field: keyof AxisEdit) =>
    tried && preview.axes.length === i && preview.field === field ? preview.error : undefined
  const update = (i: number, p: Partial<AxisEdit>) =>
    setList(list.map((a, j) => (j === i ? { ...a, ...p } : a)))
  return (
    <Modal title={tr('参数网格')} icon={Grid2x2} close={close} style="wide">
      <form
        noValidate
        onSubmit={(e) => {
          e.preventDefault()
          setTried(true)
          if (validateFields(e.currentTarget, preview.error)) apply({ axes: preview.axes })
        }}
      >
        <div className="modal-body grid-form">
          <p className="subtle">
            {tr(
              '在代码中直接使用参数名。各参数取值自由组合，最多 {0} 组。周期使用 1 至 504 的整数。',
              (info.streamLimit ?? info.limit).toLocaleString(locale),
            )}
          </p>
          {list.map((a, i) => (
            <fieldset className="axis-edit" key={a.id}>
              <legend className="sr-only">{tr('参数 {0}', i + 1)}</legend>
              <div className="axis-top">
                <ValidatedField inline label={tr('参数名')} error={issue(i, 'name')}>
                  <Input
                    required
                    aria-label={tr('参数名 {0}', i + 1)}
                    value={a.name}
                    placeholder={tr('例如，{0}', 'window')}
                    onChange={(e) => update(i, { name: e.target.value })}
                  />
                </ValidatedField>
                <Segmented
                  value={a.kind}
                  change={(kind) => update(i, { kind })}
                  label={tr('参数 {0} 取值方式', i + 1)}
                  items={[
                    ['list', tr('枚举')],
                    ['range', tr('范围')],
                  ]}
                />
                <IconButton
                  icon={Trash2}
                  label={tr('删除参数 {0}', a.name)}
                  className="danger-text"
                  onClick={() => setList(list.filter((_, j) => i !== j))}
                />
              </div>
              {a.kind === 'list' ? (
                <ValidatedField inline label={tr('候选值')} error={issue(i, 'text')}>
                  <Input
                    data-focus={focus === i || undefined}
                    aria-label={tr('{0} 候选值', a.name)}
                    required
                    value={a.text}
                    placeholder={tr('例如，{0}', '3, 5, 10')}
                    onChange={(e) => update(i, { text: e.target.value })}
                  />
                </ValidatedField>
              ) : (
                <div className="fields three">
                  {(
                    [
                      ['from', tr('起始值')],
                      ['to', tr('结束值')],
                      ['step', tr('步长')],
                    ] as const
                  ).map(([k, l]) => (
                    <ValidatedField key={k} label={l} error={issue(i, k)}>
                      <Input
                        required
                        type="number"
                        step="any"
                        value={a[k]}
                        onChange={(e) => update(i, { [k]: e.target.value })}
                      />
                    </ValidatedField>
                  ))}
                </div>
              )}
              {a.kind === 'range' && preview.axes[i] && (
                <p className="subtle">
                  {tr('取值　{0}', preview.axes[i].values.slice(0, 10).join(listSeparator()))}
                  {preview.axes[i].values.length > 10 ? '…' : ''}
                </p>
              )}
            </fieldset>
          ))}
          {!list.length && <p className="subtle">{tr('当前按固定参数计算一次。')}</p>}
          <button
            type="button"
            className="button dashed"
            disabled={list.length >= 8}
            onClick={() => {
              setList([...list, axisEdit({ name: '', values: [] })])
            }}
          >
            <Plus size={16} />
            {tr('添加参数')}
          </button>
          {tried && preview.error && !preview.field && (
            <p role="alert" className="error-text">
              {preview.error}
            </p>
          )}
          {preview.n > info.limit && (
            <Alert
              className="arc-ui studio-control studio-alert"
              tone="info"
              title={tr('结果分批保存，可暂停续算。每组完整曲线都会占用本机磁盘空间。')}
            />
          )}
        </div>
        <div className="actions">
          <span className="combo-label">
            {preview.error
              ? tr('请检查取值')
              : tr(
                  '{0}{1} 组组合',
                  preview.axes.length > 1 ? preview.axes.map((a) => a.values.length).join(' × ') + ' = ' : '',
                  preview.n.toLocaleString(locale),
                )}
          </span>
          <Button variant="secondary" type="button" className="arc-ui studio-control button" onClick={close}>
            {tr('取消')}
          </Button>
          <Button variant="primary" className="arc-ui studio-control button primary" type="submit">
            {tr('应用网格')}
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
      if (doc.size > 16 * 1024 * 1024) throw Error(tr('文件超过 16 MiB，请缩小范围'))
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
        aria-label={tr('选择本机 CSV')}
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
        {tr('导入 CSV')}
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
  references,
  datesOnly = false,
}: Change & {
  datasets: Dataset[]
  changeDatasets?: (d: Dataset[]) => void
  references?: (id: string) => number
  datesOnly?: boolean
}) {
  const [state, setState] = useState(config),
    [error, setError] = useState('')
  const [loading, setLoading] = useState(false),
    [deleting, setDeleting] = useState<Dataset | null>(null)
  const sourceRow = useRef<HTMLDivElement>(null)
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
    update(datasetSelection(d, state.topK))
  }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!source) {
      setError(tr('请选择可用的行情数据集'))
      return
    }
    const issue = rangeIssue(state, source)
    if (issue) return warn(issue)
    if (!datesOnly && state.mode === 'long_short') {
      const problem = selectionIssue(state)
      if (problem) return warn(problem)
    }
    apply(state)
  }
  const numberField = (
    k: 'topK' | 'rebalance' | 'feeBps' | 'longPct' | 'shortPct',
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
        value={state[k] ?? defaultTailPct}
        onValueChange={(v) => update({ [k]: v })}
        validateDraft={(text) => {
          const n = Number(text)
          if (!/^(?:\d+\.?\d*|\.\d+)$/.test(text) || !Number.isFinite(n)) return tr('请输入有效数字')
          if (n < min || n > max) return tr('请输入 {0} 至 {1} 的数值', min, max)
          if (step === 1 && !Number.isInteger(n)) return tr('请输入整数')
          if (step === 0.01 && Number(n.toFixed(2)) !== n) return tr('最多保留两位小数')
          return ''
        }}
        locale={locale}
        formatOptions={{ useGrouping: false, minimumFractionDigits: 0 }}
        scrub={false}
      />
    </div>
  )
  return (
    <Modal
      title={datesOnly ? tr('回测区间') : tr('回测配置')}
      icon={datesOnly ? CalendarDays : SlidersHorizontal}
      close={close}
      style="wide period-settings"
    >
      <form onSubmit={submit}>
        <div className="modal-body settings">
          {!datesOnly && (
            <>
              <div className="source-row" ref={sourceRow}>
                <SelectField
                  label={tr('行情数据 · 日线')}
                  value={source?.id ?? ''}
                  placeholder={tr('数据集不可用')}
                  options={datasets.map((d) => ({
                    value: d.id,
                    label: datasetLabel(d, datasets, true),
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
                    {source && canDeleteDataset(source) && (
                      <IconButton
                        icon={Trash2}
                        label={tr('移除已导入数据集')}
                        disabled={loading}
                        aria-haspopup="dialog"
                        onClick={() => setDeleting(source)}
                      />
                    )}
                  </>
                )}
              </div>
              {changeDatasets && deleting && (
                <DatasetDelete
                  source={deleting}
                  references={references?.(deleting.id) ?? 0}
                  confirmLabel={tr('确认移除')}
                  close={() => setDeleting(null)}
                  removed={(ds) => {
                    changeDatasets(ds)
                    const original = ds.find((d) => d.id === config.dataset)
                    if (original) choose(original)
                    else setError(tr('请选择可用的行情数据集'))
                    requestAnimationFrame(() =>
                      sourceRow.current?.querySelector<HTMLElement>('[role=combobox]')?.focus(),
                    )
                  }}
                />
              )}
              {changeDatasets && (
                <details>
                  <summary>{tr('查看 CSV 格式')}</summary>
                  <p>
                    {tr(
                      'UTF-8 编码，每行一条日线，必填 date、code、close。可选 open、high、low、volume、amount。支持最多 20 万行、16 MiB。文件仅在本机保存。',
                    )}
                  </p>
                  <button
                    type="button"
                    className="plain accent"
                    onClick={() =>
                      download(
                        'date,code,close,volume\n2025-01-02,A,10.2,10000\n2025-01-02,B,21,13980\n2025-01-03,A,10.5,13000\n2025-01-03,B,20.6,12980\n2025-01-06,A,10.9,10500\n2025-01-06,B,20.1,13500\n',
                        tr('行情格式.csv'),
                        'text/csv',
                      )
                    }
                  >
                    {tr('下载格式示例')}
                  </button>
                </details>
              )}
            </>
          )}
          {source && (
            <div className="data-note">
              <Database size={14} />
              {tr(
                '{0} · {1} 至 {2} · {3} 日',
                datasetLabel(source, datasets),
                source.start,
                source.end,
                source.days.toLocaleString(locale),
              )}
            </div>
          )}
          {source && (
            <PeriodEditor key={source.id} config={state} source={source} update={update} warn={warn} />
          )}
          {!datesOnly && (
            <>
              <div className={state.mode === 'long_short' ? 'fields ratio-fields' : 'fields'}>
                <SelectField
                  label={tr('组合构建')}
                  value={state.mode}
                  options={[
                    { value: 'long_short', label: tr('按比例多空') },
                    { value: 'top_k', label: tr('Top K 多头') },
                  ]}
                  onValueChange={(value) => {
                    const mode = value as Config['mode']
                    if (mode === 'top_k' && selectionIssue(state)) {
                      update({ mode, longPct: config.longPct, shortPct: config.shortPct })
                    } else update({ mode })
                  }}
                />
                {state.mode === 'top_k' ? (
                  numberField('topK', tr('持仓数量'), 1, source?.count ?? 10000)
                ) : (
                  <>
                    {numberField('longPct', tr('做多比例（%）'), 0.01, 99.99, 0.01)}
                    {numberField('shortPct', tr('做空比例（%）'), 0.01, 99.99, 0.01)}
                    <p className="subtle">
                      {tr(
                        '按因子排名做多前 {0}%、做空后 {1}%。两侧各自等权，选股比例之和不能超过 100%。',
                        state.longPct ?? defaultTailPct,
                        state.shortPct ?? defaultTailPct,
                      )}
                    </p>
                  </>
                )}
              </div>
              <div className="fields">
                {numberField('rebalance', tr('调仓周期（交易日）'), 1, 252)}
                {numberField('feeBps', tr('单边费率（bp）'), 0, 500, 0.01)}
                <SelectField
                  label={tr('信号成交时间')}
                  value={String(state.lag)}
                  options={[
                    { value: '1', label: tr('次日收盘') },
                    { value: '0', label: tr('当日收盘（研究假设）') },
                  ]}
                  onValueChange={(value) => update({ lag: value === '1' ? 1 : 0 })}
                />
                <label className="field">
                  {tr('对照基准')}
                  <Input value={tr('可交易标的等权')} readOnly />
                </label>
              </div>
              {!state.lag && (
                <Alert
                  className="arc-ui studio-control studio-alert"
                  tone="warning"
                  title={tr('当日收盘信号假设可在同一收盘价成交，可能高估结果。')}
                />
              )}
              <p className="subtle">
                {tr(
                  '年化按 252 个交易日计算。输入价格按原样使用，费率按双边换手收取。区间只统计截止日内已经结算的收益，预热不足时自动推迟首笔交易。',
                )}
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
            {tr(datesOnly ? '应用区间' : '应用配置')}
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
    (name + ' ' + description(desc) + ' ' + desc).toLowerCase().includes(q.trim().toLowerCase()),
  )
  return (
    <Modal title={tr('算子库')} close={close} icon={Braces}>
      <div className="modal-body">
        <div className="arc-ui studio-control search">
          <SearchField
            label={tr('搜索算子')}
            data-focus
            clearLabel={tr('清空搜索')}
            autoComplete="off"
            value={q}
            placeholder={tr('搜索函数或中文描述')}
            onValueChange={set}
          />
        </div>
        <p className="subtle">{tr('x 表示行情序列，p 表示正整数周期，v 可为数字或序列。点击插入光标处。')}</p>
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
                <span>{description(desc)}</span>
              </div>
              <Plus size={16} />
            </button>
          ))}
          {!operators.length && <Empty icon={Search} title={tr('没有匹配的算子')} />}
        </div>
      </div>
    </Modal>
  )
}

export function Templates({ info, create }: { info: Bootstrap; create: (t: Template) => void }) {
  return (
    <div className="modal-body">
      <p className="subtle">{tr('从模板新建一份策略，沿用当前回测配置。现有策略会继续保留。')}</p>
      <div className="operator-list">
        {info.templates.map((t) => (
          <button key={t.name} type="button" onClick={() => create(t)}>
            <Layers3 size={19} />
            <div>
              <b>{tr('{0} · {1} 组', strategyName(t), countGrid(t.axes))}</b>
              <span>{description(t.description)}</span>
            </div>
            <ChevronRight size={17} />
          </button>
        ))}
      </div>
    </div>
  )
}
