import { datasetLabel, description, strategyName } from './display.ts'
import { canDeleteDataset, DatasetDelete } from './DatasetDelete.tsx'
import { tr, locale, listSeparator } from './i18n.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { NumberField } from './prism/shared/arc/free/number-field/number-field'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { FileUpload } from './prism/shared/arc/free/file-upload/file-upload'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { useId, useLayoutEffect, useMemo, useRef, useState, type FormEvent } from 'react'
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
  api,
  type Axis,
  type Bootstrap,
  type Config,
  type Dataset,
  type RiskFreeCurve,
  type RiskFreeCurveId,
  type Template,
  countGrid,
  datasetSelection,
  usableDataset,
  defaultTailPct,
  defaultInitialCash,
  defaultLotSize,
  selectionIssue,
  parseValues,
  message,
  rangeValues,
  rangeIssue,
} from './model.ts'
import { PeriodEditor } from './PeriodEditor.tsx'
import { serviceText } from './serviceText.ts'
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

function axesPreview(list: AxisEdit[], info: Bootstrap, mode: Config['mode']) {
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
    const limit = mode === 'top_10_lots' ? info.limit : (info.streamLimit ?? info.limit)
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
  const preview = useMemo(() => axesPreview(list, info, config.mode), [list, info, locale, config.mode])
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
              (config.mode === 'top_10_lots' ? info.limit : (info.streamLimit ?? info.limit)).toLocaleString(
                locale,
              ),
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

export function Settings({
  config,
  apply,
  close,
  datasets: library,
  changeDatasets,
  references,
  curves = [],
  onCurveImported,
  datesOnly = false,
}: Change & {
  datasets: Dataset[]
  changeDatasets?: (d: Dataset[]) => void
  references?: (id: string) => number
  curves?: RiskFreeCurve[]
  onCurveImported?: (curve: RiskFreeCurve) => void
  datesOnly?: boolean
}) {
  const [state, setState] = useState(config),
    [error, setError] = useState('')
  const [uploading, setUploading] = useState(false)
  const curveInput = useId()
  const curveHint = useId()
  const curveRow = useRef<HTMLDivElement>(null)
  const focusCurve = useRef(false)
  const curveId = state.riskFreeCurve ?? 'auto'
  const selectedCurve = curves.find((curve) => curve.id === curveId)
  const missingCurve = curveId.startsWith('curve-') && !selectedCurve
  useLayoutEffect(() => {
    if (uploading || !focusCurve.current) return
    focusCurve.current = false
    curveRow.current?.querySelector<HTMLElement>('[role=combobox]')?.focus()
  }, [uploading, curveId])
  const datasets = library.filter((d) => usableDataset(d, state.mode))
  const [deleting, setDeleting] = useState<Dataset | null>(null)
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
  async function importCurve(file: File) {
    if (uploading) return
    if (!file.size || file.size > 2 * 1024 ** 2 || !/\.csv$/i.test(file.name)) {
      warn(serviceText('请选择不超过 2 MiB 的曲线 CSV 文件'))
      return
    }
    setUploading(true)
    setError('')
    try {
      const curve = await api<RiskFreeCurve>('risk-free-curves', file, undefined, {
        'X-Filename': encodeURIComponent(file.name),
      })
      onCurveImported?.(curve)
      focusCurve.current = true
      update({ riskFreeCurve: curve.id })
    } catch (e) {
      warn(message(e))
    } finally {
      setUploading(false)
    }
  }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (uploading) return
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
    apply(state.mode === 'signals' ? { ...state, rebalance: 1 } : state)
  }
  const numberField = (
    k: 'topK' | 'rebalance' | 'feeBps' | 'longPct' | 'shortPct' | 'initialCash' | 'lotSize',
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
        value={
          state[k] ??
          (k === 'initialCash' ? defaultInitialCash : k === 'lotSize' ? defaultLotSize : defaultTailPct)
        }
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
      busy={uploading}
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
                {changeDatasets && source && canDeleteDataset(source) && (
                  <IconButton
                    icon={Trash2}
                    label={tr('移除已导入数据集')}
                    aria-haspopup="dialog"
                    onClick={() => setDeleting(source)}
                  />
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
                    const original = ds.find((d) => d.id === config.dataset && usableDataset(d, state.mode))
                    if (original) choose(original)
                    else setError(tr('请选择可用的行情数据集'))
                    requestAnimationFrame(() =>
                      sourceRow.current?.querySelector<HTMLElement>('[role=combobox]')?.focus(),
                    )
                  }}
                />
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
                    { value: 'top_10_lots', label: tr('Top 10 整手') },
                    { value: 'signals', label: tr('条件交易') },
                  ]}
                  onValueChange={(value) => {
                    const mode = value as Config['mode']
                    if (mode !== 'long_short' && selectionIssue(state)) {
                      update({ mode, longPct: config.longPct, shortPct: config.shortPct })
                    } else update({ mode })
                  }}
                />
                {state.mode === 'signals' ? (
                  <p className="subtle signal-settings">
                    {tr('每只标的分配等额初始资金，每日检查 buy 和 sell。空仓保留现金，持仓时不加仓。')}
                  </p>
                ) : state.mode === 'top_10_lots' ? (
                  <>
                    {numberField('initialCash', tr('初始资金'), 1, 1e12, 0.01)}
                    {numberField('lotSize', tr('默认每手股数'), 1, 1000000)}
                    <p className="subtle">
                      {tr('按日线收盘价先卖后买，按成交额计费，零头留作现金。使用一张本机显卡。')}
                    </p>
                  </>
                ) : state.mode === 'top_k' ? (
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
                {state.mode !== 'signals' && numberField('rebalance', tr('调仓周期（交易日）'), 1, 252)}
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
                <div className="arc-ui studio-control benchmark-option">
                  <Checkbox
                    name="useBenchmark"
                    label={tr('对照基准')}
                    description={tr('可交易标的等权')}
                    checked={state.useBenchmark ?? true}
                    onCheckedChange={(value) => update({ useBenchmark: value === true })}
                  />
                </div>
              </div>
              <div className="risk-free-settings">
                <div className="risk-free-source" ref={curveRow}>
                  <SelectField
                    label={tr('年化无风险利率')}
                    aria-describedby={curveHint}
                    value={curveId}
                    disabled={uploading}
                    options={[
                      { value: 'auto', label: tr('按市场自动匹配') },
                      { value: 'CNY', label: tr('中债国债') },
                      { value: 'USD', label: tr('美国国债') },
                      ...curves.map(({ id, name, start, end }) => ({
                        value: id,
                        label: tr('{0} · {1} 至 {2}', name, start, end),
                      })),
                      ...(missingCurve ? [{ value: curveId, label: tr('本机缺少所选曲线') }] : []),
                    ]}
                    onValueChange={(value) => update({ riskFreeCurve: value as RiskFreeCurveId })}
                  />
                  {onCurveImported && (
                    <div>
                      <label htmlFor={curveInput} className="sr-only">
                        {tr('导入曲线 CSV')}
                      </label>
                      <FileUpload
                        accept=".csv"
                        multiple={false}
                        disabled={uploading}
                        value={[]}
                        onChange={([item]) => {
                          if (item) void importCurve(item.file)
                        }}
                        dropArea={{
                          inputId: curveInput,
                          className: 'curve-upload',
                          content: (
                            <Button
                              type="button"
                              className="arc-ui studio-control button"
                              aria-describedby={curveHint}
                              disabled={uploading}
                            >
                              <FileUp size={16} aria-hidden="true" />
                              {tr(uploading ? '正在导入曲线' : '导入曲线 CSV')}
                            </Button>
                          ),
                        }}
                      />
                    </div>
                  )}
                </div>
                <p className="subtle" id={curveHint}>
                  {tr(
                    '用于计算夏普比率。自定义 CSV 按日期升序，使用 date 和 annual_rate 列，或以 1M、1Y 等期限命名。0.02 表示 2%。',
                  )}
                </p>
              </div>
              {state.mode === 'signals' && (
                <p className="subtle">
                  {tr('切换模式会保留当前代码。可从策略模板新建金叉死叉策略，或在编辑器中写入 buy 和 sell。')}
                </p>
              )}
              {!state.lag && (
                <Alert
                  className="arc-ui studio-control studio-alert"
                  tone="warning"
                  title={tr('当日收盘信号假设可在同一收盘价成交，可能高估结果。')}
                />
              )}
              {state.mode !== 'top_10_lots' && (
                <p className="subtle">
                  {tr(
                    '年化按 252 个交易日计算。输入价格按原样使用，费率按双边换手收取。区间只统计截止日内已经结算的收益，预热不足时自动推迟首笔交易。',
                  )}
                </p>
              )}
            </>
          )}
          {error && (
            <p className="error-text" role="alert" tabIndex={-1} ref={errorBox}>
              {error}
            </p>
          )}
        </div>
        <Actions close={close} busy={uploading}>
          <Button
            variant="primary"
            type="submit"
            className="arc-ui studio-control button primary"
            disabled={uploading}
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
              <b>
                {tr('{0} · {1} 组', strategyName(t), countGrid(t.axes))}
                {t.mode === 'signals' && ' · ' + tr('条件交易')}
              </b>
              <span>{description(t.description)}</span>
            </div>
            <ChevronRight size={17} />
          </button>
        ))}
      </div>
    </div>
  )
}
