import { strategyName, datasetLabel } from './display.ts'
import { locale, tr } from './i18n.ts'
import { lazy, Suspense, useMemo, type RefObject } from 'react'
import {
  BookOpen,
  Braces,
  CalendarDays,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  CodeXml,
  Database,
  Grid2x2,
  LoaderCircle,
  Maximize2,
  Pencil,
  Play,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Square,
  SquareFunction,
} from 'lucide-react'
import {
  countGrid,
  availableDatasets,
  strategyDatasets,
  dateWindows,
  rangeLabel,
  rangeText,
  type Bootstrap,
  type Config,
  type Dataset,
  type DialogName,
  type Job,
} from './model.ts'
import { IconButton, Loading, SelectField } from './ui.tsx'
import type { EditorMethods } from './Editor.tsx'

export const Editor = lazy(() => import('./Editor.tsx'))

export function WorkHeading({
  config,
  info,
  saved,
  open,
  selectMarket,
  job,
  cancel,
  submit,
  disabled,
  undo,
  rangeDays,
}: {
  config: Config
  info: Bootstrap
  saved: boolean
  open: (key: DialogName) => void
  selectMarket: (item: Dataset) => void
  job: Job | null
  cancel: () => void
  submit: () => void
  disabled: string
  undo?: () => void
  rangeDays?: number[]
}) {
  const datasets = useMemo(
    () => availableDatasets(strategyDatasets(info, config.mode), config.dataset),
    [info, config.mode, config.dataset],
  )
  const data = datasets.find((d) => d.id === config.dataset)
  const market = data
    ? datasetLabel(data, datasets) + (data.name.endsWith('日线') ? '' : ' · ' + tr('日线'))
    : tr('选择股票池')
  const markets = useMemo(
    () => datasets.map((d) => ({ value: d.id, label: datasetLabel(d, datasets, true) })),
    [datasets, locale],
  )
  return (
    <div className="titlebar work-toolbar">
      <div className="work-name">
        <h1>
          <button type="button" onClick={() => open('pick')} title={tr('切换策略')}>
            <span>{strategyName(config)}</span>
            <ChevronDown size={18} />
          </button>
        </h1>
        <IconButton label={tr('重命名策略')} icon={Pencil} size={15} onClick={() => open('name')} />
        {undo ? (
          <button type="button" className="plain accent small" onClick={undo}>
            <RotateCcw size={14} />
            {tr('撤销修改')}
          </button>
        ) : (
          <span className={'save-state' + (saved ? '' : ' failed')}>
            {saved ? (
              <>
                <Check size={15} />
                {tr('已保存')}
              </>
            ) : (
              <>
                <CircleAlert size={15} />
                {tr('未保存')}
              </>
            )}
          </span>
        )}
      </div>
      <div className="run-tools">
        <div className="market-btn" title={market}>
          <Database size={15} aria-hidden="true" />
          <SelectField
            className="label-hidden market-name"
            label={tr('选择股票池')}
            value={data?.id ?? ''}
            displayLabel={market}
            placeholder={tr('选择股票池')}
            disabled={!datasets.length}
            options={markets}
            onValueChange={(id) => {
              const next = datasets.find((d) => d.id === id)
              if (next) selectMarket(next)
            }}
          />
        </div>
        <button
          className="button date-btn"
          type="button"
          onClick={() => open('dates')}
          title={dateWindows(config)
            .map((range, index) =>
              rangeDays
                ? tr('{0}　{1} · {2} 个结算日', rangeLabel(index), rangeText(range), rangeDays[index])
                : rangeText(range),
            )
            .join('\n')}
        >
          <CalendarDays size={16} />
          {config.extraRanges?.length ? (
            <>
              {tr('{0} 个回测时段', config.extraRanges.length + 1)} <ChevronDown size={13} />
            </>
          ) : (
            <>
              {config.start}
              <span>{tr('至')}</span>
              {config.end}
            </>
          )}
        </button>
        <button
          className="button config-btn"
          type="button"
          onClick={() => open('settings')}
          aria-label={tr('回测配置')}
        >
          <SlidersHorizontal size={16} />
          <span>{tr('回测配置')}</span>
        </button>
        {job ? (
          <button
            type="button"
            className="button cancel-job"
            onClick={cancel}
            aria-label={job.kind === 'mining' ? tr('取消研究') : tr('取消回测')}
          >
            <Square size={13} fill="currentColor" />
            <span>{job.kind === 'mining' ? tr('取消研究') : tr('取消回测')}</span>
            <span className="run-short">{tr('取消')}</span>
          </button>
        ) : (
          <button
            type="button"
            className="button primary run-btn"
            aria-label={tr('运行回测')}
            onClick={submit}
            disabled={!!disabled}
            title={disabled || tr('Ctrl + Enter 运行回测')}
          >
            <Play size={15} fill="currentColor" />
            <span>{tr('运行回测')}</span>
            <span className="run-short">{tr('运行')}</span>
          </button>
        )}
      </div>
    </div>
  )
}

export function CodeInfo({ validation, operators }: { validation: string | null; operators: () => void }) {
  return (
    <div className="code-info">
      {validation === null ? (
        <span className="status">
          <LoaderCircle className="spin" size={13} />
          {tr('正在校验')}
        </span>
      ) : validation ? (
        <span className="status error-text" role="alert">
          <CircleAlert size={14} />
          {validation}
        </span>
      ) : (
        <span className="status valid">
          <CheckCircle2 size={14} />
          {tr('语法通过')}
        </span>
      )}
      <div className="row end">
        <button type="button" className="plain small" onClick={operators}>
          <SquareFunction size={15} />
          {tr('算子库')}
        </button>
        <i className="divider" />
        <span className="lang">
          <Braces size={13} />
          {tr('Python 表达式')}
        </span>
      </div>
    </div>
  )
}

export function StudioEditor({
  config,
  info,
  validation,
  handle,
  change,
  open,
  grid,
}: {
  config: Config
  info: Bootstrap
  validation: string | null
  handle: RefObject<EditorMethods | null>
  change: (text: string) => void
  open: (key: DialogName) => void
  grid: (index: number) => void
}) {
  return (
    <div className="edit-stack">
      <section className="panel code-panel">
        <div className="panel-head">
          <h2>
            <CodeXml />
            {config.mode === 'signals' ? tr('条件交易') : tr('因子编辑器')}
          </h2>
          <div className="row end editor-tools">
            <button type="button" className="plain small" aria-haspopup="dialog" onClick={() => open('pick')}>
              <BookOpen size={15} />
              {tr('选择策略')}
              <ChevronDown size={13} />
            </button>
            <i className="divider" />
            <IconButton
              icon={Maximize2}
              size={16}
              label={tr('放大因子编辑器')}
              onClick={() => open('editor')}
            />
          </div>
        </div>
        <Suspense fallback={<Loading label={tr('正在加载编辑器')} />}>
          <Editor config={config} info={info} onEdit={change} handle={handle} />
        </Suspense>
        <CodeInfo validation={validation} operators={() => open('operators')} />
      </section>
      <section className="panel parameters">
        <div className="panel-head">
          <h2>
            <Grid2x2 />
            {tr('参数网格')}
          </h2>
          <span className="count">{tr('{0} 组', countGrid(config.axes))}</span>
          <button type="button" className="plain small end" onClick={() => grid(0)}>
            <Pencil size={14} />
            {tr('编辑网格')}
          </button>
        </div>
        <div className="param-rows">
          {config.axes.map((a, index) => (
            <div className="param-row" key={a.name}>
              <code title={a.name}>{a.name}</code>
              <div className="param-values">
                {a.values.slice(0, 5).map((value) => (
                  <button
                    type="button"
                    className="param-value"
                    key={value}
                    onClick={() => grid(index)}
                    aria-label={tr('编辑 {0} 取值 {1}', a.name, value)}
                  >
                    {value}
                  </button>
                ))}
                {a.values.length > 5 && (
                  <button type="button" className="param-value" onClick={() => grid(index)}>
                    +{a.values.length - 5}
                  </button>
                )}
                <IconButton
                  label={tr('增加 {0} 取值', a.name)}
                  size={14}
                  icon={Plus}
                  className="add-value"
                  onClick={() => grid(index)}
                />
              </div>
              <span className="param-count">{tr('{0} 个值', a.values.length)}</span>
            </div>
          ))}
          {!config.axes.length && (
            <button type="button" className="button dashed" onClick={() => grid(0)}>
              <Plus size={15} />
              {tr('添加参数')}
            </button>
          )}
        </div>
        <div className="period-entry">
          <CalendarDays size={15} />
          <span>{tr('回测时段')}</span>
          <span className="subtle">
            {config.extraRanges?.length
              ? tr('{0} 组 × {1} 段', countGrid(config.axes), config.extraRanges.length + 1)
              : tr('1 段')}
          </span>
          <button type="button" className="plain small end" onClick={() => open('dates')}>
            <Pencil size={14} />
            {tr('设置时段')}
          </button>
        </div>
      </section>
    </div>
  )
}
