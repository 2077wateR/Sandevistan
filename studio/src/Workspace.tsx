import { lazy, Suspense, type RefObject } from 'react'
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
  dateWindows,
  rangeLabel,
  rangeText,
  type Bootstrap,
  type Config,
  type DialogName,
  type Job,
} from './model.ts'
import { IconButton, Loading } from './ui.tsx'
import type { EditorMethods } from './Editor.tsx'

export const Editor = lazy(() => import('./Editor.tsx'))

export function WorkHeading({
  config,
  info,
  saved,
  open,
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
  job: Job | null
  cancel: () => void
  submit: () => void
  disabled: string
  undo?: () => void
  rangeDays?: number[]
}) {
  const data = info.datasets.find((d) => d.id === config.dataset)
  return (
    <div className="titlebar">
      <div className="work-name">
        <h1>
          <button type="button" onClick={() => open('pick')} title="切换策略">
            <span>{config.name}</span>
            <ChevronDown size={18} />
          </button>
        </h1>
        <IconButton label="重命名策略" icon={Pencil} size={15} onClick={() => open('name')} />
        {undo ? (
          <button type="button" className="plain accent small" onClick={undo}>
            <RotateCcw size={14} />
            撤销修改
          </button>
        ) : (
          <span className={'save-state' + (saved ? '' : ' failed')}>
            {saved ? (
              <>
                <Check size={15} />
                已保存
              </>
            ) : (
              <>
                <CircleAlert size={15} />
                未保存
              </>
            )}
          </span>
        )}
      </div>
      <div className="run-tools">
        <button className="button market-btn" type="button" onClick={() => open('settings')}>
          <Database size={15} />
          {data?.name || '选择行情'}
          <span>·</span>日线
          <ChevronDown size={13} />
        </button>
        <button
          className="button date-btn"
          type="button"
          onClick={() => open('dates')}
          title={dateWindows(config)
            .map((range, index) =>
              rangeDays
                ? rangeLabel(index) + '　' + rangeText(range) + ' · ' + rangeDays[index] + ' 个结算日'
                : rangeText(range),
            )
            .join('\n')}
        >
          <CalendarDays size={16} />
          {config.extraRanges?.length ? (
            <>
              {config.extraRanges.length + 1} 个回测时段 <ChevronDown size={13} />
            </>
          ) : (
            <>
              {config.start}
              <span>至</span>
              {config.end}
            </>
          )}
        </button>
        <button
          className="button config-btn"
          type="button"
          onClick={() => open('settings')}
          aria-label="回测配置"
        >
          <SlidersHorizontal size={16} />
          <span>回测配置</span>
        </button>
        {job ? (
          <button type="button" className="button cancel-job" onClick={cancel}>
            <Square size={13} fill="currentColor" />
            取消回测
          </button>
        ) : (
          <button
            type="button"
            className="button primary run-btn"
            onClick={submit}
            disabled={!!disabled}
            title={disabled || 'Ctrl + Enter 运行回测'}
          >
            <Play size={15} fill="currentColor" />
            运行回测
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
          正在校验
        </span>
      ) : validation ? (
        <span className="status error-text" role="alert">
          <CircleAlert size={14} />
          {validation}
        </span>
      ) : (
        <span className="status valid">
          <CheckCircle2 size={14} />
          语法通过
        </span>
      )}
      <div className="row end">
        <button type="button" className="plain small" onClick={operators}>
          <SquareFunction size={15} />
          算子库
        </button>
        <i className="divider" />
        <span className="lang">
          <Braces size={13} />
          Python 表达式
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
            因子编辑器
          </h2>
          <div className="row end editor-tools">
            <button type="button" className="plain small" onClick={() => open('templates')}>
              <BookOpen size={15} />
              策略模板
              <ChevronDown size={13} />
            </button>
            <i className="divider" />
            <IconButton icon={Maximize2} size={16} label="放大因子编辑器" onClick={() => open('editor')} />
          </div>
        </div>
        <Suspense fallback={<Loading label="正在加载编辑器" />}>
          <Editor config={config} info={info} onEdit={change} handle={handle} />
        </Suspense>
        <CodeInfo validation={validation} operators={() => open('operators')} />
      </section>
      <section className="panel parameters">
        <div className="panel-head">
          <h2>
            <Grid2x2 />
            参数网格
          </h2>
          <span className="count">{countGrid(config.axes)} 组</span>
          <button type="button" className="plain small end" onClick={() => grid(0)}>
            <Pencil size={14} />
            编辑网格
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
                    aria-label={'编辑 ' + a.name + ' 取值 ' + value}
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
                  label={'增加 ' + a.name + ' 取值'}
                  size={14}
                  icon={Plus}
                  className="add-value"
                  onClick={() => grid(index)}
                />
              </div>
              <span className="param-count">{a.values.length} 个值</span>
            </div>
          ))}
          {!config.axes.length && (
            <button type="button" className="button dashed" onClick={() => grid(0)}>
              <Plus size={15} />
              添加参数
            </button>
          )}
        </div>
        <div className="period-entry">
          <CalendarDays size={15} />
          <span>回测时段</span>
          <span className="subtle">
            {config.extraRanges?.length
              ? countGrid(config.axes) + ' 组 × ' + (config.extraRanges.length + 1) + ' 段'
              : '1 段'}
          </span>
          <button type="button" className="plain small end" onClick={() => open('dates')}>
            <Pencil size={14} />
            设置时段
          </button>
        </div>
      </section>
    </div>
  )
}
