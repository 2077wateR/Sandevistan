import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { lazy, Suspense, useRef, useState } from 'react'
import {
  ArrowUpRight,
  BookOpen,
  Pencil,
  Copy,
  FileClock,
  FolderCode,
  Plus,
  Star,
  Trash2,
  Columns3,
  Download,
  FileUp,
} from 'lucide-react'
import {
  type Saved,
  type Bootstrap,
  type Summary,
  type Config,
  countGrid,
  when,
  metric,
  colorOf,
  paramsText,
  cardName,
  strategyText,
  readStrategy,
  api,
  message,
  download,
} from './model.ts'
import { IconButton, Actions, Modal, Empty, Loading } from './ui.tsx'
import { Compare } from './Compare.tsx'

const LibraryEditor = lazy(() => import('./LibraryEditor.tsx'))

export function Library({
  items,
  info,
  stored,
  create,
  template,
  update,
  edit,
  copy,
  restore,
}: {
  items: Saved[]
  info: Bootstrap
  stored: boolean
  create: () => void
  template: () => void
  update: (s: Saved[]) => void
  edit: (id: string, config: Config) => void
  copy: (s: Saved) => void
  restore: (c: Config) => void
}) {
  const file = useRef<HTMLInputElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const [error, report] = useState(''),
    [reading, loading] = useState(false)
  async function importFile(doc: File) {
    loading(true)
    report('')
    try {
      if (doc.size > 65536) throw Error('策略文件超过 64 KiB')
      const config = readStrategy(await doc.text())
      await api('validate', config)
      restore(config)
    } catch (e) {
      report(message(e))
    } finally {
      loading(false)
    }
  }
  const [query, set] = useState(''),
    [star, setStar] = useState(false),
    [editing, setEditing] = useState<Saved | null>(null),
    [deleting, del] = useState<Saved | null>(null)
  const matches = (name: string) => name.toLowerCase().includes(query.trim().toLowerCase())
  const results = items
    .filter((s) => matches(s.config.name) && (!star || s.star))
    .sort((a, b) => Number(!!b.star) - Number(!!a.star) || b.updated - a.updated)
  return (
    <>
      <div className="titlebar">
        <h1>策略库</h1>
        <div className="row end">
          <button type="button" className="button" onClick={template}>
            <BookOpen size={16} />
            策略模板
          </button>
          <button type="button" className="button primary" onClick={create}>
            <Plus size={17} />
            新建策略
          </button>
        </div>
      </div>
      <div className="library-filters">
        <div className="arc-ui studio-control search">
          <SearchField
            ref={search}
            label="搜索策略"
            clearLabel="清空搜索"
            autoComplete="off"
            value={query}
            placeholder="搜索策略名称"
            onValueChange={set}
          />
        </div>
        <button
          className={'button compact' + (star ? ' active' : '')}
          type="button"
          aria-pressed={star}
          onClick={() => setStar(!star)}
        >
          <Star size={15} />
          只看收藏
        </button>
        <span className="subtle end">共 {results.length} 个策略</span>
        <input
          ref={file}
          hidden
          type="file"
          aria-label="选择策略文件"
          accept=".json,application/json"
          onChange={(e) => {
            const doc = e.target.files?.[0]
            if (doc) void importFile(doc)
            e.target.value = ''
          }}
        />
        <button
          type="button"
          className="button compact"
          disabled={reading}
          onClick={() => file.current?.click()}
        >
          <FileUp size={15} />
          {reading ? '校验中…' : '导入策略'}
        </button>
      </div>
      {!stored && (
        <Alert
          className="arc-ui studio-control studio-alert"
          tone="danger"
          title="浏览器存储不可用，刷新后修改会丢失。请导出策略 JSON 备份。"
        />
      )}
      {error && <Alert className="arc-ui studio-control studio-alert" tone="danger" title={error} />}
      <div className="library-cards">
        {results.map((s) => (
          <article className="panel strategy" key={s.id}>
            <div className="row">
              <FolderCode size={20} className="accent" />
              <h3>{s.config.name}</h3>
              <IconButton
                icon={Star}
                label={s.star ? '取消收藏' : '收藏策略'}
                className={'end ' + (s.star ? 'starred' : '')}
                aria-pressed={!!s.star}
                onClick={() => update(items.map((a) => (a.id === s.id ? { ...a, star: !s.star } : a)))}
              />
            </div>
            <p className="row subtle">
              {countGrid(s.config.axes)} 组参数 ·{' '}
              {s.config.extraRanges?.length ? s.config.extraRanges.length + 1 + ' 个时段 · ' : ''}
              {s.config.mode === 'top_k' ? 'Top ' + s.config.topK : '五分组多空'}
              <span className="end">{when(s.updated)}</span>
            </p>
            <div className="row strategy-actions">
              <button
                type="button"
                className="button compact"
                aria-haspopup="dialog"
                onClick={() => setEditing(s)}
              >
                <Pencil size={15} />
                编辑
              </button>
              <IconButton
                icon={Download}
                label="导出策略 JSON"
                onClick={() => download(strategyText(s.config), s.config.name + '.json', 'application/json')}
                className="end"
              />
              <IconButton icon={Copy} label="复制策略" onClick={() => copy(s)} />
              <IconButton icon={Trash2} label="删除策略" className="danger-text" onClick={() => del(s)} />
            </div>
          </article>
        ))}
      </div>
      {!results.length && (
        <Empty icon={FolderCode} title="没有匹配的策略">
          <button
            type="button"
            className="button"
            onClick={() => {
              set('')
              setStar(false)
            }}
          >
            清除筛选
          </button>
        </Empty>
      )}
      {editing && (
        <Suspense fallback={<Loading label="正在加载编辑器" />}>
          <LibraryEditor
            config={editing.config}
            info={info}
            close={() => setEditing(null)}
            save={(config) => {
              edit(editing.id, config)
              setEditing(null)
              // A rename can remove the trigger that the dialog would normally return focus to.
              if (!matches(config.name)) requestAnimationFrame(() => search.current?.focus())
            }}
          />
        </Suspense>
      )}
      {deleting && (
        <ConfirmDelete
          title="删除策略"
          detail={'将删除“' + deleting.config.name + '”的本机草稿，已完成的回测报告仍会保留。'}
          close={() => del(null)}
          remove={() => {
            update(items.filter((s) => s.id !== deleting.id))
            del(null)
          }}
        />
      )}
    </>
  )
}

function ConfirmDelete({
  title,
  detail,
  close,
  remove,
}: {
  title: string
  detail: string
  close: () => void
  remove: () => void
}) {
  return (
    <Modal title={title} close={close}>
      <div className="modal-body">
        <p>{detail}</p>
      </div>
      <Actions close={close}>
        <button className="button destructive" type="button" onClick={remove}>
          确认删除
        </button>
      </Actions>
    </Modal>
  )
}

export function History({
  items,
  open,
  remove,
}: {
  items: Summary[]
  open: (item: Summary) => void
  remove: (id: string) => void
}) {
  const [query, set] = useState(''),
    [deleting, del] = useState<Summary | null>(null)
  const [ids, setIds] = useState<string[]>([]),
    [compare, toggle] = useState(false)
  const selected = ids.map((id) => items.find((r) => r.id === id)).filter((r): r is Summary => !!r)
  const results = items.filter((s) => s.config.name.toLowerCase().includes(query.trim().toLowerCase()))
  return (
    <>
      <div className="titlebar">
        <h1>回测记录</h1>
        <div className="end">
          <div className="arc-ui studio-control search">
            <SearchField
              label="搜索策略"
              clearLabel="清空搜索"
              autoComplete="off"
              value={query}
              placeholder="搜索策略名称"
              onValueChange={set}
            />
          </div>
        </div>
      </div>
      <section className="panel page-section">
        <div className="panel-head">
          <h2>
            <FileClock />
            已完成
          </h2>
          <span className="count">{results.length}</span>
          <span className="subtle">展示各次回测主时段内夏普比率最高的组合</span>
          {items.length >= 2 && (
            <div className="row end">
              {selected.length > 0 && (
                <button type="button" className="plain small" onClick={() => setIds([])}>
                  清空选择
                </button>
              )}
              <button
                type="button"
                className="button compact"
                disabled={selected.length < 2}
                onClick={() => toggle(true)}
              >
                <Columns3 size={15} />
                对比回测（{selected.length}/4）
              </button>
            </div>
          )}
        </div>
        {results.length ? (
          <div className="table-scroll" tabIndex={0} role="region" aria-label="历史回测报告">
            <Table className="history-table">
              <TableCaption className="sr-only">回测历史</TableCaption>
              <TableHeader>
                <TableRow>
                  {[
                    '策略与参数',
                    '回测区间',
                    '计算设备',
                    '累计收益',
                    '夏普比率',
                    '最大回撤',
                    '完成时间',
                    '操作',
                  ].map((n) => (
                    <TableHead scope="col" key={n}>
                      {n}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {results.map((s) => (
                  <TableRow key={s.id}>
                    <TableHead scope="row">
                      <div className="history-name">
                        {items.length >= 2 && (
                          <div className="arc-ui studio-control">
                            <Checkbox
                              id={'compare-' + s.id}
                              aria-label={'选择对比 ' + s.config.name + ' ' + when(s.time)}
                              checked={ids.includes(s.id)}
                              disabled={selected.length >= 4 && !ids.includes(s.id)}
                              onCheckedChange={(checked) =>
                                setIds(checked === true ? [...ids, s.id] : ids.filter((id) => id !== s.id))
                              }
                            />
                          </div>
                        )}
                        <label htmlFor={items.length >= 2 ? 'compare-' + s.id : undefined}>
                          <strong>{s.config.name}</strong>
                          <small>{paramsText(s.params)}</small>
                        </label>
                      </div>
                    </TableHead>
                    <TableCell>
                      {s.config.start} — {s.config.end}
                      <small>
                        {s.source.name} · {s.count} 组
                        {s.config.extraRanges?.length
                          ? ' × ' + (s.config.extraRanges.length + 1) + ' 段'
                          : ''}
                      </small>
                    </TableCell>
                    <TableCell>
                      {cardName(s.device)}
                      <small>
                        {s.node || '本机'} · {s.seconds.toFixed(2)} s
                      </small>
                    </TableCell>
                    {(['total', 'sharpe', 'max_drawdown'] as const).map((k) => (
                      <TableCell key={k} className={colorOf(k, s.best[k])}>
                        {metric(k, s.best[k])}
                      </TableCell>
                    ))}
                    <TableCell>{when(s.time)}</TableCell>
                    <TableCell>
                      <div className="row">
                        <button type="button" className="plain accent" onClick={() => open(s)}>
                          打开
                          <ArrowUpRight size={15} />
                        </button>
                        <IconButton
                          label="删除记录"
                          icon={Trash2}
                          className="danger-text"
                          onClick={() => del(s)}
                        />
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : (
          <Empty
            icon={FileClock}
            title={items.length ? '没有匹配的记录' : '暂无回测记录'}
            detail="完成的报告会自动保存在本机。"
          />
        )}
      </section>
      {compare && selected.length >= 2 && <Compare items={selected} close={() => toggle(false)} />}
      {deleting && (
        <ConfirmDelete
          title="删除回测报告"
          detail={
            '将永久删除“' +
            deleting.config.name +
            '”于 ' +
            when(deleting.time) +
            ' 完成的回测报告。策略草稿不受影响。'
          }
          close={() => del(null)}
          remove={() => {
            remove(deleting.id)
            del(null)
          }}
        />
      )}
    </>
  )
}
