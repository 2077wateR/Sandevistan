import { strategyName, datasetName, nodeName } from './display.ts'
import { serviceText } from './serviceText.ts'
import { tr } from './i18n.ts'
import { TableScroll } from './TableScroll.tsx'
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
import { Button } from './prism/shared/arc/free/button/button'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { lazy, Suspense, useRef, useState } from 'react'
import {
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Pencil,
  Copy,
  FileClock,
  FolderCode,
  Layers3,
  Plus,
  Star,
  Trash2,
  Columns3,
  Download,
  FileUp,
} from 'lucide-react'
import {
  portfolioLabel,
  type Saved,
  type Bootstrap,
  type Summary,
  type Config,
  type LibraryStrategy,
  type RiskFreeCurve,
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
import { IconButton, ConfirmDelete, Empty, Loading, Modal } from './ui.tsx'
import { Compare } from './Compare.tsx'

const LibraryEditor = lazy(() => import('./LibraryEditor.tsx'))

export function Library({
  items,
  info,
  create,
  template,
  update,
  edit,
  copy,
  restore,
  openBuiltin,
  onCurveImported,
}: {
  items: Saved[]
  info: Bootstrap
  create: () => void
  template: () => void
  update: (s: Saved[]) => void
  edit: (id: string, config: Config) => void
  copy: (s: Saved) => void
  restore: (c: Config) => void
  openBuiltin: (entry: LibraryStrategy) => void
  onCurveImported: (curve: RiskFreeCurve) => void
}) {
  const file = useRef<HTMLInputElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const [error, report] = useState(''),
    [reading, loading] = useState(false)
  async function importFile(doc: File) {
    loading(true)
    report('')
    try {
      if (doc.size > 65536) throw Error(tr('策略文件超过 64 KiB'))
      const config = readStrategy(await doc.text())
      await api('validate', { ...config, stream: true })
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
    .filter((s) => matches(strategyName(s.config)) && (!star || s.star))
    .sort((a, b) => Number(!!b.star) - Number(!!a.star) || b.updated - a.updated)
  const builtins = star
    ? []
    : (info.worldAlpha ?? []).filter((entry) => matches(`${entry.name} ${entry.description}`))
  return (
    <>
      <div className="titlebar">
        <h1>{tr('策略库')}</h1>
        <div className="row end">
          <button type="button" className="button" onClick={template}>
            <BookOpen size={16} />
            {tr('策略模板')}
          </button>
          <button type="button" className="button primary" onClick={create}>
            <Plus size={17} />
            {tr('新建策略')}
          </button>
        </div>
      </div>
      <div className="library-filters">
        <div className="arc-ui studio-control search">
          <SearchField
            ref={search}
            label={tr('搜索策略')}
            clearLabel={tr('清空搜索')}
            autoComplete="off"
            value={query}
            placeholder={tr('搜索策略名称')}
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
          {tr('只看收藏')}
        </button>
        <span className="subtle end">{tr('共 {0} 个策略', results.length + builtins.length)}</span>
        <input
          ref={file}
          hidden
          type="file"
          aria-label={tr('选择策略文件')}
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
          {reading ? tr('校验中…') : tr('导入策略')}
        </button>
      </div>
      {error && <Alert className="arc-ui studio-control studio-alert" tone="danger" title={error} />}
      <div className="library-cards">
        {results.map((s) => (
          <article className="panel strategy" key={s.id}>
            <div className="row">
              <FolderCode size={20} className="accent" />
              <h3>{strategyName(s.config)}</h3>
              <IconButton
                icon={Star}
                label={s.star ? tr('取消收藏') : tr('收藏策略')}
                className={'end ' + (s.star ? 'starred' : '')}
                aria-pressed={!!s.star}
                onClick={() => update(items.map((a) => (a.id === s.id ? { ...a, star: !s.star } : a)))}
              />
            </div>
            <p className="row subtle">
              {tr('{0} 组参数 ·', countGrid(s.config.axes))}{' '}
              {s.config.extraRanges?.length ? tr('{0} 个时段 · ', s.config.extraRanges.length + 1) : ''}
              {portfolioLabel(s.config)}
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
                {tr('编辑')}
              </button>
              <IconButton
                icon={Download}
                label={tr('导出策略 JSON')}
                onClick={() =>
                  download(strategyText(s.config), strategyName(s.config) + '.json', 'application/json')
                }
                className="end"
              />
              <IconButton icon={Copy} label={tr('复制策略')} onClick={() => copy(s)} />
              <IconButton
                icon={Trash2}
                label={tr('删除策略')}
                className="danger-text"
                onClick={() => del(s)}
              />
            </div>
          </article>
        ))}
      </div>
      {!!builtins.length && (
        <section className="strategy-catalog" aria-labelledby="world-alpha-library">
          <h2 id="world-alpha-library">World Alpha</h2>
          <div className="strategy-catalog-cards">
            {builtins.map((entry) => (
              <article className="panel strategy" key={entry.strategyId}>
                <div className="row">
                  <FolderCode size={20} className="accent" />
                  <h3>{entry.name}</h3>
                </div>
                <p className="row subtle">{tr('{0} 组参数', countGrid(entry.axes))}</p>
                <div className="row strategy-actions">
                  <button
                    type="button"
                    className="button compact"
                    aria-label={`${tr('打开工作台')} · ${entry.name}`}
                    onClick={() => openBuiltin(entry)}
                  >
                    <ArrowUpRight size={15} />
                    {tr('打开工作台')}
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
      {!results.length && !builtins.length && (
        <Empty icon={FolderCode} title={tr('没有匹配的策略')}>
          <button
            type="button"
            className="button"
            onClick={() => {
              set('')
              setStar(false)
            }}
          >
            {tr('清除筛选')}
          </button>
        </Empty>
      )}
      {editing && (
        <Suspense fallback={<Loading label={tr('正在加载编辑器')} />}>
          <LibraryEditor
            config={editing.config}
            info={info}
            onCurveImported={onCurveImported}
            close={() => setEditing(null)}
            save={(config) => {
              edit(editing.id, config)
              setEditing(null)
              // A rename can remove the trigger that the dialog would normally return focus to.
              if (!matches(strategyName(config))) requestAnimationFrame(() => search.current?.focus())
            }}
          />
        </Suspense>
      )}
      {deleting && (
        <ConfirmDelete
          title={tr('删除策略')}
          detail={tr('将删除“{0}”的本机草稿，已完成的回测报告仍会保留。', strategyName(deleting.config))}
          close={() => del(null)}
          remove={() => {
            update(items.filter((s) => s.id !== deleting.id))
          }}
        />
      )}
    </>
  )
}

export function StrategyPicker({
  items,
  builtins,
  active,
  pick,
  openBuiltin,
  create,
  close,
}: {
  items: Saved[]
  builtins: LibraryStrategy[]
  active: string
  pick: (item: Saved) => void
  openBuiltin: (entry: LibraryStrategy) => void
  create: () => void
  close: () => void
}) {
  const [query, setQuery] = useState('')
  const term = query.trim().toLowerCase()
  const saved = items.filter((item) => strategyName(item.config).toLowerCase().includes(term))
  const registered = builtins.filter((entry) =>
    `${entry.name} ${entry.description}`.toLowerCase().includes(term),
  )
  return (
    <Modal title={tr('切换策略')} icon={Layers3} close={close}>
      <div className="modal-body">
        <div className="arc-ui studio-control search">
          <SearchField
            data-focus
            label={tr('搜索策略')}
            clearLabel={tr('清空搜索')}
            autoComplete="off"
            placeholder={tr('搜索策略名称')}
            value={query}
            onValueChange={setQuery}
          />
        </div>
        <div className="operator-list">
          {saved.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-current={item.id === active || undefined}
              onClick={() => pick(item)}
            >
              <FolderCode size={19} />
              <div>
                <b>{tr('{0} · {1} 组', strategyName(item.config), countGrid(item.config.axes))}</b>
                <span>{tr('已保存')}</span>
              </div>
              {item.id === active ? <Check size={17} /> : <ChevronRight size={17} />}
            </button>
          ))}
          {registered.map((entry) => (
            <button key={entry.strategyId} type="button" onClick={() => openBuiltin(entry)}>
              <FolderCode size={19} />
              <div>
                <b>{tr('{0} · {1} 组', entry.name, countGrid(entry.axes))}</b>
                <span>{entry.description}</span>
              </div>
              <ChevronRight size={17} />
            </button>
          ))}
        </div>
        {!saved.length && !registered.length && <Empty icon={FolderCode} title={tr('没有匹配的策略')} />}
        <button type="button" className="button dashed" onClick={create}>
          <Plus size={16} />
          {tr('新建策略')}
        </button>
      </div>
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
  remove: (ids: string[]) => Promise<void>
}) {
  const search = useRef<HTMLInputElement>(null)
  const [query, set] = useState(''),
    [deleting, del] = useState<Summary[] | null>(null)
  const [ids, setIds] = useState(() => new Set<string>()),
    [compare, toggle] = useState(false)
  const byId = new Map(items.map((r) => [r.id, r]))
  const selected = Array.from(ids, (id) => byId.get(id)).filter((r): r is Summary => !!r)
  const results = items.filter((s) =>
    strategyName(s.config).toLowerCase().includes(query.trim().toLowerCase()),
  )
  // Keep cross-search comparisons, but never include hidden rows in a deletion.
  const visible = results.filter((r) => ids.has(r.id))
  const hidden = selected.length - visible.length
  const canCompare = selected.length >= 2 && selected.length <= 4
  function check(rows: Summary[], checked: boolean) {
    setIds((curr) => {
      const next = new Set(curr)
      for (const row of rows) {
        if (checked) next.add(row.id)
        else next.delete(row.id)
      }
      return next
    })
  }
  return (
    <>
      <div className="titlebar">
        <h1>{tr('回测记录')}</h1>
        <div className="end">
          <div className="arc-ui studio-control search">
            <SearchField
              ref={search}
              label={tr('搜索策略')}
              clearLabel={tr('清空搜索')}
              autoComplete="off"
              value={query}
              placeholder={tr('搜索策略名称')}
              onValueChange={set}
            />
          </div>
        </div>
      </div>
      <section className="panel page-section history-section">
        <div className="panel-head">
          <h2>
            <FileClock />
            {tr('已完成')}
          </h2>
          <span className="count">{results.length}</span>
          <span className="subtle history-caption">{tr('展示各次回测主时段内夏普比率最高的组合')}</span>
          {selected.length > 0 && (
            <button type="button" className="plain small end" onClick={() => setIds(new Set())}>
              {tr('清空选择')}
            </button>
          )}
          {items.length > 0 && (
            <div className="row end history-actions">
              {items.length >= 2 && (
                <Button
                  type="button"
                  variant="secondary"
                  className="arc-ui studio-control button compact"
                  size="sm"
                  disabled={!canCompare}
                  aria-haspopup="dialog"
                  onClick={() => toggle(true)}
                >
                  <Columns3 size={15} />
                  {selected.length > 4 ? tr('对比限 2–4 条') : tr('对比回测（{0}/4）', selected.length)}
                </Button>
              )}
              <Button
                type="button"
                variant="danger"
                className="arc-ui studio-control button compact delete-trigger"
                size="sm"
                disabled={!visible.length}
                aria-haspopup="dialog"
                onClick={() => del(visible)}
              >
                <Trash2 size={15} />
                {visible.length ? tr('批量删除（{0}）', visible.length) : tr('批量删除')}
              </Button>
            </div>
          )}
        </div>
        {hidden > 0 && (
          <p className="history-hidden subtle" role="status">
            {tr('另有 {0} 条已选记录不在当前搜索结果中，不会被删除。', hidden)}
          </p>
        )}
        {results.length ? (
          <TableScroll label={tr('历史回测报告')}>
            <Table className="history-table">
              <TableCaption className="sr-only">{tr('回测历史')}</TableCaption>
              <TableHeader>
                <TableRow>
                  <TableHead scope="col">
                    <div className="history-name">
                      <div className="arc-ui studio-control">
                        <Checkbox
                          aria-label={tr('全选当前结果')}
                          title={tr('全选当前结果')}
                          checked={
                            visible.length === results.length
                              ? true
                              : visible.length
                                ? 'indeterminate'
                                : false
                          }
                          onCheckedChange={(checked) => check(results, checked === true)}
                        />
                      </div>
                      {tr('策略与参数')}
                    </div>
                  </TableHead>
                  {[
                    tr('回测区间'),
                    tr('计算设备'),
                    tr('累计收益'),
                    tr('夏普比率'),
                    tr('最大回撤'),
                    tr('完成时间'),
                    tr('操作'),
                  ].map((n) => (
                    <TableHead scope="col" key={n}>
                      {n}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {results.map((s) => (
                  <TableRow key={s.id} data-selected={ids.has(s.id)}>
                    <TableHead scope="row">
                      <div className="history-name">
                        <div className="arc-ui studio-control">
                          <Checkbox
                            id={'run-' + s.id}
                            aria-label={tr('选择对比或删除 {0} {1}', strategyName(s.config), when(s.time))}
                            checked={ids.has(s.id)}
                            onCheckedChange={(checked) => check([s], checked === true)}
                          />
                        </div>
                        <label htmlFor={'run-' + s.id}>
                          <strong>{strategyName(s.config)}</strong>
                          {s.stream && s.state !== 'done' && (
                            <small>
                              {s.state === 'running' ? tr('回测进行中') : tr('已暂停')} ·{' '}
                              {tr('已保存 {0} / {1} 次', s.done, s.total)}
                            </small>
                          )}
                          <small>
                            {s.mining ? (
                              <>
                                {s.mining.engine === 'alphagpt'
                                  ? 'AlphaGPT'
                                  : s.mining.engine === 'hybrid'
                                    ? 'RD-Agent + AlphaGPT'
                                    : 'RD-Agent'}{' '}
                                #{s.mining.rank} · {tr('留出期')} ·{' '}
                                {s.mining.passed ? tr('三期均为正') : tr('未通过验证')}
                              </>
                            ) : (
                              paramsText(s.params)
                            )}
                          </small>
                        </label>
                      </div>
                    </TableHead>
                    <TableCell>
                      {s.config.start} — {s.config.end}
                      <small>
                        {tr('{0} · {1} 组', datasetName(s.source), s.count)}
                        {s.config.extraRanges?.length ? tr(' × {0} 段', s.config.extraRanges.length + 1) : ''}
                      </small>
                    </TableCell>
                    <TableCell>
                      {cardName(serviceText(s.device))}
                      <small>
                        {nodeName(s.node)} · {s.seconds.toFixed(2)} s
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
                          {tr('打开')}
                          <ArrowUpRight size={15} />
                        </button>
                        <IconButton
                          label={tr('删除记录')}
                          icon={Trash2}
                          className="danger-text"
                          aria-haspopup="dialog"
                          onClick={() => del([s])}
                        />
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableScroll>
        ) : (
          <Empty
            icon={FileClock}
            title={items.length ? tr('没有匹配的记录') : tr('暂无回测记录')}
            detail={tr('完成的报告会自动保存在本机。')}
          />
        )}
      </section>
      {compare && canCompare && <Compare items={selected} close={() => toggle(false)} />}
      {deleting && (
        <ConfirmDelete
          title={deleting.length > 1 ? tr('批量删除（{0}）', deleting.length) : tr('删除回测报告')}
          detail={
            deleting.length === 1
              ? tr(
                  '将永久删除“{0}”于 {1} 完成的回测报告。策略草稿不受影响。',
                  strategyName(deleting[0].config),
                  when(deleting[0].time),
                )
              : tr('将永久删除以下 {0} 份回测报告。策略草稿和行情数据会保留。', deleting.length)
          }
          close={() => del(null)}
          remove={async () => {
            await remove(deleting.map((r) => r.id))
            check(deleting, false)
            requestAnimationFrame(() => search.current?.focus())
          }}
        >
          <ul
            className="delete-report-list"
            tabIndex={deleting.length > 1 ? 0 : undefined}
            aria-label={tr('回测记录')}
          >
            {deleting.map((r) => (
              <li key={r.id}>
                {deleting.length > 1 && <strong>{strategyName(r.config)}</strong>}
                <span>
                  {datasetName(r.source)} · {r.config.start} — {r.config.end}
                </span>
                <span>
                  {when(r.time)} · #{r.id.slice(0, 8)}
                </span>
              </li>
            ))}
          </ul>
        </ConfirmDelete>
      )}
    </>
  )
}
