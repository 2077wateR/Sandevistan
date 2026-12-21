import { datasetLabel, datasetName, datasetVersion } from './display.ts'
import { canDeleteDataset, DatasetDelete } from './DatasetDelete.tsx'
import { tr } from './i18n.ts'
import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import {
  ArrowRight,
  Check,
  ChevronRight,
  CircleAlert,
  Download,
  FileSpreadsheet,
  FolderPlus,
  ListMinus,
  ListPlus,
  Pencil,
  FolderOpen,
  Search,
  Trash2,
} from 'lucide-react'
import { api, download, message, pct, singleInstrument, tone, type Dataset } from './model.ts'
import {
  userDatasets,
  marketGroups,
  type ListingMarket,
  type Stock,
  marketLabel,
  instrumentLabel,
  searchInstruments,
  number,
  marketCsv,
  price,
  type Instrument,
} from './marketData.ts'
import { MarketImport } from './MarketImport.tsx'
import { DatasetEditor, saveMembers, type SelectionTarget } from './DatasetEditor.tsx'
import { StockLibrary, useStockCatalog } from './StockLibrary.tsx'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import {
  StockCheck,
  StockPages,
  StockRange,
  StockSearch,
  useStockChecks,
  useStockPage,
} from './StockTable.tsx'
import { TableScroll } from './TableScroll.tsx'
import { Empty, Loading, ConfirmDelete, SelectField } from './ui.tsx'
import { Sparkline } from './Chart.tsx'
import { DailyPrices } from './DailyPrices.tsx'
import { Button } from './prism/shared/arc/free/button/button'
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import './prism/shared/arc/free/foundation.css'
import './database.css'

const narrow = matchMedia('(max-width: 940px)')
function watchWidth(change: () => void) {
  narrow.addEventListener('change', change)
  return () => narrow.removeEventListener('change', change)
}

type Props = {
  datasets: Dataset[]
  current: string
  references: (id: string) => number
  removed: (datasets: Dataset[]) => void
  imported: (data: Dataset) => void
  onUse: (data: Dataset) => void
}

export default function DatabasePage({ datasets, current, references, removed, imported, onUse }: Props) {
  const [target, setTarget] = useState<SelectionTarget>()
  const [editing, edit] = useState<'create' | 'rename'>()
  const [deleting, setDeleting] = useState<Dataset | null>(null)
  const compact = useSyncExternalStore(watchWidth, () => narrow.matches)
  const navigation = useRef<HTMLElement>(null)
  const library = useStockCatalog(datasets)
  const checks = useStockChecks<Stock>()
  const collections = userDatasets(datasets)
  const [id, change] = useState(() => collections.find((d) => d.id === current)?.id)
  const source = collections.find((d) => d.id === id)
  const groups = marketGroups()
  const [chosen, choose] = useState<ListingMarket>()
  const market =
    chosen ??
    groups.find((g) => library.index[g.value].choices.some((d) => d.id === current))?.value ??
    groups.find((g) => library.index[g.value].stocks.length)?.value ??
    'CN'
  function select(key?: string) {
    checks.clear()
    setTarget(undefined)
    change(key)
  }
  function saved(item: Dataset) {
    imported(item)
    select(item.id)
  }
  function focusSelection(preferDataset = false) {
    requestAnimationFrame(() => {
      const menu = navigation.current
      const collection = menu?.querySelector<HTMLElement>('[aria-pressed="true"], [role="combobox"]')
      const listing = menu?.querySelector<HTMLElement>('input:checked')
      const selected = preferDataset ? (collection ?? listing) : (listing ?? collection)
      selected?.focus()
    })
  }
  return (
    <>
      <div className="titlebar db-title">
        <h1>{tr('数据库')}</h1>
        <div className="db-actions">
          <MarketImport imported={saved} />
          <Button
            className="arc-ui studio-control button primary"
            type="button"
            aria-haspopup="dialog"
            onClick={() => edit('create')}
          >
            <FolderPlus size={16} aria-hidden />
            {tr('新建数据集')}
          </Button>
        </div>
      </div>
      <div className="db-layout">
        <aside
          ref={navigation}
          className={compact ? 'panel db-quick-switch' : 'panel db-collections'}
          aria-label={tr('行情数据集')}
        >
          <section className="db-group">
            <h2>{tr('个股库')}</h2>
            <SegmentedSwitch
              className="db-markets"
              label={tr('市场分类')}
              options={groups.map(({ value, label }) => ({
                value,
                name: label,
                label: (
                  <>
                    <strong>{label}</strong>
                    <small className="db-source-count">
                      {library.catalog ? number(library.index[value].stocks.length) : '—'}
                    </small>
                  </>
                ),
              }))}
              value={source ? '' : market}
              onChange={(next) => {
                if (!next) return
                choose(next)
                change(undefined)
              }}
            />
          </section>
          <section className="db-group db-datasets">
            <h2>{tr('数据集')}</h2>
            {!collections.length ? (
              <p className="db-aside-empty">{tr('尚未创建数据集')}</p>
            ) : compact ? (
              <SelectField
                className="label-hidden"
                label={tr('行情数据集')}
                placeholder={tr('选择数据集')}
                value={source?.id ?? ''}
                options={collections.map((d) => ({ value: d.id, label: datasetLabel(d, collections, true) }))}
                onValueChange={select}
              />
            ) : (
              collections.map((d) => {
                const Icon = d.custom ? FolderOpen : FileSpreadsheet
                return (
                  <button
                    type="button"
                    key={d.id}
                    aria-pressed={d.id === id}
                    className="db-source"
                    onClick={() => select(d.id)}
                  >
                    <Icon size={16} aria-hidden />
                    <span>
                      {datasetName(d)}
                      {collections.some(
                        (other) => other.id !== d.id && datasetName(other) === datasetName(d),
                      ) && <small className="db-version">#{datasetVersion(d, collections)}</small>}
                    </span>
                    <span className="db-source-count">
                      {number(d.count)}
                      <span className="sr-only"> {tr('个标的')}</span>
                    </span>
                  </button>
                )
              })
            )}
          </section>
        </aside>
        {!source ? (
          <StockLibrary
            key={market}
            market={market}
            library={library}
            datasets={datasets}
            checks={checks}
            target={target}
            cancel={() => {
              select(target?.dataset.id)
              focusSelection(true)
            }}
            saved={saved}
            onUse={onUse}
          />
        ) : (
          <DatasetPanel
            key={source.id + (source.revision ?? '')}
            source={source}
            label={datasetLabel(source, collections)}
            active={current === source.id && (!source.draft || singleInstrument(source))}
            apply={() => onUse(source)}
            remove={() => setDeleting(source)}
            rename={() => edit('rename')}
            saved={saved}
            add={(items) => {
              setTarget({ dataset: source, codes: new Set(items.map((i) => i.code)) })
              change(undefined)
              focusSelection()
            }}
          />
        )}
      </div>
      {editing && (
        <DatasetEditor
          target={editing === 'rename' ? source : undefined}
          datasets={datasets}
          saved={saved}
          close={() => edit(undefined)}
        />
      )}
      {deleting && (
        <DatasetDelete
          source={deleting}
          references={references(deleting.id)}
          close={() => setDeleting(null)}
          removed={(next) => {
            removed(next)
            select(userDatasets(next).find((d) => d.id === current)?.id)
            focusSelection(true)
          }}
        />
      )}
    </>
  )
}

function DatasetPanel({
  source,
  label,
  active,
  apply,
  add,
  rename,
  saved,
  remove,
}: {
  source: Dataset
  label: string
  active: boolean
  apply: () => void
  add: (items: Instrument[]) => void
  rename: () => void
  saved: (item: Dataset) => void
  remove: () => void
}) {
  const [items, setItems] = useState<Instrument[]>()
  const [error, setError] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    if (!source.rows) return
    const controller = new AbortController()
    api<Instrument[]>('datasets/' + source.id + '.json', undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setItems(data)
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e))
      })
    return () => controller.abort()
  }, [source.id, source.rows, attempt])
  return (
    <section className="panel db-main" aria-label={label}>
      <header className="db-main-head">
        <h2>
          {label}
          {active && (
            <span className="db-used">
              <Check size={14} />
              {tr('当前策略')}
            </span>
          )}
        </h2>
        <div className="db-actions">
          {source.custom && (
            <>
              <Button
                type="button"
                variant="secondary"
                className="arc-ui studio-control button"
                aria-haspopup="dialog"
                onClick={rename}
              >
                <Pencil size={15} aria-hidden />
                {tr('重命名')}
              </Button>
              <Button
                type="button"
                variant="secondary"
                className="arc-ui studio-control button"
                disabled={!!source.rows && !items}
                onClick={() => add(items ?? [])}
              >
                <ListPlus size={16} aria-hidden />
                {tr('添加个股')}
              </Button>
            </>
          )}
          {canDeleteDataset(source) && (
            <Button
              className="arc-ui studio-control button delete-trigger"
              type="button"
              variant="danger"
              aria-haspopup="dialog"
              onClick={remove}
            >
              <Trash2 size={16} />
              {tr('删除数据集')}
            </Button>
          )}
          {items && (
            <button
              type="button"
              className="button"
              onClick={() => download(marketCsv(source, items), label + '.csv', 'text/csv;charset=utf-8')}
            >
              <Download size={15} />
              {tr('导出 CSV')}
            </button>
          )}
          {(!source.draft || singleInstrument(source)) && (
            <Button className="arc-ui button primary" type="button" onClick={apply}>
              <span className="row">
                {active ? tr('返回工作台') : source.draft ? tr('用于条件交易') : tr('用于回测')}
                <ArrowRight size={16} />
              </span>
            </Button>
          )}
        </div>
      </header>
      {source.draft && !!source.rows && (
        <p className="db-info">
          {singleInstrument(source)
            ? tr('单标的数据可用于条件交易。按排名选股至少需要两个标的。')
            : source.custom
              ? tr('回测至少需要两个标的和三个交易日。')
              : tr('已加入个股库。回测至少需要两个标的和三个交易日。')}
        </p>
      )}
      {items ? (
        <Instruments items={items} source={source} saved={saved} />
      ) : error ? (
        <Empty icon={CircleAlert} title={tr('行情明细加载失败')} detail={error}>
          <button
            type="button"
            className="button"
            onClick={() => {
              setError('')
              retry((i) => i + 1)
            }}
          >
            {tr('重新加载')}
          </button>
        </Empty>
      ) : source.rows ? (
        <Loading label={tr('正在读取本机行情')} />
      ) : source.custom ? (
        <Empty
          icon={FolderOpen}
          title={tr('数据集还没有个股')}
          detail={tr('点击「添加个股」，从个股库选择股票。')}
        />
      ) : (
        <div className="db-overview">
          <h3>
            <FolderOpen size={18} />
            {tr('{0} 个标的 · 日线', number(source.count))}
          </h3>
          <p>
            {source.id === 'daily'
              ? tr('本机日线缓存，可直接用于策略回测。')
              : source.id === 'demo'
                ? tr('由本机 GPU 生成的模拟行情，仅供试用。')
                : tr('此数据集在旧版 Studio 中导入。重新导入原始 CSV 可查看逐日明细。')}
          </p>
          <div>
            {source.fields.map((f) => (
              <code key={f}>{f}</code>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

function Instruments({
  items,
  source,
  saved,
}: {
  items: Instrument[]
  source: Dataset
  saved: (d: Dataset) => void
}) {
  const paging = useStockPage()
  const checks = useStockChecks<Instrument>()
  const [removing, remove] = useState(false)
  const [selected, inspect] = useState<Instrument | null>(null)
  const matchesQuery = searchInstruments(items, paging.query, () => source)
  const hasMarket = !!source.group || items.some((item) => item.market || item.group)
  const volume = source.fields.includes('volume')
  const list = paging.visible(matchesQuery)
  return (
    <>
      <search className="db-filter">
        <StockSearch paging={paging} />
        <span role="status">{tr('{0} 个标的', matchesQuery.length)}</span>
        <span className="db-currency">
          {source.provider
            ? tr('美元 · 按拆分调整 · 美股交易日')
            : source.custom
              ? tr('自建数据集 · 原币种')
              : source.format === 'parquet'
                ? tr('本机 Parquet · 按原值导入')
                : tr('本机 CSV · 按原值导入')}
        </span>
      </search>
      {source.custom && checks.selection.size > 0 && (
        <div className="db-selection">
          <span role="status">{tr('已选 {0} 只个股', checks.selection.size)}</span>
          <button type="button" className="plain accent" onClick={checks.clear}>
            {tr('清空选择')}
          </button>
          <Button
            type="button"
            className="arc-ui studio-control button delete-trigger"
            variant="danger"
            aria-haspopup="dialog"
            onClick={() => remove(true)}
          >
            <ListMinus size={16} aria-hidden />
            {tr('移除个股')}
          </Button>
        </div>
      )}
      {removing && (
        <ConfirmDelete
          title={tr('移除个股')}
          detail={tr(
            '从“{0}”移除 {1} 只个股，保留原始行情和其他数据集。',
            source.name,
            checks.selection.size,
          )}
          close={() => remove(false)}
          confirmLabel={tr('确认移除')}
          remove={async () => saved(await saveMembers(source, [...checks.selection.keys()]))}
        >
          <div className="db-stock-tags">
            {[...checks.selection.keys()].map((c) => (
              <code key={c}>{c}</code>
            ))}
          </div>
        </ConfirmDelete>
      )}
      {list.length ? (
        <TableScroll className="db-instruments" label={tr('标的行情')}>
          <Table>
            <TableCaption className="sr-only">{tr('{0} 最近交易日行情', datasetName(source))}</TableCaption>
            <TableHeader>
              <TableRow>
                {source.custom && (
                  <TableHead scope="col" className="db-check-cell">
                    {checks.all(list)}
                  </TableHead>
                )}
                <TableHead scope="col">{tr('标的')}</TableHead>
                {hasMarket && (
                  <TableHead scope="col" className="db-market">
                    {tr('市场')}
                  </TableHead>
                )}
                <TableHead scope="col" className="db-range">
                  {tr('数据时间段')}
                </TableHead>
                <TableHead scope="col" className="db-mini">
                  {tr('近 60 日走势')}
                </TableHead>
                <TableHead scope="col">{tr('收盘价')}</TableHead>
                <TableHead scope="col" className="db-change">
                  {tr('日涨跌幅')}
                </TableHead>
                {volume && (
                  <TableHead scope="col" className="db-volume">
                    {tr('成交量')}
                  </TableHead>
                )}
                <TableHead scope="col" className="db-more">
                  {tr('明细')}
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {list.map((item) => {
                const bars = item.bars
                const label = instrumentLabel(item, source)
                const start = bars[0][0]
                const last = bars[bars.length - 1]
                const change = bars.length > 1 ? last[4] / bars[bars.length - 2][4] - 1 : null
                const trail = bars.slice(-60).map((b) => b[4])
                return (
                  <TableRow
                    key={item.code}
                    className="selectable"
                    data-checked={checks.selection.has(item.code) || undefined}
                    onClick={(event) => {
                      event.currentTarget
                        .querySelector<HTMLButtonElement>('.db-symbol')
                        ?.focus({ preventScroll: true })
                      inspect(item)
                    }}
                  >
                    {source.custom && (
                      <TableCell className="db-check-cell" onClick={(e) => e.stopPropagation()}>
                        <StockCheck
                          label={tr('选择 {0}', item.code)}
                          checked={checks.selection.has(item.code)}
                          change={(v) => checks.toggle([item], v)}
                        />
                      </TableCell>
                    )}
                    <TableHead scope="row">
                      <button
                        type="button"
                        aria-haspopup="dialog"
                        className="db-symbol"
                        aria-label={tr('查看 {0} 日线', item.code)}
                        aria-description={label}
                        title={label}
                      >
                        <strong>{item.code}</strong>
                        {label && <span>{label}</span>}
                      </button>
                    </TableHead>
                    {hasMarket && (
                      <TableCell className="db-market">{marketLabel(item, source) || '—'}</TableCell>
                    )}
                    <TableCell className="db-range">
                      <StockRange start={start} end={last[0]} />
                    </TableCell>
                    <TableCell className={'db-mini ' + tone(trail[trail.length - 1] - trail[0])}>
                      <Sparkline values={trail} />
                    </TableCell>
                    <TableCell className="db-price">{price(last[4])}</TableCell>
                    <TableCell className={'db-change ' + tone(change)}>{pct(change, true)}</TableCell>
                    {volume && (
                      <TableCell className="db-volume">{last[5] === null ? '—' : number(last[5])}</TableCell>
                    )}
                    <TableCell className="db-more">
                      <ChevronRight size={16} aria-hidden />
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </TableScroll>
      ) : (
        <Empty icon={Search} title={tr('没有匹配的标的')}>
          <button className="button" type="button" onClick={() => paging.change('')}>
            {tr('显示全部标的')}
          </button>
        </Empty>
      )}
      <StockPages count={matchesQuery.length} paging={paging} />
      {selected && <DailyPrices source={source} item={selected} close={() => inspect(null)} />}
    </>
  )
}
