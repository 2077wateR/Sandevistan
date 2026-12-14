import { datasetLabel, datasetName, datasetVersion } from './display.ts'
import { canDeleteDataset, DatasetDelete } from './DatasetDelete.tsx'
import { tr } from './i18n.ts'
import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  ChartCandlestick,
  Check,
  ChevronRight,
  CircleAlert,
  Database,
  Download,
  FileSpreadsheet,
  FolderOpen,
  HardDrive,
  Search,
  Trash2,
} from 'lucide-react'
import { api, download, message, pct, tone, type Dataset } from './model.ts'
import {
  marketCollections,
  marketLabel,
  instrumentLabel,
  matches,
  number,
  marketCsv,
  price,
  type Instrument,
} from './marketData.ts'
import { CsvImport } from './Forms.tsx'
import { TableScroll } from './TableScroll.tsx'
import { Empty, Loading } from './ui.tsx'
import { Sparkline } from './Chart.tsx'
import { DailyPrices } from './DailyPrices.tsx'
import { Button } from './prism/shared/arc/free/button/button'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import { Pagination } from './prism/shared/arc/free/pagination/pagination'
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

type Props = {
  datasets: Dataset[]
  current: string
  references: (id: string) => number
  removed: (datasets: Dataset[]) => void
  imported: (data: Dataset) => void
  onUse: (data: Dataset) => void
}

export default function DatabasePage({ datasets, current, references, removed, imported, onUse }: Props) {
  const [error, setError] = useState('')
  const [deleting, setDeleting] = useState<Dataset | null>(null)
  const [importing, setImporting] = useState(false)
  const selected = useRef<HTMLButtonElement>(null)
  const { active: curated, previous } = marketCollections(datasets)
  const local = datasets.filter((d) => !d.provider)
  const [id, select] = useState(
    () => datasets.find((d) => d.id === current && d.rows)?.id ?? curated[0]?.id ?? current,
  )
  const source = datasets.find((d) => d.id === id) ?? curated[0] ?? datasets[0]
  const label = datasetLabel(source, datasets)
  function group(title: string, items: Dataset[]) {
    if (!items.length) return null
    return (
      <section className="db-group" aria-label={title}>
        <h2>{title}</h2>
        {items.map((d) => {
          const Icon =
            d.id === 'daily'
              ? HardDrive
              : d.id === 'demo'
                ? ChartCandlestick
                : d.provider
                  ? Database
                  : FileSpreadsheet
          return (
            <button
              type="button"
              key={d.id}
              ref={d.id === source.id ? selected : undefined}
              aria-pressed={d.id === source.id}
              className="db-source"
              onClick={() => select(d.id)}
            >
              <Icon size={16} aria-hidden />
              <span>
                {d.provider && d.name === 'Twelve Data 全集' && !previous.includes(d)
                  ? tr('全部标的')
                  : datasetName(d)}
                {canDeleteDataset(d) &&
                  datasets.some((other) => other.id !== d.id && datasetName(other) === datasetName(d)) && (
                    <small className="db-version">#{datasetVersion(d, datasets)}</small>
                  )}
              </span>
              <span className="db-source-count">
                {number(d.count)}
                <span className="sr-only"> {tr('个标的')}</span>
              </span>
            </button>
          )
        })}
      </section>
    )
  }
  return (
    <>
      <div className="titlebar">
        <h1>{tr('数据库')}</h1>
        <CsvImport
          error={setError}
          busy={setImporting}
          imported={(d) => {
            imported(d)
            select(d.id)
          }}
        />
      </div>
      {error && (
        <p role="alert" className="warning">
          {error}
        </p>
      )}
      <div className="db-layout">
        <aside className="panel db-collections" aria-label={tr('行情数据集')}>
          {group('Twelve Data', curated)}
          {group(tr('本机行情'), local)}
          {group(tr('历史版本'), previous)}
        </aside>
        <DatasetPanel
          key={source.id}
          source={source}
          label={previous.includes(source) ? tr('{0}（历史版本）', label) : label}
          active={current === source.id}
          apply={() => onUse(source)}
          importing={importing}
          remove={() => setDeleting(source)}
        />
      </div>
      {deleting && (
        <DatasetDelete
          source={deleting}
          references={references(deleting.id)}
          close={() => setDeleting(null)}
          removed={(next) => {
            removed(next)
            setError('')
            select(next.find((d) => d.id === current)?.id ?? next[0].id)
            requestAnimationFrame(() => selected.current?.focus())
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
  importing,
  remove,
}: {
  source: Dataset
  label: string
  active: boolean
  apply: () => void
  importing: boolean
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
          {canDeleteDataset(source) && (
            <Button
              className="arc-ui studio-control button delete-trigger"
              type="button"
              variant="danger"
              aria-haspopup="dialog"
              disabled={importing}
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
          <Button className="arc-ui button primary" type="button" onClick={apply}>
            <span className="row">
              {active ? tr('返回工作台') : tr('用于回测')}
              <ArrowRight size={16} />
            </span>
          </Button>
        </div>
      </header>
      {items ? (
        <Instruments items={items} source={source} />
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

const pageSize = 25
function Instruments({ items, source }: { items: Instrument[]; source: Dataset }) {
  const [query, search] = useState('')
  const [selected, inspect] = useState<Instrument | null>(null)
  const [page, setPage] = useState(1)
  const matchesQuery = query.trim() ? items.filter((i) => matches(i, query, source)) : items
  const hasMarket = items.some((item) => item.market)
  const volume = source.fields.includes('volume')
  const pages = Math.ceil(matchesQuery.length / pageSize)
  const list = matchesQuery.slice((page - 1) * pageSize, page * pageSize)
  return (
    <>
      <search className="db-filter">
        <div className="arc-ui db-search">
          <SearchField
            label={tr('搜索标的')}
            placeholder={tr('搜索代码、名称或市场')}
            clearLabel={tr('清空搜索')}
            autoComplete="off"
            value={query}
            onValueChange={(q) => {
              search(q)
              setPage(1)
            }}
          />
        </div>
        <span role="status">{tr('{0} 个标的', matchesQuery.length)}</span>
        <span className="db-currency">
          {source.provider ? tr('美元 · 按拆分调整 · 美股交易日') : tr('本机 CSV · 按原值导入')}
        </span>
      </search>
      {list.length ? (
        <TableScroll className="db-instruments" label={tr('标的行情')}>
          <Table>
            <TableCaption className="sr-only">{tr('{0} 最近交易日行情', datasetName(source))}</TableCaption>
            <TableHeader>
              <TableRow>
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
                    onClick={(event) => {
                      event.currentTarget.querySelector('button')?.focus({ preventScroll: true })
                      inspect(item)
                    }}
                  >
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
                      <time dateTime={start}>{start}</time>
                      <span> - </span>
                      <time dateTime={last[0]}>{last[0]}</time>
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
          <button className="button" type="button" onClick={() => search('')}>
            {tr('显示全部标的')}
          </button>
        </Empty>
      )}
      {pages > 1 && (
        <div className="arc-ui db-pager">
          <span>{tr('第 {0} / {1} 页', page, pages)}</span>
          <Pagination label={tr('标的分页')} page={page} pageCount={pages} onPageChange={setPage} />
        </div>
      )}
      {selected && <DailyPrices source={source} item={selected} close={() => inspect(null)} />}
    </>
  )
}
