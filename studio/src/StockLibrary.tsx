import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, ChevronRight, CircleAlert, ListPlus, Search, Trash2 } from 'lucide-react'
import { api, message, pct, tone, type Dataset } from './model.ts'
import { tr, listSeparator } from './i18n.ts'
import { datasetLabel } from './display.ts'
import {
  groupName,
  instrumentLabel,
  libraryIndex,
  type ListingMarket,
  searchInstruments,
  number,
  stockList,
  type Stock,
  type StockCatalog,
  type Instrument,
} from './marketData.ts'
import { ConfirmDelete, Empty, Loading, SelectField } from './ui.tsx'
import { DatasetEditor, type SelectionTarget } from './DatasetEditor.tsx'
import { DailyPrices } from './DailyPrices.tsx'
import { Sparkline } from './Chart.tsx'
import {
  StockCheck,
  StockPages,
  StockRange,
  StockSearch,
  useStockChecks,
  useStockPage,
} from './StockTable.tsx'
import { TableScroll } from './TableScroll.tsx'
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

export function useStockCatalog(datasets: Dataset[]) {
  const [catalog, load] = useState<StockCatalog>()
  const [error, fail] = useState('')
  const [attempt, retry] = useState(0)
  // Changes to a custom collection do not change the underlying stock catalog.
  const feeds = JSON.stringify(datasets.filter((d) => !d.custom).map((d) => d.id))
  useEffect(() => {
    const controller = new AbortController()
    fail('')
    load(undefined)
    api<StockCatalog>('stocks', undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) load(data)
      })
      .catch((e) => {
        if (!controller.signal.aborted) fail(message(e))
      })
    return () => controller.abort()
  }, [feeds, attempt])
  const index = useMemo(() => libraryIndex(catalog?.items ?? [], datasets), [catalog, datasets])
  return { catalog, index, error, update: load, reload: () => retry((i) => i + 1) }
}

export function StockLibrary({
  datasets,
  library,
  market,
  checks,
  target,
  cancel,
  saved,
  onUse,
}: {
  datasets: Dataset[]
  library: ReturnType<typeof useStockCatalog>
  market: ListingMarket
  checks: ReturnType<typeof useStockChecks<Stock>>
  target?: SelectionTarget
  cancel: () => void
  saved: (data: Dataset) => void
  onUse: (data: Dataset) => void
}) {
  const { catalog, index } = library
  const { sources } = index
  const { stocks, choices, rows } = index[market]
  const [error, fail] = useState('')
  const [sourceId, setSource] = useState('all')
  const [adding, add] = useState(false)
  const [removing, remove] = useState<Stock[]>()
  const [detail, show] = useState<{ item: Instrument; source: Dataset }>()
  const [loadingCode, loading] = useState('')
  const panel = useRef<HTMLElement>(null)
  const request = useRef<AbortController | null>(null)
  const paging = useStockPage()
  const selected = [...checks.selection.values()]
  useEffect(() => () => request.current?.abort(), [])

  const source = choices.some((d) => d.id === sourceId) ? sourceId : 'all'
  const filtered = useMemo(
    () => (source === 'all' ? stocks : stockList(rows, sources, source)),
    [stocks, rows, sources, source],
  )
  const query = paging.query.trim()
  const results = searchInstruments(filtered, query, (s) => sources.get(s.source), groupName(market))
  const list = paging.visible(results)
  const full = source !== 'all' ? sources.get(source) : choices.length === 1 ? choices[0] : undefined
  const excluded = full ? (catalog?.excludedCounts?.[full.id]?.[market] ?? 0) : 0
  const feed = full && !full.draft && full.count === filtered.length + excluded ? full : undefined
  const title = tr('{0}日线', groupName(market))
  function unavailable(s: Stock) {
    const chosen = checks.selection.get(s.code)
    return target?.codes.has(s.code) || (!!chosen && chosen.source !== s.source)
  }
  const selectable = list.filter((s) => !unavailable(s))
  async function inspect(stock: Stock) {
    request.current?.abort()
    const controller = (request.current = new AbortController())
    loading(stock.code)
    fail('')
    try {
      const item = await api<Instrument>(
        'stocks/detail',
        { source: stock.source, code: stock.code },
        controller.signal,
      )
      if (!controller.signal.aborted) show({ item, source: sources.get(stock.source)! })
    } catch (e) {
      if (!controller.signal.aborted) fail(message(e))
    } finally {
      if (!controller.signal.aborted) loading('')
    }
  }
  function reset() {
    paging.change('')
    setSource('all')
  }
  async function removeStocks(selection: Stock[]) {
    const next = await api<StockCatalog>('stocks/remove', {
      stocks: selection.map(({ source, code, group }) => ({ source, code, group })),
    })
    checks.toggle(selection, false)
    library.update(next)
    paging.setPage(1)
    requestAnimationFrame(() => panel.current?.querySelector<HTMLElement>('[name="query"]')?.focus())
  }
  return (
    <section ref={panel} className="panel db-main" aria-label={tr('个股库')}>
      <header className="db-main-head">
        <div>
          <h2>{target ? tr('为“{0}”添加个股', target.dataset.name) : title}</h2>
        </div>
        <div className="db-actions">
          {!target && feed && (feed.id === 'daily' || feed.provider) && (
            <Button
              type="button"
              variant="secondary"
              className="arc-ui studio-control button"
              onClick={() => onUse(feed)}
            >
              {tr('用于回测')}
              <ArrowRight size={16} aria-hidden />
            </Button>
          )}
          {target && (
            <Button
              type="button"
              variant="secondary"
              className="arc-ui studio-control button"
              onClick={cancel}
            >
              <ArrowLeft size={16} aria-hidden />
              {tr('返回数据集')}
            </Button>
          )}
          <Button
            type="button"
            className="arc-ui studio-control button primary"
            disabled={!selected.length}
            aria-haspopup="dialog"
            onClick={() => add(true)}
          >
            <ListPlus size={16} aria-hidden />
            {tr('添加到数据集')}
          </Button>
          {!target && (
            <Button
              type="button"
              className="arc-ui studio-control button delete-trigger"
              variant="danger"
              disabled={!catalog || !selected.length}
              aria-haspopup="dialog"
              onClick={() => remove(selected)}
            >
              <Trash2 size={16} aria-hidden />
              {tr('删除个股')}
            </Button>
          )}
        </div>
      </header>
      {!catalog ? (
        library.error ? (
          <Empty icon={CircleAlert} title={tr('个股库加载失败')} detail={library.error}>
            <Button
              variant="secondary"
              type="button"
              className="arc-ui studio-control button"
              onClick={library.reload}
            >
              {tr('重新加载')}
            </Button>
          </Empty>
        ) : (
          <Loading label={tr('正在读取本机行情')} />
        )
      ) : (
        <>
          <search className="db-filter db-stock-filter">
            <StockSearch paging={paging} />
            {choices.length > 1 && (
              <SelectField
                className="label-hidden db-source-picker"
                label={tr('行情来源')}
                name="source"
                value={source}
                options={[
                  { value: 'all', label: tr('全部来源') },
                  ...choices.map((d) => ({ value: d.id, label: datasetLabel(d, choices) })),
                ]}
                onValueChange={(v) => {
                  setSource(v)
                  paging.setPage(1)
                }}
              />
            )}
          </search>
          <div className="db-selection">
            <span role="status">
              {tr('{0} 个标的', number(results.length))} · {tr('已选 {0} 只个股', selected.length)}
            </span>
            {!!selected.length && (
              <button className="plain accent" type="button" onClick={checks.clear}>
                {tr('清空选择')}
              </button>
            )}
            {!!loadingCode && <span role="status">{tr('正在读取 {0} 的日线', loadingCode)}</span>}
          </div>
          {!!catalog.unavailable.length && (
            <p className="db-info">
              {tr('以下来源缺少有效代码或日线明细，暂不可选。')}
              {catalog.unavailable.map((id) => sources.get(id)?.name ?? id).join(' · ')}
            </p>
          )}
          {error && (
            <p role="alert" className="warning">
              {error}
            </p>
          )}
          {list.length ? (
            <TableScroll className="db-instruments db-stock-list" label={tr('个股列表')}>
              <Table>
                <TableCaption className="sr-only">{tr('按市场选择个股')}</TableCaption>
                <TableHeader>
                  <TableRow>
                    <TableHead scope="col" className="db-check-cell">
                      {checks.all(selectable)}
                    </TableHead>
                    <TableHead scope="col">{tr('标的')}</TableHead>
                    <TableHead scope="col" className="db-market">
                      {tr('市场')}
                    </TableHead>
                    <TableHead scope="col" className="db-range">
                      {tr('数据时间段')}
                    </TableHead>
                    <TableHead scope="col" className="db-mini">
                      {tr('近一年走势')}
                    </TableHead>
                    <TableHead scope="col" className="db-year-change" title={tr('按收盘价计算的一年涨跌幅')}>
                      {tr('一年跌幅')}
                    </TableHead>
                    {choices.length > 1 && (
                      <TableHead scope="col" className="db-origin">
                        {tr('行情来源')}
                      </TableHead>
                    )}
                    <TableHead scope="col" className="db-more">
                      {tr('明细')}
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {list.map((s) => {
                    const source = sources.get(s.source)!
                    const label = instrumentLabel(s, source)
                    const checked = checks.selection.get(s.code)?.source === s.source
                    const locked = unavailable(s)
                    return (
                      <TableRow
                        key={s.source + ':' + s.code}
                        className="selectable"
                        data-checked={checked || undefined}
                        onClick={() => {
                          if (!locked) checks.toggle([s], !checked)
                        }}
                      >
                        <TableCell className="db-check-cell">
                          <StockCheck
                            label={tr('选择 {0}', s.code)}
                            checked={checked}
                            disabled={locked}
                            change={(v) => checks.toggle([s], v)}
                          />
                        </TableCell>
                        <TableHead scope="row">
                          <button
                            type="button"
                            className="db-symbol"
                            aria-haspopup="dialog"
                            aria-label={tr('查看 {0} 日线', s.code)}
                            aria-description={label}
                            onClick={(e) => {
                              e.stopPropagation()
                              void inspect(s)
                            }}
                          >
                            <strong>{s.code}</strong>
                            {!!s.aliases?.length && (
                              <span>{tr('曾用代码 {0}', s.aliases.join(listSeparator()))}</span>
                            )}
                            {label && <span>{label}</span>}
                            {locked && (
                              <span>
                                {target?.codes.has(s.code) ? tr('已在数据集中') : tr('已选其他来源')}
                              </span>
                            )}
                          </button>
                        </TableHead>
                        <TableCell className="db-market">{groupName(s.group)}</TableCell>
                        <TableCell className="db-range">
                          <StockRange start={s.start} end={s.end} />
                        </TableCell>
                        <TableCell className={`db-mini ${tone(s.yearChange ?? null)}`}>
                          {s.yearTrend?.length ? (
                            <span role="img" aria-label={tr('{0} 近一年走势，打开日线查看价格', s.code)}>
                              <Sparkline values={s.yearTrend} area={false} />
                            </span>
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell className={`db-year-change ${tone(s.yearChange ?? null)}`}>
                          {pct(s.yearChange ?? null, true)}
                        </TableCell>
                        {choices.length > 1 && (
                          <TableCell className="db-origin">{datasetLabel(source, choices)}</TableCell>
                        )}
                        <TableCell className="db-more">
                          <button
                            type="button"
                            tabIndex={-1}
                            aria-label={s.code + ' ' + tr('日线明细')}
                            onClick={(e) => {
                              e.stopPropagation()
                              void inspect(s)
                            }}
                          >
                            <ChevronRight size={16} aria-hidden />
                          </button>
                        </TableCell>
                      </TableRow>
                    )
                  })}
                </TableBody>
              </Table>
            </TableScroll>
          ) : (
            <Empty
              icon={Search}
              title={stocks.length ? tr('没有匹配的标的') : tr('{0}暂无行情', groupName(market))}
              detail={stocks.length ? '' : tr('添加 CSV 或 Parquet 文件后，可在这里选择个股。')}
            >
              {!!stocks.length && (
                <button className="button" type="button" onClick={reset}>
                  {tr('显示全部标的')}
                </button>
              )}
            </Empty>
          )}
          <StockPages count={results.length} paging={paging} />
        </>
      )}
      {adding && (
        <DatasetEditor
          datasets={datasets}
          target={target?.dataset}
          stocks={selected}
          close={() => add(false)}
          saved={saved}
        />
      )}
      {removing && (
        <ConfirmDelete
          title={tr('删除个股')}
          detail={tr('从个股库删除 {0} 只个股。', removing.length)}
          close={() => remove(undefined)}
          remove={() => removeStocks(removing)}
        >
          <div className="db-stock-tags">
            {removing.map((s) => (
              <code key={s.group + ':' + s.code}>{s.code}</code>
            ))}
          </div>
        </ConfirmDelete>
      )}
      {detail && <DailyPrices {...detail} close={() => show(undefined)} />}
    </section>
  )
}
