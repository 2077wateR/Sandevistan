import { tr, listSeparator } from './i18n.ts'
import { useState } from 'react'
import { ChartCandlestick, Download } from 'lucide-react'
import { download, type Dataset } from './model.ts'
import { instrumentLabel, marketCsv, number, price, priceFields, type Instrument } from './marketData.ts'
import { Modal } from './ui.tsx'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import { Pagination } from './prism/shared/arc/free/pagination/pagination'
import { Sparkline } from './prism/shared/arc/free/sparkline/sparkline'
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'

const pageSize = 10
export function DailyPrices({
  source,
  item,
  close,
}: {
  source: Dataset
  item: Instrument
  close: () => void
}) {
  const ranges = [
    { value: '60', label: tr('近 60 日') },
    { value: '250', label: tr('近 250 日') },
    { value: 'all', label: tr('全部') },
  ]
  const [period, setPeriod] = useState('all')
  const [page, setPage] = useState(1)
  const [highlight, mark] = useState('')
  function changePage(value: number) {
    mark('')
    setPage(value)
  }
  const options = ranges.filter((r) => r.value === 'all' || +r.value < item.bars.length)
  const bars = period === 'all' ? item.bars : item.bars.slice(-Number(period))
  const current = bars[bars.length - 1]
  const end = bars.length - (page - 1) * pageSize
  const individual = item.fields ? { ...source, fields: item.fields } : source
  const columns = priceFields(individual)
  const label = instrumentLabel(item, source)
  const caption = tr('{0} 日线明细', item.code)
  return (
    <Modal
      icon={ChartCandlestick}
      title={label && label !== item.name ? item.code + ' · ' + label : item.code}
      style="db-detail"
      close={close}
    >
      <div className="db-detail-body">
        <div className="db-detail-heading">
          {item.name && <p>{item.name}</p>}
          {!!item.aliases?.length && (
            <p className="subtle">{tr('曾用代码 {0}', item.aliases.join(listSeparator()))}</p>
          )}
          {item.benchmark && <p className="subtle">{tr('跟踪基准　{0}', item.benchmark)}</p>}
          <div className="db-history-tools">
            {options.length > 1 && (
              <SegmentedSwitch
                label={tr('查看日线区间')}
                className="period-segments"
                options={options}
                value={period}
                onChange={(v) => {
                  setPeriod(v)
                  changePage(1)
                }}
              />
            )}
            <button
              type="button"
              className="button compact"
              onClick={() =>
                download(marketCsv(individual, [item]), item.code + '-daily.csv', 'text/csv;charset=utf-8')
              }
            >
              <Download size={15} />
              {tr('导出全部日线')}
            </button>
          </div>
          <div className="arc-ui db-chart">
            <Sparkline
              key={period}
              data={bars.map((bar) => bar[4])}
              labels={bars.map((bar) => bar[0])}
              label={source.provider ? tr('收盘价 · USD') : tr('收盘价')}
              value={price(current[4])}
              formatValue={(v) => price(v)}
              change={current[0]}
              width={680}
              height={122}
              interactive={bars.length > 1}
              onPointSelect={(i) => {
                setPage(1 + Math.floor((bars.length - 1 - i) / pageSize))
                mark(bars[i][0])
              }}
            />
          </div>
          <div className="db-chart-dates">
            <span>{bars[0][0]}</span>
            <span>{tr('{0} 条日线', number(bars.length))}</span>
            <span>{current[0]}</span>
          </div>
          {bars.length > 1 && (
            <p className="db-locate" role="status">
              {highlight ? tr('已定位至 {0}', highlight) : tr('点击走势图，定位到对应交易日')}
            </p>
          )}
        </div>
        <div
          className="table-scroll db-history"
          role="region"
          aria-label={caption}
          tabIndex={0}
          key={period + ':' + page}
        >
          <Table>
            <TableCaption className="sr-only">{caption}</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead scope="col">{tr('交易日期')}</TableHead>
                {columns.map((col) => (
                  <TableHead scope="col" key={col.key}>
                    {col.label}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {bars
                .slice(Math.max(0, end - pageSize), end)
                .reverse()
                .map((bar) => (
                  <TableRow key={bar[0]} aria-current={highlight === bar[0] ? 'date' : undefined}>
                    <TableHead scope="row">{bar[0]}</TableHead>
                    {columns.map((col) => {
                      const value = bar[col.index]
                      return (
                        <TableCell
                          key={col.key}
                          className={col.key === 'volume' && value === 0 ? 'db-zero' : undefined}
                        >
                          {value === null ? '—' : col.index < 5 ? price(value) : number(value)}
                        </TableCell>
                      )
                    })}
                  </TableRow>
                ))}
            </TableBody>
          </Table>
        </div>
      </div>
      <div className="db-pager arc-ui">
        <span>{tr('第 {0} / {1} 页', page, Math.ceil(bars.length / pageSize))}</span>
        <Pagination
          label={tr('日线分页')}
          page={page}
          pageCount={Math.ceil(bars.length / pageSize)}
          onPageChange={changePage}
        />
      </div>
    </Modal>
  )
}
