import { useState } from 'react'
import { ChartCandlestick, Download } from 'lucide-react'
import { download, type Dataset } from './model.ts'
import { marketCsv, number, price, priceFields, type Instrument } from './marketData.ts'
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
const ranges = [
  { value: '60', label: '近 60 日' },
  { value: '250', label: '近 250 日' },
  { value: 'all', label: '全部' },
]

export function DailyPrices({
  source,
  item,
  close,
}: {
  source: Dataset
  item: Instrument
  close: () => void
}) {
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
  const columns = priceFields(source)
  const caption = item.code + ' 日线明细'
  return (
    <Modal
      icon={ChartCandlestick}
      title={[item.code, item.label].filter(Boolean).join(' · ')}
      style="db-detail"
      close={close}
    >
      <div className="db-detail-body">
        <div className="db-detail-heading">
          {item.name && <p>{item.name}</p>}
          {item.benchmark && <p className="subtle">跟踪基准　{item.benchmark}</p>}
          <div className="db-history-tools">
            {options.length > 1 && (
              <SegmentedSwitch
                label="查看日线区间"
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
                download(marketCsv(source, [item]), item.code + '-daily.csv', 'text/csv;charset=utf-8')
              }
            >
              <Download size={15} />
              导出全部日线
            </button>
          </div>
          <div className="arc-ui db-chart">
            <Sparkline
              key={period}
              data={bars.map((bar) => bar[4])}
              labels={bars.map((bar) => bar[0])}
              label={source.provider ? '收盘价 · USD' : '收盘价'}
              value={price.format(current[4])}
              formatValue={(v) => price.format(v)}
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
            <span>{number.format(bars.length)} 条日线</span>
            <span>{current[0]}</span>
          </div>
          {bars.length > 1 && (
            <p className="db-locate" role="status">
              {highlight ? '已定位至 ' + highlight : '点击走势图，定位到对应交易日'}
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
                <TableHead scope="col">交易日期</TableHead>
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
                          {value === null ? '—' : col.index < 5 ? price.format(value) : number.format(value)}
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
        <span>
          第 {page} / {Math.ceil(bars.length / pageSize)} 页
        </span>
        <Pagination
          label="日线分页"
          page={page}
          pageCount={Math.ceil(bars.length / pageSize)}
          onPageChange={changePage}
        />
      </div>
    </Modal>
  )
}
