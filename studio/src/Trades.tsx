import { useEffect, useState } from 'react'
import { Download, ScanSearch } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import { SearchField } from './prism/shared/arc/free/search-field/search-field'
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { locale, tr } from './i18n.ts'
import { idLabel, metric, metricLabels, pct, signalFields, tone, type Row, type RunView } from './model.ts'
import { Empty, Info, Pages, Segmented } from './ui.tsx'
import { TableScroll } from './TableScroll.tsx'
import { useStreamQuery } from './useStream.ts'

type Status = 'all' | 'closed' | 'open'
type Trade = {
  code: string
  entryDate: string
  exitDate: string | null
  entryPrice: number
  markPrice: number
  net: number
  days: number
  reason: 'open' | 'sell' | 'stop_loss' | 'take_profit' | 'max_hold_days'
}
type TradePage = { rows: Trade[]; count: number; offset: number; asOf: string }
const size = 10
const price = new Intl.NumberFormat(locale, { maximumSignificantDigits: 8, useGrouping: false })

export function Trades({ run, row, rangeIndex }: { run: RunView; row: Row; rangeIndex: number }) {
  const [current, setPage] = useState(0)
  const [status, setStatus] = useState<Status>('all')
  const [query, setQuery] = useState('')
  const [search, setSearch] = useState('')
  useEffect(() => {
    if (query.trim() === search) return
    const timer = window.setTimeout(() => {
      setSearch(query.trim())
      setPage(0)
    }, 240)
    return () => window.clearTimeout(timer)
  }, [query, search])
  const { data, error, retry } = useStreamQuery<TradePage>('runs/trades', {
    id: run.id,
    window: rangeIndex,
    index: row.id,
    offset: current * size,
    limit: size,
    status,
    search,
  })
  const reasons = {
    open: tr('未平仓'),
    sell: tr('卖出信号'),
    stop_loss: tr('止损'),
    take_profit: tr('止盈'),
    max_hold_days: tr('到期'),
  }
  const output = () => {
    const link = document.createElement('a')
    link.href =
      '/api/runs/' +
      run.id +
      '/export?' +
      new URLSearchParams({ view: 'trades', window: String(rangeIndex), index: String(row.id) })
    link.download = tr('成交明细') + '_' + run.baseDate + '_' + idLabel(row.id) + '.csv'
    link.click()
  }
  return (
    <>
      <div className="trade-summary">
        <dl className="metrics trade-metrics">
          {signalFields.map((key) => (
            <div key={key}>
              <dt>
                {key === 'payoff_ratio' ? (
                  <Info
                    label={metricLabels[key]}
                    text={tr(
                      '平均盈利率除以平均亏损率的绝对值。只统计已平仓交易，缺少盈利或亏损样本时留空。',
                    )}
                  />
                ) : (
                  metricLabels[key]
                )}
              </dt>
              <dd>{metric(key, row.metrics[key])}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div className="filters trade-filters">
        <Segmented<Status>
          label={tr('持仓状态')}
          value={status}
          items={[
            ['all', tr('全部')],
            ['closed', tr('已平仓')],
            ['open', tr('未平仓')],
          ]}
          change={(value) => {
            setStatus(value)
            setPage(0)
          }}
        />
        <search className="arc-ui studio-control search">
          <SearchField
            label={tr('搜索标的代码')}
            placeholder={tr('搜索标的代码')}
            clearLabel={tr('清空搜索')}
            autoComplete="off"
            maxLength={64}
            value={query}
            onValueChange={setQuery}
          />
        </search>
        <Button
          variant="secondary"
          size="sm"
          className="arc-ui studio-control button compact end"
          type="button"
          disabled={!data}
          onClick={output}
        >
          <Download size={15} />
          {tr('导出全部成交')}
        </Button>
      </div>
      {error ? (
        <div className="warning" role="alert">
          {error}{' '}
          <button type="button" className="plain" onClick={retry}>
            {tr('重试')}
          </button>
        </div>
      ) : !data ? (
        <p className="table-note" role="status">
          {tr('正在读取成交明细。首次查看需用本机 GPU 和原行情核对交易。')}
        </p>
      ) : !data.count ? (
        <div role="status">
          <Empty
            title={search || status !== 'all' ? tr('没有符合条件的成交') : tr('此组合在本时段没有成交')}
            icon={ScanSearch}
          />
        </div>
      ) : (
        <>
          <TableScroll label={tr('成交明细')}>
            <Table>
              <TableCaption className="sr-only">
                {tr('组合 #{0}', idLabel(row.id))} · {tr('成交明细')}
              </TableCaption>
              <TableHeader>
                <TableRow>
                  {[
                    tr('标的'),
                    tr('买入日'),
                    tr('买入价'),
                    tr('卖出日'),
                    tr('卖出价或估值'),
                    tr('持仓天数'),
                    tr('扣费后收益率'),
                    tr('退出原因'),
                  ].map((title) => (
                    <TableHead key={title} scope="col">
                      {title}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.rows.map((t) => (
                  <TableRow key={t.code + '/' + t.entryDate}>
                    <TableHead scope="row">{t.code}</TableHead>
                    <TableCell>{t.entryDate}</TableCell>
                    <TableCell>{price.format(t.entryPrice)}</TableCell>
                    <TableCell>{t.exitDate ?? '—'}</TableCell>
                    <TableCell>{price.format(t.markPrice)}</TableCell>
                    <TableCell>{t.days}</TableCell>
                    <TableCell className={tone(t.net)}>{pct(t.net, true)}</TableCell>
                    <TableCell>{reasons[t.reason]}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableScroll>
          <Pages
            count={data.count}
            index={data.offset / size}
            size={size}
            change={setPage}
            summary={tr('共 {0} 笔', data.count.toLocaleString(locale))}
          />
          <p className="table-note">
            {tr(
              '未平仓按截至 {0} 的最后有效收盘价估值，仅扣买入费用。胜率、盈亏比和平均持仓天数只统计已平仓交易。',
              data.asOf,
            )}
          </p>
        </>
      )}
    </>
  )
}
