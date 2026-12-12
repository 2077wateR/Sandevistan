import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Columns3, Download } from 'lucide-react'
import { Modal } from './ui.tsx'
import {
  cardName,
  colorOf,
  csvText,
  download,
  metric,
  metricLabels,
  paramsText,
  when,
  type Field,
  type Summary,
} from './model.ts'

const fields = Object.keys(metricLabels) as Field[]
const specs: [string, (item: Summary) => string | number][] = [
  ['完成时间', (r) => when(r.time)],
  ['数据集', (r) => r.source.name],
  [
    '设置区间',
    (r) => (r.config.extraRanges?.length ? '主时段 ' : '') + r.config.start + ' 至 ' + r.config.end,
  ],
  ['网格组合数', (r) => r.count],
  ['选中参数', (r) => paramsText(r.params)],
  ['组合构建', (r) => (r.config.mode === 'top_k' ? 'Top ' + r.config.topK : '五分组多空')],
  ['调仓周期', (r) => r.config.rebalance + ' 日'],
  ['单边费率', (r) => r.config.feeBps + ' bp'],
  ['成交假设', (r) => (r.config.lag ? '次日收盘' : '当日收盘')],
  ['计算设备', (r) => (r.node || '本机') + ' · ' + cardName(r.device)],
]

export function Compare({ items, close }: { items: Summary[]; close: () => void }) {
  const title = (r: Summary, i: number) => String.fromCharCode(65 + i) + ' · ' + r.config.name
  const out = () =>
    download(
      csvText([
        ['指标', ...items.map(title)],
        ...fields.map((k) => [k, ...items.map((r) => r.best[k])]),
        ...specs.map(([name, read]) => [name, ...items.map(read)]),
      ]),
      '回测对比.csv',
      'text/csv;charset=utf-8',
    )
  const different = items.some(
    (r) =>
      r.source.id !== items[0].source.id ||
      r.config.start !== items[0].config.start ||
      r.config.end !== items[0].config.end,
  )
  return (
    <Modal title="回测对比" icon={Columns3} close={close} style="compare">
      {different ? (
        <Alert
          className="arc-ui studio-control studio-alert"
          tone="warning"
          title="所选报告的数据集或时间区间不同，请结合下方回测设置解读差异。"
        />
      ) : (
        <p className="subtle">各列展示该次回测主时段内夏普比率最高的参数组合。</p>
      )}
      <div className="table-scroll" role="region" aria-label="各次回测最高夏普组合的指标与设置" tabIndex={0}>
        <Table className="comparison">
          <TableHeader>
            <TableRow>
              <TableHead scope="col">绩效指标</TableHead>
              {items.map((r, i) => (
                <TableHead key={r.id} scope="col">
                  {title(r, i)}
                  <small>
                    {r.config.start} 至 {r.config.end}
                  </small>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {fields.map((k) => (
              <TableRow key={k}>
                <TableHead scope="row">{metricLabels[k]}</TableHead>
                {items.map((r) => (
                  <TableCell className={colorOf(k, r.best[k])} key={r.id}>
                    {metric(k, r.best[k])}
                  </TableCell>
                ))}
              </TableRow>
            ))}
            {specs.map(([label, read]) => (
              <TableRow key={label}>
                <TableHead scope="row">{label}</TableHead>
                {items.map((r) => (
                  <TableCell key={r.id}>{read(r)}</TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <div className="actions">
        <button type="button" className="button" onClick={close}>
          返回记录
        </button>
        <button type="button" className="button primary" onClick={out}>
          <Download size={15} />
          导出对比 CSV
        </button>
      </div>
    </Modal>
  )
}
