import { strategyName, datasetName, nodeName } from './display.ts'
import { serviceText } from './serviceText.ts'
import { tr } from './i18n.ts'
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
  portfolioLabel,
  cardName,
  colorOf,
  csvText,
  download,
  metric,
  reportLabel,
  reportFields,
  paramsText,
  when,
  type Summary,
} from './model.ts'

export function Compare({ items, close }: { items: Summary[]; close: () => void }) {
  const fields = [...new Set(items.flatMap((r) => reportFields(r.config.mode)))]
  const mode = items.some((r) => r.config.mode === 'signals') ? 'signals' : 'long_short'
  const specs: [string, (item: Summary) => string | number][] = [
    [tr('完成时间'), (r) => when(r.time)],
    [tr('数据集'), (r) => datasetName(r.source)],
    [
      tr('设置区间'),
      (r) =>
        tr('{0}{1} 至 {2}', r.config.extraRanges?.length ? tr('主时段 ') : '', r.config.start, r.config.end),
    ],
    [tr('网格组合数'), (r) => r.count],
    [tr('选中参数'), (r) => paramsText(r.params)],
    [tr('组合构建'), (r) => portfolioLabel(r.config)],
    [
      tr('调仓周期'),
      (r) => (r.config.mode === 'signals' ? tr('每日检查') : tr('{0} 日', r.config.rebalance)),
    ],
    [tr('单边费率'), (r) => r.config.feeBps + ' bp'],
    [tr('成交假设'), (r) => (r.config.lag ? tr('次日收盘') : tr('当日收盘'))],
    [tr('计算设备'), (r) => nodeName(r.node) + ' · ' + cardName(serviceText(r.device))],
  ]
  const title = (r: Summary, i: number) => String.fromCharCode(65 + i) + ' · ' + strategyName(r.config)
  const out = () =>
    download(
      csvText([
        [tr('指标'), ...items.map(title)],
        ...fields.map((k) => [k, ...items.map((r) => r.best[k] ?? null)]),
        ...specs.map(([name, read]) => [name, ...items.map(read)]),
      ]),
      tr('回测对比.csv'),
      'text/csv;charset=utf-8',
    )
  const different = items.some(
    (r) =>
      r.source.id !== items[0].source.id ||
      r.config.start !== items[0].config.start ||
      r.config.end !== items[0].config.end,
  )
  return (
    <Modal title={tr('回测对比')} icon={Columns3} close={close} style="compare">
      {different ? (
        <Alert
          className="arc-ui studio-control studio-alert"
          tone="warning"
          title={tr('所选报告的数据集或时间区间不同，请结合下方回测设置解读差异。')}
        />
      ) : (
        <p className="subtle">{tr('各列展示该次回测主时段内夏普比率最高的参数组合。')}</p>
      )}
      <div
        className="table-scroll"
        role="region"
        aria-label={tr('各次回测最高夏普组合的指标与设置')}
        tabIndex={0}
      >
        <Table className="comparison">
          <TableHeader>
            <TableRow>
              <TableHead scope="col">{tr('绩效指标')}</TableHead>
              {items.map((r, i) => (
                <TableHead key={r.id} scope="col">
                  {title(r, i)}
                  <small>{tr('{0} 至 {1}', r.config.start, r.config.end)}</small>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {fields.map((k) => (
              <TableRow key={k}>
                <TableHead scope="row">{reportLabel(k, mode)}</TableHead>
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
          {tr('返回记录')}
        </button>
        <button type="button" className="button primary" onClick={out}>
          <Download size={15} />
          {tr('导出对比 CSV')}
        </button>
      </div>
    </Modal>
  )
}
