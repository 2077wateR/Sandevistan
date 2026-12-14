import { useState } from 'react'
import { ArrowUpRight, CheckCircle2, Download, FilePlus2, Info, Trash2 } from 'lucide-react'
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
import { SelectField, IconButton } from './ui.tsx'
import { tr } from './i18n.ts'
import { serviceText } from './serviceText.ts'
import { datasetName } from './display.ts'
import { type Dataset, type Job, download, metric, metricLabels, tone, when } from './model.ts'
import { type Factor, type Notebook, type ResearchPreview, type ResearchSettings } from './mining.ts'

const periodNames = () => [tr('研究期 1'), tr('研究期 2'), tr('留出期')]

export function ResearchDates({ windows }: Pick<ResearchPreview, 'windows'>) {
  return (
    <ol className="research-dates">
      {periodNames().map((name, i) => (
        <li key={i}>
          <span>{name}</span>
          <time>{windows[i].start}</time>
          <time>{windows[i].end}</time>
        </li>
      ))}
    </ol>
  )
}

export function Portfolio({ settings }: { settings: ResearchSettings }) {
  return (
    <span>
      {settings.mode === 'top_k' ? 'Top ' + settings.topK : tr('五分组多空')} ·{' '}
      {tr('每 {0} 天调仓，单边 {1} bp，信号滞后 1 天', settings.rebalance, settings.feeBps)}
    </span>
  )
}

function FactorCard({
  row,
  record,
  open,
  rank,
  optimize,
}: {
  row: Factor
  record: Notebook
  open: (row: Factor, report: boolean) => void
  rank?: number
  optimize?: (row: Factor) => void
}) {
  const { objective } = record.spec
  const values = [row.metrics?.[0], row.metrics?.[1], row.test]
  return (
    <article className="mining-factor">
      <div className="research-line">
        <h3>
          <span className="factor-rank">{rank ? '#' + rank : row.id}</span> {row.name}
        </h3>
        {row.passed != null && (
          <span className={row.passed ? 'positive' : 'subtle'}>
            {row.passed ? tr('三期均为正') : tr('未通过验证')}
          </span>
        )}
      </div>
      {row.origin === 'rdagent' && <p className="fine">RD-Agent</p>}
      {row.reason && <p>{row.reason}</p>}
      {row.code && (
        <pre>
          <code>{row.code}</code>
        </pre>
      )}
      {row.error ? (
        <p className="error-text">{serviceText(row.error)}</p>
      ) : (
        <>
          <Table className="research-metrics">
            <TableCaption className="mining-caption">
              {row.name} · {tr('指标')}
            </TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead scope="col">{tr('指标')}</TableHead>
                {periodNames().map((name) => (
                  <TableHead key={name} scope="col">
                    {name}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {[
                ...new Set([objective, 'annual_return', 'sharpe', 'max_drawdown', 'avg_turnover'] as const),
              ].map((field) => (
                <TableRow key={field}>
                  <TableHead scope="row">{metricLabels[field]}</TableHead>
                  {values.map((v, i) => (
                    <TableCell key={i} className={field === objective ? tone(v?.[field] ?? null) : ''}>
                      {metric(field, v?.[field] ?? null)}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {row.validationError && <p className="error-text">{serviceText(row.validationError)}</p>}
          <div className="research-line research-actions">
            {rank && optimize && (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                className="arc-ui studio-control button"
                onClick={() => optimize(row)}
              >
                {tr('继续优化')}
              </Button>
            )}
            {row.runId && (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                className="arc-ui studio-control button active"
                onClick={() => open(row, true)}
              >
                {tr('查看回测报告')}
                <ArrowUpRight size={14} />
              </Button>
            )}
            <Button
              type="button"
              size="sm"
              variant="secondary"
              className="arc-ui studio-control button"
              onClick={() => open(row, false)}
            >
              <FilePlus2 size={14} />
              {tr('创建策略副本')}
            </Button>
          </div>
        </>
      )}
    </article>
  )
}

export default function ResearchReport({
  record,
  source,
  active,
  open,
  optimize,
  remove,
}: {
  record: Notebook
  source?: Dataset
  active: Job | null
  open: (row: Factor, report: boolean) => void
  optimize?: (row: Factor) => void
  remove: () => void
}) {
  const [selection, setSelection] = useState<string>()
  const [confirm, setConfirm] = useState(false)
  const { steps, shortlist, spec } = record
  const engineName =
    spec.engine === 'alphagpt' ? 'AlphaGPT' : spec.engine === 'hybrid' ? 'RD-Agent + AlphaGPT' : 'RD-Agent'
  const rows = steps.flatMap((s) => s.rows)
  const leaders = shortlist.map((id) => rows.find((r) => r.id === id)!).filter(Boolean)
  const selected = selection ?? (leaders.length ? 'final' : String(steps.length))
  const step = steps.find((s) => String(s.number) === selected)
  const isFinal = selected === 'final'
  const passed = leaders.filter((row) => row.passed).length
  const finished = !active && record.state !== 'running'
  return (
    <>
      <section className="mining-overview">
        <div className="research-line">
          <h2>{record.model}</h2>
          <div className="research-actions">
            <IconButton
              icon={Download}
              label={tr('导出研究记录')}
              onClick={() =>
                download(
                  JSON.stringify(record, null, 2),
                  engineName + '-' + record.id + '.json',
                  'application/json',
                )
              }
            />
            {finished && (
              <IconButton label={tr('删除研究记录')} icon={Trash2} onClick={() => setConfirm(!confirm)} />
            )}
          </div>
        </div>
        {confirm && (
          <div className="research-confirm">
            <p>{tr('删除这份研究记录？已保存的回测报告会保留。')}</p>
            <div className="research-actions">
              <Button
                type="button"
                variant="secondary"
                className="arc-ui studio-control button compact"
                onClick={() => setConfirm(false)}
              >
                {tr('取消')}
              </Button>
              <Button
                type="button"
                variant="danger"
                className="arc-ui studio-control button compact"
                onClick={remove}
              >
                {tr('确认删除')}
              </Button>
            </div>
          </div>
        )}
        <p className="fine">
          {when(record.time)} · {engineName} {record.version} · GPU {record.ordinal}
        </p>
        {record.devices && record.devices.length > 1 && (
          <div className="gpu-options">
            {record.devices.map((d, i) => {
              const work = record.assignments?.filter((a) => a.slot === i) ?? []
              const tests = work.filter((a) => a.test).length
              return (
                <p key={i} className="fine">
                  {d.node || tr('本机')} · GPU {d.ordinal} ·{' '}
                  {tr('研究 {0} · 验证 {1}', work.length - tests, tests)}
                </p>
              )
            })}
          </div>
        )}
        <p className="research-goal">{spec.goal}</p>
        <p className="fine">
          {source ? datasetName(source) : spec.settings.dataset} · <Portfolio settings={spec.settings} />
        </p>
        <ResearchDates windows={spec.windows} />
        {finished && (
          <div className="research-outcome">
            <span className={record.state === 'error' ? 'error-text' : ''}>
              {serviceText(record.message)}
            </span>
            <p className="fine">
              {tr(
                'API 调用 {0}/{1} · 有效候选 {2}/{3}',
                record.calls,
                spec.engine === 'alphagpt' ? 0 : spec.rounds,
                rows.filter((r) => r.score != null).length,
                rows.length,
              )}
            </p>
            {record.state === 'done' && (
              <p className="row">
                {passed ? <CheckCircle2 size={15} /> : <Info size={15} />}
                {spec.maxDrawdown != null
                  ? tr('通过指标和回撤筛选的策略数 · {0}', passed)
                  : passed
                    ? tr('{0} 个入围因子的 {1} 在三期均为正', passed, metricLabels[spec.objective])
                    : tr('没有入围因子通过三期正值筛选')}
              </p>
            )}
          </div>
        )}
      </section>
      {!!steps.length && (
        <>
          <SelectField
            label={tr('研究结果')}
            value={selected}
            onValueChange={setSelection}
            options={[
              ...(leaders.length ? [{ value: 'final', label: tr('入围因子 · {0}', leaders.length) }] : []),
              ...steps
                .map((s) => ({
                  value: String(s.number),
                  label: tr('第 {0} 轮 · {1} 个候选', s.number, s.rows.length),
                }))
                .reverse(),
            ]}
          />
          {isFinal ? (
            <p className="fine">
              {tr(
                '按两个研究期中较低的 {0} 排名。留出期仅验证，不参与调优。历史表现不保证未来收益。',
                metricLabels[spec.objective],
              )}
            </p>
          ) : (
            step && (
              <div className="research-hypothesis">
                {step.focus?.length ? <p>AlphaGPT · {step.focus.join(' / ')}</p> : null}
                {step.updated != null && (
                  <p className="fine">
                    {step.updated ? tr('已更新本地模型') : tr('有效分数差异不足，跳过更新')}
                  </p>
                )}
                {step.hypothesis && <p>{step.hypothesis}</p>}
                {record.decisions[step.number - 1] != null && (
                  <p className="fine">
                    {record.decisions[step.number - 1]
                      ? tr('本轮提高了研究期最佳分数')
                      : tr('本轮未提高研究期最佳分数')}
                  </p>
                )}
              </div>
            )
          )}
          {(isFinal ? leaders : (step?.rows ?? [])).map((row, i) => (
            <FactorCard
              key={row.id}
              row={row}
              rank={isFinal ? i + 1 : undefined}
              optimize={optimize}
              record={record}
              open={open}
            />
          ))}
        </>
      )}
    </>
  )
}
