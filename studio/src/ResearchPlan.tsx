import { useEffect, useState } from 'react'
import { ArrowRight, FlaskConical, Settings2 } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import { Textarea } from './prism/shared/arc/free/textarea/textarea'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { NumberField } from './prism/shared/arc/free/number-field/number-field'
import { Loading, SelectField } from './ui.tsx'
import RangeCalendar from './RangeCalendar.tsx'
import './periods.css'
import { locale, tr } from './i18n.ts'
import { serviceText } from './serviceText.ts'
import { datasetLabel } from './display.ts'
import { api, message, metricLabels, pct, type Bootstrap, type Job } from './model.ts'
import {
  miningPayload,
  objectiveOptions,
  type MiningDraft,
  type Objective,
  type ResearchPreview,
  type ResearchTool,
  type Runtime,
} from './mining.ts'
import { Portfolio, ResearchDates } from './ResearchReport.tsx'
import { Disclosure, usePlanDevices } from './PlanControls.tsx'
import type { ToolControls } from './ChatTools.tsx'

// Keep number-field steppers, typed input and plan eligibility on the same RD-Agent limits.
const researchLimits = { rounds: [1, 20], batch: [1, 8], keep: [1, 10] } as const
type CountField = keyof typeof researchLimits
const countFields = Object.keys(researchLimits) as CountField[]

function validCount(key: CountField, value: number) {
  const [min, max] = researchLimits[key]
  return Number.isInteger(value) && value >= min && value <= max
}

export default function ResearchPlan({
  plan,
  update,
  info,
  tools,
  configure,
  started,
}: {
  plan: ResearchTool
  update: (draft: MiningDraft) => void
  info: Bootstrap
  tools: ToolControls
  configure: () => void
  started: (job: Job) => void
}) {
  const { ai, datasets } = info
  const { draft } = plan
  const { settings, goal, rounds, batch, keep, objective, baseline, maxDrawdown } = draft
  const { dataset, start, end } = settings
  const [runtime, setRuntime] = useState<Runtime>()
  const [attempt, retry] = useState(0)
  const [dates, setDates] = useState<{ id: string; preview?: ResearchPreview; issue?: string }>()
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const { gpu, extras, controls, ready, source, rejectMarket } = usePlanDevices(
    tools,
    info,
    settings,
    plan.requestedCards,
    Math.max(batch, keep),
    true,
    starting,
  )
  const id = JSON.stringify([dataset, start, end])
  const { preview, issue } = dates?.id === id ? dates : {}
  const patch = (values: Partial<MiningDraft>) => {
    setError('')
    update({ ...draft, ...values })
  }
  const budget = rounds * batch
  const limits = countFields.some((key) => !validCount(key, draft[key]))
  const budgetIssue = budget > 100 || keep > budget
  const riskIssue = maxDrawdown != null && (maxDrawdown < 0 || maxDrawdown > 1)
  const available = !!(
    runtime?.ready &&
    ai.model &&
    !ai.error &&
    ready &&
    preview &&
    goal.trim() &&
    !limits &&
    !budgetIssue &&
    !riskIssue &&
    !tools.job &&
    !starting
  )
  useEffect(() => {
    const controller = new AbortController()
    let timer: number
    async function load() {
      try {
        const status = await api<Runtime>('mining/runtime', undefined, controller.signal)
        if (controller.signal.aborted) return
        setRuntime(status)
        if (status.installing) timer = window.setTimeout(load, 1200)
      } catch (e) {
        if (!controller.signal.aborted) setError(message(e))
      }
    }
    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [attempt])
  useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      api<ResearchPreview>('mining/preview', { dataset, start, end }, controller.signal)
        .then((preview) => {
          if (!controller.signal.aborted) setDates({ id, preview })
        })
        .catch((e) => {
          if (!controller.signal.aborted) setDates({ id, issue: message(e) })
        })
    }, 120)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [dataset, start, end, id])
  async function install() {
    setError('')
    try {
      setRuntime(await api<Runtime>('mining/install', {}))
      retry((v) => v + 1)
    } catch (e) {
      setError(message(e))
    }
  }
  async function submit() {
    if (!available || !gpu) return
    setStarting(true)
    setError('')
    try {
      started(await api<Job>('mining', miningPayload(draft, gpu, ai.version, extras)))
    } catch (e) {
      if (!rejectMarket(e)) setError(message(e))
    } finally {
      setStarting(false)
    }
  }
  function numeric(key: CountField, name: string) {
    const [min, max] = researchLimits[key]
    return (
      <div className="arc-ui studio-control studio-number">
        <NumberField
          label={name}
          value={draft[key]}
          size="sm"
          min={min}
          max={max}
          scrub={false}
          locale={locale}
          limitHint={false}
          onValueChange={(value) => patch({ [key]: value })}
          validateDraft={(text) =>
            !/^\d+$/.test(text)
              ? tr('请输入整数')
              : !validCount(key, Number(text))
                ? tr('请输入 {0} 至 {1} 的数值', min, max)
                : ''
          }
        />
      </div>
    )
  }
  if (!runtime)
    return error ? (
      <div role="alert" className="error-text">
        {error}
        <Button
          type="button"
          variant="ghost"
          onClick={() => {
            setError('')
            retry((v) => v + 1)
          }}
        >
          {tr('重试')}
        </Button>
      </div>
    ) : (
      <Loading />
    )
  return (
    <form className="research-plan" aria-label={tr('研究计划')} onSubmit={(e) => e.preventDefault()}>
      <div className="research-line mining-provider">
        <div>
          <h2>
            <FlaskConical size={16} />
            RD-Agent <small>{runtime.version}</small>
          </h2>
          <p className="fine">{ai.model || tr('挖掘需要配置大模型 API')}</p>
        </div>
        <Button
          type="button"
          variant="secondary"
          className="arc-ui studio-control button compact"
          onClick={configure}
          disabled={starting}
        >
          <Settings2 size={15} />
          {tr('API 设置')}
        </Button>
      </div>
      {ai.error && (
        <p className="error-text" role="alert">
          {serviceText(ai.error)}
        </p>
      )}
      {!runtime.ready && (
        <div className="research-confirm">
          <p>{tr('首次使用需下载微软 RD-Agent 及依赖，安装在独立的 Python 环境。')}</p>
          {runtime.failed && (
            <p role="alert" className="error-text">
              {tr('安装未完成。请检查网络或在项目目录运行 python -m studio.setup_rdagent 查看原因。')}
            </p>
          )}
          <Button
            type="button"
            variant="secondary"
            className="arc-ui studio-control button active"
            disabled={runtime.installing}
            onClick={install}
          >
            {runtime.installing ? tr('正在安装 RD-Agent…') : tr('安装 RD-Agent')}
          </Button>
        </div>
      )}
      <div className="plan-summary">
        <p className="fine">{tr('研究目标')}</p>
        <p className="research-goal">{goal}</p>
        <p className="fine">{tr('回测按以下设置执行')}</p>
        <strong>{source ? datasetLabel(source, datasets) : tr('请选择可用的行情数据集')}</strong>
        <p>
          {start} – {end}
        </p>
        <p>
          {tr('{0} 轮，每轮 {1} 个候选，保留 {2} 个', rounds, batch, keep)} · {metricLabels[objective]}
        </p>
        <p className="fine">
          <Portfolio settings={settings} />
        </p>
        {maxDrawdown != null && <p>{tr('最大回撤上限 {0}', pct(maxDrawdown))}</p>}
        {baseline && (
          <Disclosure title={tr('参考策略将一并发送给模型')}>
            <pre>{baseline.code}</pre>
            {baseline.axes.map((a) => (
              <p key={a.name}>
                {a.name} = {a.values.join(', ')}
              </p>
            ))}
          </Disclosure>
        )}
      </div>
      <Disclosure title={tr('调整研究计划')} initial={limits || budgetIssue || riskIssue || !source}>
        <div className="arc-ui studio-control mining-question">
          <Textarea
            label={tr('研究目标')}
            rows={3}
            value={goal}
            maxLength={1200}
            required
            onChange={(e) => patch({ goal: e.target.value })}
          />
        </div>
        <div className="research-pair">
          <SelectField
            label={tr('数据集')}
            value={dataset}
            options={datasets.map((d) => ({ label: datasetLabel(d, datasets), value: d.id }))}
            onValueChange={(id) => {
              const next = datasets.find((d) => d.id === id)!
              patch({
                settings: {
                  ...settings,
                  dataset: id,
                  start: next.start,
                  end: next.end,
                  topK: Math.min(settings.topK, next.count),
                },
              })
            }}
          />
          <SelectField
            label={tr('优化指标')}
            value={objective}
            options={objectiveOptions()}
            onValueChange={(value) => patch({ objective: value as Objective })}
          />
        </div>
        {source && (
          <div className="period-editor mining-range">
            <span>{tr('研究与验证区间')}</span>
            <RangeCalendar
              name={tr('策略研究')}
              value={{ start, end }}
              source={source}
              change={(d) => patch({ settings: { ...settings, ...d } })}
            />
            {preview && <ResearchDates windows={preview.windows} />}
          </div>
        )}
        <div className="research-numbers">
          {numeric('rounds', tr('迭代轮数'))}
          {numeric('batch', tr('每轮候选'))}
          {numeric('keep', tr('入围数'))}
        </div>
        <div className="arc-ui studio-control gpu-check">
          <Checkbox
            label={tr('限制最大回撤')}
            checked={maxDrawdown != null}
            disabled={starting}
            onCheckedChange={(value) => patch({ maxDrawdown: value === true ? 0.2 : undefined })}
          />
        </div>
        {maxDrawdown != null && (
          <div className="arc-ui studio-control studio-number">
            <NumberField
              label={tr('最大回撤上限（%）')}
              value={Number((maxDrawdown * 100).toFixed(2))}
              size="sm"
              min={0}
              max={100}
              step={0.01}
              largeStep={1}
              locale={locale}
              scrub={false}
              limitHint={false}
              formatOptions={{ maximumFractionDigits: 2, useGrouping: false }}
              onValueChange={(v) => patch({ maxDrawdown: v / 100 })}
              validateDraft={(value) =>
                /^\d{1,3}(?:\.\d{1,2})?$/.test(value) && Number(value) <= 100
                  ? ''
                  : serviceText('最大回撤上限应在 0% 至 100% 之间')
              }
            />
          </div>
        )}
        <p className="fine">
          {tr(
            '按两个研究期中较低的 {0} 排名。留出期仅验证，不参与调优。历史表现不保证未来收益。',
            metricLabels[objective],
          )}
        </p>
      </Disclosure>
      {issue && (
        <p role="alert" className="error-text">
          {issue}
        </p>
      )}
      {limits && (
        <p role="alert" className="error-text">
          {serviceText('轮数、每轮候选数或入围数超出限制')}
        </p>
      )}
      {riskIssue && (
        <p role="alert" className="error-text">
          {serviceText('最大回撤上限应在 0% 至 100% 之间')}
        </p>
      )}
      {budgetIssue && (
        <p role="alert" className="error-text">
          {tr('最多研究 100 个候选，入围数不能超过候选总数')}
        </p>
      )}
      {controls}
      <div className="research-submit">
        {ai.model && ai.baseUrl && (
          <p className="fine">
            {tr(
              '开始后向 {0} 发送研究目标、字段名、组合设置、候选公式和研究期反馈。不向模型发送原始行情或留出期结果。',
              new URL(ai.baseUrl).host,
            )}
          </p>
        )}
        <div className="research-line">
          <span>{tr('最多 {0} 次 API 调用 · {1} 个候选', rounds, budget)}</span>
          <span className="fine">{tr('可能产生 API 费用')}</span>
        </div>
        {tools.job && <p role="status">{tr('已有任务运行中，请等待完成或取消')}</p>}
        {error && (
          <p role="alert" className="error-text">
            {error}
          </p>
        )}
        <Button
          type="button"
          onClick={(e) => {
            if (e.currentTarget.form?.reportValidity()) void submit()
          }}
          className="arc-ui studio-control button primary"
          loading={starting}
          disabled={!available}
        >
          {tr('开始研究')}
          <ArrowRight size={16} />
        </Button>
      </div>
    </form>
  )
}
