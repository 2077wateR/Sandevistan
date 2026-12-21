import { locale } from './i18n.ts'
import {
  type Config,
  type Choice,
  confirmPlatform,
  type DateWindow,
  type GPU,
  type Job,
  type Metrics,
  metricLabels,
} from './model.ts'

export const objectives = ['rank_ic_mean', 'ic_mean', 'rank_icir', 'sharpe'] as const
export type Objective = (typeof objectives)[number]
export const objectiveOptions = () => objectives.map((value) => ({ value, label: metricLabels[value] }))

export type Runtime = { version: string; ready: boolean; installing: boolean; failed: boolean }
export type ResearchSettings = Omit<Config, 'name' | 'code' | 'axes' | 'extraRanges'>
export type ResearchPreview = {
  windows: [DateWindow, DateWindow, DateWindow]
  fields: string[]
  warmup: number
  count: number
}
export type TaskLink = { kind: 'research' | 'backtest'; id: string }
export type TaskReference = TaskLink & { factor?: string }
export type ResearchTool = {
  name: 'run_research'
  draft: MiningDraft
  requestedCards: number
  reference?: TaskReference
}
export type BacktestTool = {
  name: 'run_backtest' | 'run_grid_search'
  config: Config
  count: number
  requestedCards: number
}
export const skillNames = ['rd-agent', 'backtest', 'workspace'] as const
export type SkillName = (typeof skillNames)[number]
export type ChatTool =
  | ResearchTool
  | BacktestTool
  | { name: 'list_skills'; skills: SkillName[] }
  | { name: 'get_backtest_result'; reportId?: string; reportPeriod?: 1 | 2 }
  | {
      name:
        | 'list_datasets'
        | 'list_devices'
        | 'get_current_strategy'
        | 'compare_strategies'
        | 'list_research'
        | 'cancel_task'
    }
export type MiningDraft = {
  baseline?: Pick<Config, 'code' | 'axes'>
  maxDrawdown?: number
  goal: string
  settings: ResearchSettings
  objective: Objective
  rounds: number
  batch: number
  keep: number
}
export type MiningIndex = {
  runtime: Runtime
  active: Job | null
  history: { id: string; time: string; goal: string; model: string; state: Job['state'] }[]
}
export type Factor = {
  origin?: string
  id: string
  name: string
  code: string
  reason: string
  error?: string
  score?: number
  metrics?: [Metrics, Metrics]
  test?: Metrics
  runId?: string
  passed?: boolean
  validationError?: string
}
export type Notebook = {
  id: string
  time: string
  model: string
  devices?: { node: string | null; ordinal: number }[]
  assignments?: { slot: number; id: string; test: boolean; device: string; seconds: number }[]
  ordinal: number
  version: string
  calls: number
  state: Job['state']
  message: string
  spec: ResearchPreview & MiningDraft & { language: string; engine?: string }
  steps: { number: number; hypothesis: string; updated?: boolean; focus?: string[]; rows: Factor[] }[]
  shortlist: string[]
  decisions: boolean[]
}

export const cardKey = (gpu: GPU) => gpu.uuid || String(gpu.index)

export function miningPayload(draft: MiningDraft, gpu: GPU, version: string, extras: Choice[] = []) {
  const { settings, goal, objective, rounds, batch, keep } = draft
  const { dataset, start, end, mode, topK, rebalance, feeBps } = settings
  return {
    dataset,
    start,
    end,
    mode,
    topK,
    longPct: settings.longPct,
    shortPct: settings.shortPct,
    rebalance,
    feeBps,
    goal: goal.trim(),
    baseline: draft.baseline,
    maxDrawdown: draft.maxDrawdown,
    objective,
    rounds,
    batch,
    keep,
    ...(extras.length
      ? {
          devices: extras.map(({ node, gpu }) => ({
            ordinal: gpu.index,
            uuid: gpu.uuid,
            ...(node
              ? {
                  node: node.id,
                  confirmHost: node.host,
                  confirmPort: node.port,
                  ...confirmPlatform(node),
                  confirmPackage: dataset,
                  confirmMining: dataset,
                }
              : {}),
          })),
        }
      : {}),
    ordinal: gpu.index,
    uuid: gpu.uuid,
    version,
    locale,
  }
}

export function factorStrategy(record: Notebook, row: Factor): Config {
  const { settings, windows } = record.spec
  // Match the saved report and keep the untouched validation period as the main period.
  return {
    ...settings,
    name: row.name,
    code: row.code,
    axes: [],
    ...windows[2],
    extraRanges: windows.slice(0, 2),
  }
}
