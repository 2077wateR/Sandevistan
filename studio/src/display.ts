import { locale, tr } from './i18n.ts'
import type { Config, Dataset, Template } from './model.ts'
import { catalogText as known } from './serviceText.ts'

// Only translate labels from Studio's own catalogs. Keep CSV names, formulas,
// user-defined labels and stored report/strategy data in their original form.
export function datasetName(data: Dataset) {
  return data.provider || data.id === 'daily' || data.id === 'demo' ? known(data.name) : data.name
}

// Price snapshots can share both their name and date range. Never rewrite the stored name.
export function datasetVersion(data: Dataset, choices: Dataset[]) {
  const suffix = data.id.slice(-8)
  return choices.some((d) => d.id !== data.id && d.id.endsWith(suffix)) ? data.id : suffix
}

export function datasetLabel(data: Dataset, choices: Dataset[], showCount = false) {
  const name = datasetName(data)
  const others = choices.filter((d) => d.id !== data.id && datasetName(d) === name)
  if (!showCount && !others.length) return name
  const label = tr('{0}　·　{1} 个标的', name, data.count.toLocaleString(locale))
  return others.some((d) => d.count === data.count) ? label + ' · #' + datasetVersion(data, others) : label
}

const examples = new Set([
  '量价反转策略',
  '双均线动量',
  '低波动策略',
  'MACD 趋势',
  'RSI 反转',
  '价格动量',
  '双均线金叉死叉',
  'MACD 金叉死叉',
])

export function templateName(name: string) {
  return examples.has(name) ? known(name) : name
}

export function strategyName(strategy: Pick<Config, 'name' | 'code'>) {
  return strategy.code.startsWith('# ') ? templateName(strategy.name) : strategy.name
}

export function nodeName(name: string | null) {
  if (!name) return tr('本机')
  return name
    .split(' + ')
    .map((part) => (part === '本机' ? tr('本机') : part))
    .join(' + ')
}

export function templateCode(code: string, templates: Template[]) {
  if (locale === 'zh-CN' || !templates.some((t) => t.code === code)) return code
  return code.replace(/^# .+$/gm, known)
}

export const description = (text: string) => known(text)
