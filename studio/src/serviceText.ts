import { formatMessage, listSeparator, locale, tr } from './i18n.ts'
import { serviceMessages } from './serviceMessages.ts'

type Source = keyof typeof serviceMessages
const keys = Object.keys(serviceMessages) as Source[]

// The local API (including older workers) returns Chinese sentences, not message IDs.
// Match only complete documented messages. Captures stay literal, including paths,
// parameter names, braces and dollar signs. No input is compiled as a pattern.
const templates = keys
  .filter((key) => key.includes('{0}'))
  .map((key) => ({
    key,
    literals: key.split(/\{\d+\}/),
  }))

function extract(text: string, parts: string[]) {
  const end = parts.length - 1
  if (!text.startsWith(parts[0]) || !text.endsWith(parts[end])) return
  let start = parts[0].length
  const values: string[] = []
  for (let i = 1; i <= end; i++) {
    const next = i === end ? text.length - parts[i].length : text.indexOf(parts[i], start)
    if (next < start) return
    values.push(text.slice(start, next))
    start = next + parts[i].length
  }
  return values
}

export function catalogText(text: string) {
  return Object.hasOwn(serviceMessages, text)
    ? formatMessage(text, serviceMessages[text as Source], [])
    : text
}

// Some server messages wrap another diagnostic, e.g. "Line 2 · Undefined name …".
// Never run this on arbitrary DOM text, strategy code or external model replies.
export function serviceText(text: string, depth = 0): string {
  if (text === '未连接本机工作台服务' || text === '请求失败' || text === '操作失败，请重试') return tr(text)
  if (locale === 'zh-CN' || !text || depth > 4) return text
  if (Object.hasOwn(serviceMessages, text)) return catalogText(text)
  if (!/\p{Script=Han}/u.test(text)) return text
  for (const { key, literals } of templates) {
    const values = extract(text, literals)
    if (!values) continue
    const args = values.map((value, i) => {
      if (key.startsWith('找不到远端目录') || (key.startsWith('《') && i === 0)) return value
      if (key.startsWith('数据缺少字段') || (key.startsWith('{0}按') && i === 5))
        return value.replaceAll('、', listSeparator())
      return serviceText(value, depth + 1)
    })
    return formatMessage(key, serviceMessages[key], args)
  }
  return text
}

export function localAnswer(text: string) {
  if (locale === 'zh-CN') return text
  return text
    .split('\n')
    .map((line) => {
      const operator = /^([a-z_0-9]+ · )(.+)$/i.exec(line)
      return operator ? operator[1] + catalogText(operator[2]) : serviceText(line)
    })
    .join('\n')
}
