import { messages } from './messages.ts'

export const languages = [
  { value: 'zh-CN', label: '简体中文' },
  { value: 'en-US', label: 'English' },
  { value: 'ko-KR', label: '한국어' },
  { value: 'ja-JP', label: '日本語' },
] as const
export type Locale = (typeof languages)[number]['value']
const column = { 'en-US': 0, 'ko-KR': 1, 'ja-JP': 2 } as const
const storageKey = 'sdv-language'
const fallback = 'zh-CN'

function validLocale(value: string | null): Locale {
  return languages.find((l) => l.value === value)?.value ?? fallback
}

function initialLocale() {
  try {
    return validLocale(localStorage.getItem(storageKey))
  } catch {
    return fallback
  }
}

// A single snapshot feeds React, editor callbacks, CSV exports and validated form messages.
export let locale = initialLocale()
const listeners = new Set<() => void>()
export const getLocale = () => locale
export const listSeparator = () => (locale === 'zh-CN' || locale === 'ja-JP' ? '、' : ', ')
function update(next: Locale) {
  if (next === locale) return
  locale = next
  listeners.forEach((listener) => listener())
}
function onStorage(event: StorageEvent) {
  if (event.key === storageKey || event.key === null) update(validLocale(event.newValue))
}
export function subscribeLanguage(listener: () => void) {
  if (!listeners.size) window.addEventListener('storage', onStorage)
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
    if (!listeners.size) window.removeEventListener('storage', onStorage)
  }
}
export function setLanguage(value: string) {
  update(validLocale(value))
  try {
    localStorage.setItem(storageKey, locale)
    return true
  } catch {
    return false
  }
}

type Param = string | number | undefined
type Translation = readonly [en: string, ko: string, ja: string]

// Numbered fields let translators reorder values. English {0:s} pluralizes regular nouns.
// Substitute once, so a user-supplied name containing braces is always literal text.
export function formatMessage(source: string, translations: Translation, args: Param[]) {
  const text = locale === fallback ? source : translations[column[locale]]
  if (!args.length) return text
  return text.replace(/\{(\d+)(:s)?\}/g, (_, index, plural) => {
    const value = args[Number(index)]
    return plural ? (Number(value) === 1 ? '' : 's') : String(value ?? '')
  })
}

export function tr(source: keyof typeof messages, ...args: Param[]) {
  return formatMessage(source, messages[source], args)
}
