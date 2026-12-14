import { useState, type ReactElement } from 'react'
import { FormField } from './prism/shared/arc/free/form-field/form-field'
import { locale, tr } from './i18n.ts'

// Use the browser's constraints without its transient (and OS-localized) bubble.
export function validateFields(form: HTMLFormElement, problem?: string) {
  const valid = form.checkValidity()
  if (valid && !problem) return true
  requestAnimationFrame(() => {
    const target = form.querySelector<HTMLInputElement>(
      valid ? 'input[aria-invalid="true"]' : 'input:invalid',
    )
    target?.focus()
    target?.closest('.validated-field')?.scrollIntoView({ block: 'nearest' })
  })
  return false
}

// Keep the constraint, so a language change in another tab also updates visible errors.
function fieldProblem({ validity, min, max, validationMessage }: HTMLInputElement) {
  if (validity.valid) return
  if (validity.badInput) return { describe: () => tr('请输入有效数字') }
  if (validity.valueMissing || validity.patternMismatch) {
    return {
      describe: (label: string) =>
        tr('请填写{0}', locale === 'zh-CN' && /^[A-Za-z]/.test(label) ? ' ' + label : label),
    }
  }
  if (validity.rangeUnderflow || validity.rangeOverflow)
    return { describe: () => tr('请输入 {0} 至 {1} 的数值', min, max) }
  if (validity.stepMismatch) return { describe: () => tr('请输入整数') }
  return { describe: () => validationMessage }
}

export function ValidatedField({
  label,
  inline,
  children,
  error,
}: {
  label: string
  inline?: boolean
  children: ReactElement
  error?: string
}) {
  const [problem, setProblem] = useState<ReturnType<typeof fieldProblem>>()
  const check = (el: EventTarget) => {
    if (el instanceof HTMLInputElement) setProblem(fieldProblem(el))
  }
  return (
    <FormField
      label={label}
      className={'arc-ui studio-control field validated-field' + (inline ? ' inline' : '')}
      error={problem?.describe(label) || error}
      onInvalid={(e) => check(e.target)}
      onInput={(e) => {
        if (problem) check(e.target)
      }}
    >
      {children}
    </FormField>
  )
}
