import { expect, type Page } from '@playwright/test'

export async function choose(p: Page, label: string, option: string | RegExp) {
  const trigger = p.getByRole('combobox', { name: label, exact: true })
  await trigger.click()
  const menu = p.getByRole('listbox')
  await menu.getByRole('option', { name: option, exact: typeof option === 'string' }).click()
  await expect(menu).toBeHidden()
}
