import { useRef, useState, type FormEvent } from 'react'
import { FolderPlus, ListPlus, Pencil } from 'lucide-react'
import { tr } from './i18n.ts'
import { api, message, type Dataset } from './model.ts'
import { datasetLabel } from './display.ts'
import { type Stock } from './marketData.ts'
import { Modal, SelectField } from './ui.tsx'
import { Button } from './prism/shared/arc/free/button/button'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Input } from './prism/shared/arc/free/input/input'

export type SelectionTarget = { dataset: Dataset; codes: Set<string> }

export function saveMembers(source: Dataset, remove: string[]) {
  return api<Dataset>('datasets/save', { id: source.id, revision: source.revision, remove })
}

export function DatasetEditor({
  datasets,
  target,
  stocks,
  saved,
  close,
}: {
  datasets: Dataset[]
  target?: Dataset
  stocks?: Stock[]
  saved: (data: Dataset) => void
  close: () => void
}) {
  const choices = datasets.filter((d) => d.custom)
  const [id, setId] = useState(target?.id ?? (stocks ? choices[0]?.id : undefined) ?? 'new')
  const [name, setName] = useState(target?.name ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const errorBox = useRef<HTMLDivElement>(null)
  const editing = choices.find((d) => d.id === id)
  const naming = !stocks || id === 'new'
  const title = stocks ? tr('添加到数据集') : target ? tr('重命名数据集') : tr('新建数据集')
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    setError('')
    try {
      if (naming && !name.trim()) throw Error(tr('请填写数据集名称'))
      if (!editing && id !== 'new') throw Error(tr('数据集已被修改，请刷新后重试'))
      const result = await api<Dataset>('datasets/save', {
        id: editing?.id,
        revision: editing?.revision,
        name: naming ? name.trim() : undefined,
        add: stocks?.map(({ source, code }) => ({ source, code })),
      })
      close()
      saved(result)
    } catch (e) {
      setBusy(false)
      setError(message(e))
      requestAnimationFrame(() => errorBox.current?.focus())
    }
  }
  return (
    <Modal title={title} close={close} busy={busy} icon={stocks ? ListPlus : target ? Pencil : FolderPlus}>
      <form onSubmit={submit} aria-label={title}>
        <div className="modal-body">
          {stocks && choices.length > 0 && (
            <SelectField
              label={tr('目标数据集')}
              name="target"
              value={id}
              disabled={busy}
              options={[
                ...choices.map((d) => ({ value: d.id, label: datasetLabel(d, choices, true) })),
                { value: 'new', label: tr('新建数据集') },
              ]}
              onValueChange={(key) => {
                setId(key)
                setError('')
              }}
            />
          )}
          {naming && (
            <div className="arc-ui studio-control">
              <Input
                data-focus
                name="name"
                required
                label={tr('数据集名称')}
                maxLength={48}
                value={name}
                autoComplete="off"
                disabled={busy}
                placeholder={tr('例如，科技股观察池')}
                onChange={(e) => {
                  setName(e.target.value)
                  setError('')
                }}
              />
            </div>
          )}
          {stocks ? (
            <>
              <p>{tr('已选 {0} 只个股', stocks.length)}</p>
              <div className="db-stock-tags" tabIndex={0} role="region" aria-label={tr('已选个股')}>
                {stocks.map((s) => (
                  <code key={s.code}>{s.code}</code>
                ))}
              </div>
              <p className="subtle">
                {tr('保存独立的日线副本。跨市场按日期并集对齐，缺失值不填充，价格不换汇。')}
              </p>
            </>
          ) : (
            !target && (
              <p className="subtle">{tr('创建后可以从个股库添加股票。回测至少需要两个标的和三个交易日。')}</p>
            )
          )}
          {error && (
            <div ref={errorBox} tabIndex={-1}>
              <Alert className="arc-ui studio-control studio-alert" tone="danger" title={error} />
            </div>
          )}
        </div>
        <div className="actions">
          <Button
            type="button"
            className="arc-ui studio-control button"
            variant="secondary"
            disabled={busy}
            onClick={close}
          >
            {tr('取消')}
          </Button>
          <Button type="submit" className="arc-ui studio-control button primary" loading={busy}>
            {stocks ? tr('确认添加') : target ? tr('保存') : tr('创建数据集')}
          </Button>
        </div>
      </form>
    </Modal>
  )
}
