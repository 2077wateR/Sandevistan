import { useId, useRef, useState, type FormEvent } from 'react'
import { createPortal } from 'react-dom'
import { Download, FileCheck2, FileSpreadsheet, FileUp, UploadCloud } from 'lucide-react'
import { tr } from './i18n.ts'
import { api, message, type Dataset } from './model.ts'
import { marketGroups } from './marketData.ts'
import { Modal, SelectField } from './ui.tsx'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Button } from './prism/shared/arc/free/button/button'
import { FileUpload, type FileUploadItem } from './prism/shared/arc/free/file-upload/file-upload'
import { Input } from './prism/shared/arc/free/input/input'
import './marketImport.css'

type Format = 'csv' | 'parquet'
type Imported = { imported: (d: Dataset) => void }
const maxBytes = 16 * 1024 * 1024

export function MarketImport({ imported }: Imported) {
  const [format, choose] = useState<Format>()
  return (
    <>
      <Button
        type="button"
        variant="secondary"
        className="arc-ui studio-control button"
        aria-haspopup="dialog"
        onClick={() => choose('csv')}
      >
        <FileSpreadsheet size={16} aria-hidden />
        {tr('添加 CSV')}
      </Button>
      <Button
        type="button"
        variant="secondary"
        className="arc-ui studio-control button"
        aria-haspopup="dialog"
        onClick={() => choose('parquet')}
      >
        <FileUp size={16} aria-hidden />
        {tr('添加 Parquet')}
      </Button>
      {format &&
        createPortal(
          <ImportDialog format={format} imported={imported} close={() => choose(undefined)} />,
          document.body,
        )}
    </>
  )
}

function ImportDialog({ format, imported, close }: Imported & { format: Format; close: () => void }) {
  const csv = format === 'csv'
  const title = csv ? tr('添加 CSV') : tr('添加 Parquet')
  const [file, setFile] = useState<FileUploadItem>()
  const [name, setName] = useState('')
  const [edited, setEdited] = useState(false)
  const [group, setGroup] = useState('auto')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const inputId = useId()
  const hintId = useId()
  const errorBox = useRef<HTMLDivElement>(null)
  const fileLabel = csv ? tr('选择本机 CSV') : tr('选择本机 Parquet')

  function choose(files: FileUploadItem[]) {
    const next = files[0]
    if (!next) return
    setFile(next)
    if (!edited) setName(next.file.name.replace(/\.(csv|parquet|parquest|pq)$/i, '').slice(0, 48))
    setError(fileError(next))
  }
  function fileError(item?: FileUploadItem) {
    if (!item || !item.file.size) return tr('请选择非空行情文件')
    if (item.file.size > maxBytes) return tr('文件超过 16 MiB，请缩小范围')
    if (item.error) return tr('请选择 {0} 格式的文件', csv ? 'CSV' : 'Parquet')
    return ''
  }
  function warn(text: string) {
    setError(text)
    requestAnimationFrame(() => errorBox.current?.focus())
  }
  async function submit(event: FormEvent) {
    event.preventDefault()
    // The compact entry point lives in the backtest settings form.
    event.stopPropagation()
    if (busy) return
    const issue = fileError(file)
    if (!file || issue) return warn(issue)
    if (!name.trim()) return warn(tr('请填写数据集名称'))
    setBusy(true)
    setError('')
    try {
      const data = await api<Dataset>('datasets', file.file, undefined, {
        'X-Filename': encodeURIComponent(name.trim()),
        'X-Format': format,
        'X-Market': group,
      })
      imported(data)
      close()
    } catch (e) {
      setBusy(false)
      warn(message(e))
    }
  }

  return (
    <Modal title={title} icon={FileUp} style="wide db-import" busy={busy} close={close}>
      <form onSubmit={submit} aria-label={title}>
        <div className="modal-body">
          <div className="arc-ui studio-control">
            <label className="sr-only" htmlFor={inputId}>
              {fileLabel}
            </label>
            <FileUpload
              multiple={false}
              accept={csv ? '.csv' : '.parquet,.parquest,.pq'}
              disabled={busy}
              maxSize={maxBytes}
              value={file ? [file] : []}
              onChange={choose}
              dropArea={{
                inputId,
                className: 'db-drop',
                content: (
                  <button data-focus type="button" aria-describedby={hintId} disabled={busy}>
                    {file && !file.error && file.file.size > 0 ? (
                      <FileCheck2 aria-hidden />
                    ) : (
                      <UploadCloud aria-hidden />
                    )}
                    <span>
                      <strong>{file?.file.name ?? fileLabel}</strong>
                      <small>{file ? tr('点击更换文件') : tr('点击选择或拖放到这里')}</small>
                    </span>
                  </button>
                ),
              }}
            />
          </div>
          <div className="db-import-options">
            <div className="arc-ui studio-control">
              <Input
                label={tr('数据集名称')}
                name="name"
                autoComplete="off"
                maxLength={48}
                value={name}
                disabled={busy}
                placeholder={tr('默认使用文件名')}
                onChange={(e) => {
                  setName(e.target.value)
                  setEdited(true)
                  setError('')
                }}
              />
            </div>
            <SelectField
              label={tr('市场分类')}
              value={group}
              name="market"
              disabled={busy}
              options={[{ value: 'auto', label: tr('自动识别') }, ...marketGroups()]}
              onValueChange={setGroup}
            />
          </div>
          <section className="db-schema" id={hintId}>
            <div>
              <h3>{tr('字段格式')}</h3>
              <a
                className="plain accent"
                href={'/api/datasets/example.' + format}
                download={'sample.' + format}
              >
                <Download size={14} aria-hidden />
                {tr('下载格式示例')}
              </a>
            </div>
            <p>
              {csv
                ? tr('UTF-8 编码，首行为表头，每行一条日线。')
                : tr('每行一条日线，date 可用日期类型或日期文本。')}
            </p>
            <dl>
              <dt>{tr('必填字段')}</dt>
              <dd>
                <code>date</code> YYYY-MM-DD
                <br />
                <code>code</code> {tr('文本代码，保留前导零')}
                <br />
                <code>close</code> {tr('收盘价，必须大于 0')}
              </dd>
              <dt>{tr('可选字段')}</dt>
              <dd>
                <code>open, high, low, volume, amount</code> {tr('非负数')}
                <br />
                <code>name, market</code> {tr('名称和市场，同一代码保持一致')}
              </dd>
            </dl>
            <p className="db-example">
              <code>
                {csv ? (
                  <>
                    date,code,close,volume
                    <br />
                    2025-01-02,000001.SZ,10.2,10000
                  </>
                ) : (
                  <>
                    date (Date) · code (String)
                    <br />
                    close (Float64) · volume (Int64)
                  </>
                )}
              </code>
            </p>
            <p>{tr('日期与代码组合不能重复。最多 20 万行、16 MiB，仅保存在本机。')}</p>
            <p>{tr('单只股票可入库。回测至少需要两个标的和三个交易日。')}</p>
          </section>
          {error && (
            <div ref={errorBox} tabIndex={-1}>
              <Alert className="arc-ui studio-control studio-alert" tone="danger" title={error} />
            </div>
          )}
        </div>
        <div className="actions">
          <Button
            type="button"
            variant="secondary"
            className="arc-ui studio-control button"
            disabled={busy}
            onClick={close}
          >
            {tr('取消')}
          </Button>
          <Button type="submit" className="arc-ui studio-control button primary" loading={busy}>
            {tr('提交导入')}
          </Button>
        </div>
      </form>
    </Modal>
  )
}
