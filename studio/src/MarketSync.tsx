import { useEffect, useRef, useState, type ReactNode } from 'react'
import { CloudUpload, Database, RefreshCw, ShieldCheck, Trash2 } from 'lucide-react'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { Button } from './prism/shared/arc/free/button/button'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Progress } from './prism/shared/arc/free/progress/progress'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from './prism/shared/dashboardcn/primitives/table'
import { datasetLabel } from './display.ts'
import { locale, tr } from './i18n.ts'
import { serviceText } from './serviceText.ts'
import {
  api,
  byteSize,
  confirmPlatform,
  message,
  needsPassword,
  platformName,
  type NodeConfig,
} from './model.ts'
import { Actions, ConfirmDelete, IconButton, Modal, SelectField } from './ui.tsx'
import type { Replica, SyncAction, SyncControl, SyncItem } from './useMarketSync.ts'
import './marketSync.css'

type Request = { action: SyncAction; nodes: NodeConfig[]; dataset: string; stamp?: string }

function statusLabel(copy?: Replica, item?: SyncItem, action?: SyncAction) {
  switch (item?.state) {
    case 'failed':
      return tr('操作失败')
    case 'cancelled':
      return tr('已取消')
    case 'waiting':
      return tr('等待处理')
    case 'checking':
      return tr('正在连接')
    case 'running':
      return action === 'clear' ? tr('正在清除') : action === 'verify' ? tr('正在校验') : tr('正在同步')
  }
  if (copy?.state === 'invalid') return tr('需重新同步')
  if (copy?.state === 'stale') return tr('需更新')
  if (copy?.state === 'ready') return tr('已同步')
  return tr('未同步')
}

function SmallButton({
  children,
  disabled,
  click,
  primary = false,
  label,
}: {
  children: ReactNode
  disabled: boolean
  click: () => void
  primary?: boolean
  label?: string
}) {
  return (
    <Button
      type="button"
      size="sm"
      variant={primary ? 'primary' : 'secondary'}
      aria-label={label}
      className={'arc-ui studio-control button compact' + (primary ? ' primary' : '')}
      disabled={disabled}
      onClick={click}
    >
      {children}
    </Button>
  )
}

async function postOperation({ action, nodes, dataset, stamp }: Request) {
  await api('market-sync', {
    action,
    confirmAction: action,
    dataset,
    stamp,
    targets: nodes.map((n) => ({
      id: n.id,
      confirmHost: n.host,
      confirmPort: n.port,
      ...confirmPlatform(n),
    })),
  })
}

function syncSummary(source?: NonNullable<SyncControl['data']>['source']) {
  return (
    source && (
      <>
        <span>
          {source.start} – {source.end}
        </span>
        <span>{tr('共 {0} 个交易日', source.days.toLocaleString(locale))}</span>
        <span>{tr('每台 {0}', byteSize(source.size))}</span>
      </>
    )
  )
}

function SyncDialog({
  request,
  control,
  close,
  done,
}: {
  request: Request
  control: SyncControl
  close: () => void
  done: () => void
}) {
  const [posting, setPosting] = useState(false)
  const [issue, setIssue] = useState('')
  const source = control.data?.source
  if (!source || request.dataset !== source.id || request.stamp !== source.stamp) return null
  const label = datasetLabel(source, control.datasets, true)
  const start = async () => {
    if (posting) return
    setPosting(true)
    setIssue('')
    try {
      await postOperation(request)
      done()
      control.refresh()
    } catch (e) {
      setIssue(message(e))
    } finally {
      setPosting(false)
    }
  }
  return (
    <Modal
      title={request.action === 'verify' ? tr('校验行情副本') : tr('确认同步行情')}
      icon={Database}
      close={close}
      busy={posting}
    >
      <div className="modal-body">
        <div className="sync-source">
          <strong>{label}</strong>
          {syncSummary(source)}
        </div>
        <ul className="sync-targets">
          {request.nodes.map((node) => (
            <li key={node.id}>
              <strong>{node.name}</strong>{' '}
              <code>
                {node.host} · {node.port} · {platformName(node)}
              </code>
            </li>
          ))}
        </ul>
        <p>{tr('将通过 SSH 检测显卡并校验运行包，缺失时自动创建。')}</p>
        {request.action === 'verify' ? (
          <p>{tr('按 SHA-256 校验远端数据块，不上传行情正文。')}</p>
        ) : (
          <p>
            {tr(
              '仅同步到可信节点。每日行情、标的顺序、交易日、收益和交易掩码将保留到手动清除。更新时只传缺失或变化的部分。',
            )}
          </p>
        )}
        {request.action === 'sync' && request.dataset.startsWith('csv-') && (
          <p>{tr('只同步对齐后的日线数据，原始 CSV、Parquet 文件和标的详情保留在本机。')}</p>
        )}
        {issue && <Alert className="arc-ui studio-control studio-alert" tone="danger" title={issue} />}
      </div>
      <Actions close={close} busy={posting}>
        <Button
          type="button"
          variant="primary"
          className="arc-ui studio-control button primary"
          disabled={posting}
          onClick={start}
        >
          {request.action === 'verify' ? tr('开始校验') : tr('开始同步 · {0} 台', request.nodes.length)}
        </Button>
      </Actions>
    </Modal>
  )
}

export function RunMarketStatus({ control, checking }: { control: SyncControl; checking: boolean }) {
  const { data, missing, multi, loading, syncing, replicaIssue, error, refresh } = control
  const [request, ask] = useState<Request | null>(null)
  const source = data?.source
  const task = data?.task
  const close = () => ask(null)
  const issue = replicaIssue || error
  const warning = useRef<HTMLDivElement>(null)
  const wasBusy = useRef(false)
  useEffect(() => {
    // A failed check replaces the now-disabled submit button as the next step.
    if (wasBusy.current && issue && !checking && !syncing) warning.current?.focus()
    wasBusy.current = checking || syncing
  }, [checking, syncing, issue])
  if (checking && multi) return <p role="status">{tr('正在核验各主机的行情…')}</p>
  if (loading) return <p role="status">{tr('正在读取同步记录…')}</p>
  if (syncing && task && source) {
    const items = control.eligible.flatMap((n) => task.items[n.id] ?? [])
    const label = tr('正在处理 {0} 台节点，可离开此页', items.length)
    return (
      <div role="status">
        <p>{label}</p>
        {task.action !== 'clear' && (
          <Progress
            label={label}
            value={items.reduce((sum, i) => sum + i.done, 0)}
            max={source.size * items.length}
          />
        )}
      </div>
    )
  }
  if (issue) {
    const details = missing.flatMap((n) => {
      const item = task && task.dataset === source?.id && task.items[n.id]
      return item && item.state === 'failed' && item.error ? [n.name + ' · ' + serviceText(item.error)] : []
    })
    return (
      <div className="run-market" ref={warning} tabIndex={-1}>
        <Alert className="arc-ui studio-control studio-alert" tone="danger" title={issue}>
          {details.map((detail, i) => (
            <p key={i}>{detail}</p>
          ))}
        </Alert>
        <div className="sync-actions">
          {source && missing.length > 0 && (
            <SmallButton
              primary
              disabled={!!task?.running || missing.some(needsPassword)}
              click={() => ask({ action: 'sync', nodes: missing, dataset: source.id, stamp: source.stamp })}
            >
              <CloudUpload size={15} />
              {tr('同步行情 · {0} 台', missing.length)}
            </SmallButton>
          )}
          <SmallButton disabled={false} click={refresh}>
            <RefreshCw size={15} />
            {tr('重新检查')}
          </SmallButton>
        </div>
        {task?.running && <p role="status">{tr('另一份行情正在处理，完成后可操作当前行情。')}</p>}
        {request && <SyncDialog request={request} control={control} close={close} done={close} />}
      </div>
    )
  }
  return multi ? <p role="status">{tr('确认后将只读核验各主机的行情，全部就绪后才开始计算。')}</p> : null
}

export function MarketSync({ control }: { control: SyncControl }) {
  const { data, datasets, selected, selectDataset, eligible, error, loading, refresh } = control
  const [ids, setIds] = useState<string[]>([])
  const [request, ask] = useState<Request | null>(null)
  const [posting, setPosting] = useState(false)
  const [issue, setIssue] = useState('')
  const taskDataset = data?.task?.dataset
  const other = taskDataset && taskDataset !== selected?.id ? taskDataset : null
  const task = other ? null : data?.task
  const source = data?.source
  const busy = posting || !!data?.task?.running || loading
  const changeDataset = (id: string) => {
    setIds([])
    setIssue('')
    selectDataset(id)
  }
  const available = eligible.filter((node) => !needsPassword(node))
  const picked = available.filter((node) => ids.includes(node.id))
  const targets = picked.length ? picked : available
  const askFor = (action: SyncAction, nodes: NodeConfig[]) => {
    if (!selected || busy) return
    setIssue('')
    ask({ action, nodes, dataset: selected.id, stamp: source?.stamp })
  }
  const clear = async () => {
    if (!request || request.action !== 'clear' || request.dataset !== selected?.id) return
    await postOperation(request)
    ask(null)
    setIds([])
    refresh()
  }
  const cancel = async () => {
    if (!task || posting) return
    setPosting(true)
    setIssue('')
    try {
      await api('market-sync/cancel', { id: task.id })
      refresh()
    } catch (e) {
      setIssue(message(e))
    } finally {
      setPosting(false)
    }
  }
  const close = () => {
    ask(null)
    setIssue('')
  }
  const notice = error || (!request && issue) || (data?.error && serviceText(data.error))
  const failed = task && Object.values(task.items).filter((i) => i.state === 'failed').length
  const label = selected ? datasetLabel(source ?? selected, datasets, true) : ''
  const summary = syncSummary(source)
  return (
    <section className="panel page-section daily-sync" aria-label={tr('行情预同步')}>
      <div className="panel-head">
        <h2>
          <Database />
          {tr('行情预同步')}
        </h2>
        <div className="row end">
          <IconButton
            label={tr('刷新同步记录')}
            disabled={busy}
            icon={RefreshCw}
            onClick={() => {
              setIssue('')
              refresh()
            }}
          />
          {other && data?.task?.running ? (
            <SmallButton disabled={posting} click={() => changeDataset(other)}>
              {tr('查看进行中的任务')}
            </SmallButton>
          ) : task?.running ? (
            <SmallButton disabled={posting || task.cancelled || task.action === 'clear'} click={cancel}>
              {tr('取消操作')}
            </SmallButton>
          ) : (
            <SmallButton
              primary
              disabled={busy || !source || !targets.length}
              click={() => askFor('sync', targets)}
            >
              <CloudUpload size={15} />
              {picked.length ? tr('同步所选 · {0}', picked.length) : tr('同步全部 · {0}', targets.length)}
            </SmallButton>
          )}
        </div>
      </div>
      <div className="sync-selection">
        <SelectField
          className="sync-selector"
          contentClassName="sync-menu"
          label={tr('选择同步行情')}
          value={selected?.id ?? ''}
          displayLabel={label}
          placeholder={tr('选择同步行情')}
          disabled={posting || !!request || !datasets.length}
          options={datasets.map((d) => ({
            value: d.id,
            label: datasetLabel(d, datasets, true) + ' · ' + d.start + ' – ' + d.end,
          }))}
          onValueChange={changeDataset}
        />
        <div className="sync-source" aria-live="polite">
          {summary}
        </div>
      </div>
      {notice && <Alert className="arc-ui studio-control studio-alert" tone="warning" title={notice} />}
      <p className="sync-note" role="status">
        {loading
          ? tr('正在读取同步记录…')
          : other && data?.task?.running
            ? tr('另一份行情正在处理，完成后可操作当前行情。')
            : task?.running
              ? tr('正在处理 {0} 台节点，可离开此页', Object.keys(task.items).length)
              : failed
                ? tr('{0} 台节点操作失败，请查看下方原因', failed)
                : tr(
                    '这里只显示自动准备节点的本机记录。多卡运行前须同步当前行情，临时缓存与行情副本分开管理。',
                  )}
      </p>
      <Table className="sync-table" aria-label={tr('节点行情副本')}>
        <TableHeader>
          <TableRow>
            <TableHead scope="col">{tr('远程节点')}</TableHead>
            <TableHead scope="col">{tr('副本状态')}</TableHead>
            <TableHead scope="col">{tr('最近校验')}</TableHead>
            <TableHead scope="col">{tr('操作')}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {eligible.map((node) => {
            const copy = data?.copies[node.id]
            const item = task?.items[node.id]
            const active = item?.state === 'running'
            const unavailable = busy || !!error || needsPassword(node)
            const label = statusLabel(copy, item, task?.action)
            return (
              <TableRow key={node.id}>
                <TableHead scope="row">
                  <div className="arc-ui studio-control sync-pick">
                    <Checkbox
                      label={node.name}
                      aria-label={tr('选择同步节点 {0}', node.name)}
                      checked={picked.includes(node)}
                      disabled={unavailable || !source}
                      onCheckedChange={(v) =>
                        setIds((old) => (v === true ? [...old, node.id] : old.filter((id) => id !== node.id)))
                      }
                    />
                  </div>
                </TableHead>
                <TableCell data-label={tr('副本状态')}>
                  {active && source && task?.action !== 'clear' ? (
                    <div className="arc-ui studio-control">
                      <Progress label={label} value={item.done} max={source.size} />
                    </div>
                  ) : (
                    <span
                      className="sync-state"
                      data-state={item?.state === 'failed' ? 'failed' : copy?.state}
                    >
                      {loading ? '…' : error ? '—' : label}
                    </span>
                  )}
                  {item?.error ? (
                    <small className="danger-text">{serviceText(item.error)}</small>
                  ) : needsPassword(node) ? (
                    <small>{tr('需填写密码')}</small>
                  ) : item && task?.action === 'sync' && (active || item.state === 'done') ? (
                    <small>{tr('本次上传 {0}', byteSize(item.uploaded))}</small>
                  ) : copy?.size ? (
                    <small>{byteSize(copy.size)}</small>
                  ) : null}
                </TableCell>
                <TableCell data-label={tr('最近校验')}>
                  {copy?.checked ? (
                    <time dateTime={new Date(copy.checked * 1000).toISOString()}>
                      {new Date(copy.checked * 1000).toLocaleString(locale, {
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </time>
                  ) : (
                    '—'
                  )}
                  {copy?.version && <small>{tr('版本 {0}', copy.version.slice(0, 8))}</small>}
                </TableCell>
                <TableCell>
                  <div className="sync-actions">
                    <SmallButton
                      label={tr('同步 {0}', node.name)}
                      disabled={unavailable || !source}
                      click={() => askFor('sync', [node])}
                    >
                      {copy ? tr('更新副本') : tr('立即同步')}
                    </SmallButton>
                    <SmallButton
                      label={tr('校验 {0}', node.name)}
                      disabled={unavailable || !source}
                      click={() => askFor('verify', [node])}
                    >
                      <ShieldCheck size={15} />
                      {tr('校验')}
                    </SmallButton>
                    <IconButton
                      icon={Trash2}
                      label={tr('清除 {0} 的行情副本', node.name)}
                      disabled={unavailable || !selected}
                      className="danger-text"
                      onClick={() => askFor('clear', [node])}
                    />
                  </div>
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
      {request &&
        (request.action === 'clear' ? (
          <ConfirmDelete
            title={tr('清除远端行情副本')}
            confirmLabel={tr('确认清除')}
            close={close}
            remove={clear}
            detail={tr(
              '只清除此节点上「{0}」的副本。其他行情、本机数据、回测报告和临时缓存不受影响。',
              label,
            )}
          >
            <code className="param-summary">
              {request.nodes[0].name} · {request.nodes[0].host} · {request.nodes[0].port}
            </code>
          </ConfirmDelete>
        ) : (
          <SyncDialog
            request={request}
            control={control}
            close={close}
            done={() => {
              close()
              setIds([])
            }}
          />
        ))}
    </section>
  )
}
