import { serviceText } from './serviceText.ts'
import { locale, tr } from './i18n.ts'
import { lazy, Suspense, useState } from 'react'
import {
  Activity,
  Check,
  CircleAlert,
  Gpu,
  HardDrive,
  LockKeyhole,
  Monitor,
  Network,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  Thermometer,
  Trash2,
  Unplug,
  Zap,
} from 'lucide-react'
import {
  api,
  autoPrepare,
  confirmPlatform,
  platformName,
  type Devices,
  type NodeConfig,
  type GPU,
  type Choice,
  keyOf,
  needsPassword,
  message,
  cardName,
} from './model.ts'
import { GpuCheck, GpuMode, type Picker } from './GpuPicker.tsx'
import { useGpuMetrics } from './useGpuMetrics.ts'
import { MarketSync } from './MarketSync.tsx'
import type { SyncControl } from './useMarketSync.ts'
import { Card, CardAction, CardContent, CardHeader } from './prism/shared/dashboardcn/primitives/card'
import { Badge } from './prism/shared/arc/free/badge/badge'
import { Modal, IconButton, Actions, Empty } from './ui.tsx'

const ProbeNotice = lazy(() => import('./ProbeNotice.tsx'))

function DeviceCards({ cards, node, picker }: { cards: GPU[]; node?: NodeConfig; picker: Picker }) {
  const sample = useGpuMetrics(cards, node)
  return (
    <div className="cards">
      {cards.map((gpu) => (
        <DeviceCard key={gpu.uuid || gpu.index} item={{ gpu, node }} picker={picker} sample={sample} />
      ))}
    </div>
  )
}

function SampleStatus({
  state,
  time,
}: {
  state: 'starting' | 'live' | 'retry' | 'recheck' | 'missing'
  time?: Date
}) {
  const labels = {
    starting: tr('正在采样'),
    live: tr('实时'),
    retry: tr('监控重试中'),
    recheck: tr('请重新检测'),
    missing: tr('监控不可用'),
  }
  return (
    <div className="gpu-sample">
      <Badge
        role="status"
        className="arc-ui"
        size="sm"
        dot
        tone={state === 'live' ? 'success' : state === 'starting' ? 'neutral' : 'warning'}
      >
        {labels[state]}
      </Badge>
      {time && (
        <time dateTime={time.toISOString()}>
          {time.toLocaleTimeString(locale, {
            hourCycle: 'h23',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          })}
        </time>
      )}
    </div>
  )
}

function DeviceCard({
  item,
  picker,
  sample,
}: {
  item: Choice
  picker: Picker
  sample: ReturnType<typeof useGpuMetrics>
}) {
  const selected = picker.selected.some((c) => keyOf(c) === keyOf(item))
  const g = item.gpu
  const reading = sample?.readings?.[g.uuid?.toLowerCase()]
  const total = reading?.total ?? g.total
  const usage = reading?.used != null && total ? reading.used / total : null
  const missing =
    !g.uuid ||
    (item.node && !g.monitorId) ||
    (sample?.state === 'live' &&
      reading?.used == null &&
      reading?.utilization == null &&
      reading?.temperature == null)
  const state = missing ? 'missing' : (sample?.state ?? 'starting')
  return (
    <article className={'gpu-card' + (selected ? ' selected' : '')}>
      <div className="gpu-head">
        <div className="device-icon">
          <Gpu size={24} />
        </div>
        <div className="gpu-info">
          <h3>{g.name}</h3>
          <div className="gpu-details">
            <p>
              GPU {g.index}　·　SM {g.capability}
              {g.driver ? tr('　·　驱动 {0}', g.driver) : ''}
            </p>
            {!g.probeWarning && (
              <SampleStatus
                state={state}
                time={reading && !missing ? new Date(reading.sampledAt) : undefined}
              />
            )}
          </div>
        </div>
        <span className={'status end ' + (g.available ? 'completed' : 'stale')}>
          <i className="dot" />
          {g.projectIssue ? tr('待配置') : g.available ? tr('可用') : tr('不可用')}
        </span>
      </div>
      <div className="row memory">
        <HardDrive size={16} />
        {usage == null ? tr('显存总量') : tr('显存占用')}
        <b className="end">
          {reading?.used != null && total ? (reading.used / 1024).toFixed(2) + ' / ' : ''}
          {total ? (total / 1024).toFixed(2) + ' GiB' : '—'}
        </b>
      </div>
      {usage != null && <meter value={usage} min={0} max={1} aria-label={tr('显存使用比例')} />}
      <div className="gpu-stats">
        {g.probeWarning ? (
          <span>
            <Gpu size={16} /> {tr('CUDA 已识别')}
          </span>
        ) : (
          <>
            <span>
              <Activity size={16} />
              {tr('负载')} <b>{reading?.utilization != null ? reading.utilization + '%' : '—'}</b>
            </span>
            <span>
              <Thermometer size={16} />
              {tr('温度')} <b>{reading?.temperature != null ? reading.temperature + '°C' : '—'}</b>
            </span>
          </>
        )}
        {picker.parallel ? (
          <GpuCheck item={item} picker={picker} />
        ) : (
          <button
            className={'button compact end' + (selected ? ' active' : '')}
            type="button"
            disabled={!g.available || selected}
            onClick={() => picker.choose(item)}
          >
            {selected ? (
              <>
                <Check size={15} />
                {tr('已选用')}
              </>
            ) : (
              tr('选择显卡')
            )}
          </button>
        )}
      </div>
    </article>
  )
}

export function DevicePage({
  local,
  sync,
  nodes,
  picker,
  refresh,
  busy,
  probes,
  updateProbes,
  save,
  edit,
}: {
  local: Devices | null
  sync: SyncControl
  nodes: NodeConfig[]
  picker: Picker
  refresh: () => void
  busy: boolean
  probes: Record<string, GPU[]>
  updateProbes: (id: string, cards: GPU[]) => void
  save: (nodes: NodeConfig[]) => void
  edit: (node?: NodeConfig) => void
}) {
  const [confirm, setConfirm] = useState<{ node: NodeConfig; remove: boolean } | null>(null)
  const [probing, setProbing] = useState(false),
    [err, setErr] = useState('')
  const ask = (node: NodeConfig, remove = false) => {
    setErr('')
    setConfirm({ node, remove })
  }
  const act = async () => {
    if (!confirm) return
    const { node, remove } = confirm
    setProbing(true)
    setErr('')
    try {
      if (remove) save(await api<NodeConfig[]>('nodes/remove', { id: node.id }))
      else {
        const cards = await api<GPU[]>('nodes/probe', {
          id: node.id,
          confirmHost: node.host,
          confirmPort: node.port,
          ...confirmPlatform(node),
        })
        updateProbes(node.id, cards)
      }
      setConfirm(null)
    } catch (e) {
      if (!remove) updateProbes(node.id, [])
      setErr(message(e))
    } finally {
      setProbing(false)
    }
  }
  return (
    <>
      <div className="titlebar">
        <h1>{tr('计算资源')}</h1>
        <div className="row end">
          <button type="button" className="button" disabled={busy} onClick={refresh}>
            <RefreshCw className={busy ? 'spin' : ''} size={16} />
            {tr('刷新本机')}
          </button>
          <button type="button" className="button primary" onClick={() => edit()}>
            <Plus size={17} />
            {tr('添加远程 GPU')}
          </button>
        </div>
      </div>
      <div className="panel gpu-mode-panel">
        <GpuMode picker={picker} />
      </div>
      <section className="panel page-section">
        <div className="panel-head">
          <h2>
            <Monitor />
            {tr('本机显卡')}
          </h2>
          <span className="count">{local?.cards.length ?? 0}</span>
          {local?.cuda && <span className="subtle end">CUDA {local.cuda}</span>}
        </div>
        {local?.error && (
          <p className="warning">
            <CircleAlert size={16} />
            {serviceText(local.error)}
          </p>
        )}
        {local && <DeviceCards cards={local.cards} picker={picker} />}
      </section>
      <section className="panel page-section">
        <div className="panel-head">
          <h2>
            <Network />
            {tr('远程节点')}
          </h2>
          <span className="count">{nodes.length}</span>
        </div>
        {nodes.map((node) => (
          <Card key={node.id} className="remote-node" role="group" aria-label={node.name}>
            <CardHeader className="node-line">
              <Server size={21} />
              <div>
                <h3>{node.name}</h3>
                <p>
                  {node.host} · {node.port} · {platformName(node)} ·{' '}
                  {autoPrepare(node) ? tr('自动准备') : node.root} ·{' '}
                  {node.auth === 'password'
                    ? node.rememberPassword && node.hasPassword
                      ? tr('密码已保存')
                      : tr('密码登录')
                    : tr('SSH 密钥')}
                </p>
              </div>
              <CardAction className="row end">
                <span className="subtle" role="status">
                  {needsPassword(node)
                    ? tr('需填写密码')
                    : probes[node.id]?.length
                      ? tr(
                          probes[node.id][0].monitorId ? '已检测到 {0} 张显卡' : 'SSH 已连接 · {0} 张显卡',
                          probes[node.id].length,
                        )
                      : tr('未验证')}
                </span>
                {needsPassword(node) ? (
                  <button type="button" className="button compact" onClick={() => edit(node)}>
                    <LockKeyhole size={15} />
                    {tr('填写密码')}
                  </button>
                ) : (
                  <button type="button" className="button compact" onClick={() => ask(node)}>
                    <Unplug size={15} />
                    {tr('检测显卡')}
                  </button>
                )}
                <IconButton icon={Pencil} label={tr('编辑节点')} onClick={() => edit(node)} />
                <IconButton
                  icon={Trash2}
                  label={tr('移除节点')}
                  className="danger-text"
                  onClick={() => ask(node, true)}
                />
              </CardAction>
            </CardHeader>
            {!!probes[node.id]?.length && (
              <CardContent className="node-details">
                {(probes[node.id][0].projectIssue || probes[node.id][0].probeWarning) && (
                  <Suspense fallback={<p className="warning">{tr('正在加载检测详情…')}</p>}>
                    <ProbeNotice gpu={probes[node.id][0]} />
                  </Suspense>
                )}
                <DeviceCards cards={probes[node.id]} node={node} picker={picker} />
              </CardContent>
            )}
          </Card>
        ))}
        {nodes.length === 0 && (
          <Empty
            icon={Network}
            title={tr('尚未添加远程节点')}
            detail={tr('登记 SSH 主机后，手动检测可用的 NVIDIA 显卡。')}
          >
            <button type="button" className="button" onClick={() => edit()}>
              <Plus size={15} />
              {tr('添加节点')}
            </button>
          </Empty>
        )}
      </section>
      {sync.eligible.length > 0 && <MarketSync control={sync} />}
      <p className="page-foot">
        <Zap size={15} />
        <span>
          {picker.selected.length
            ? tr(
                '当前设备　{0}',
                picker.selected
                  .map((c) => (c.node?.name || tr('本机')) + ' · ' + cardName(c.gpu.name))
                  .join('　+　'),
              )
            : tr('请先选择可用的 GPU')}
        </span>
        <span className="cuda-only">{tr('仅使用 CUDA 计算')}</span>
      </p>
      {confirm && (
        <Modal
          title={confirm.remove ? tr('移除节点') : tr('确认检测远端显卡')}
          close={() => setConfirm(null)}
        >
          <div className="modal-body">
            <p>
              {confirm.remove
                ? confirm.node.rememberPassword
                  ? tr('移除本机的节点配置和工作台记住的密码，远端运行包会保留。')
                  : tr('仅移除本机的节点配置，不会改动远程机器。')
                : !confirm.node.root
                  ? confirm.node.platform === 'windows'
                    ? tr(
                        '将通过 SSH 检查 Windows x64 和 PowerShell，并运行 nvidia-smi 只读检测显卡。检测不会创建运行包。',
                      )
                    : tr(
                        '将通过 SSH 运行 nvidia-smi，只读检测显卡。必要时用远端 Python 3 查询 CUDA。检测不会创建运行包。',
                      )
                  : confirm.node.root.startsWith('/')
                    ? tr(
                        '将通过 SSH 检查项目目录和回测环境，并运行 nvidia-smi。若查询失败，将用远端 Python 3 只读查询 CUDA 显卡。',
                      )
                    : tr('将通过 SSH 连接以下节点并运行 nvidia-smi，读取 GPU 型号、显存和负载。')}
            </p>
            {!confirm.remove && (
              <p>{tr('检测成功后，计算资源页可见时会通过 SSH 每秒读取一次显存、负载和温度。')}</p>
            )}
            {confirm.remove && autoPrepare(confirm.node) && (
              <p>{tr('移除节点会保留远端行情。如需删除副本，请先在行情预同步中清除。')}</p>
            )}
            <code className="param-summary">
              {confirm.node.host} · {confirm.node.port} ·{' '}
              {confirm.node.auth === 'password' ? tr('密码登录') : tr('SSH 密钥')}
              {!confirm.remove && confirm.node.root.startsWith('/') && (
                <>
                  <br />
                  {confirm.node.root}
                </>
              )}
            </code>
            {err && (
              <p className="error-text" role="alert">
                {err}
              </p>
            )}
          </div>
          <Actions close={() => setConfirm(null)}>
            <button
              className={'button ' + (confirm.remove ? 'destructive' : 'primary')}
              type="button"
              onClick={act}
              disabled={probing}
            >
              {probing ? tr('处理中…') : confirm.remove ? tr('确认移除') : tr('连接并检测')}
            </button>
          </Actions>
        </Modal>
      )}
    </>
  )
}
