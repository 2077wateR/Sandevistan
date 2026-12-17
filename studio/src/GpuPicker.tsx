import { tr, locale } from './i18n.ts'
import { ArrowRight, Check, Gpu, Monitor, Server } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Modal, Segmented } from './ui.tsx'
import {
  cardName,
  distinctCards,
  keyOf,
  nodePlatform,
  platformName,
  physicalKey,
  type Choice,
  type MultiPolicy,
  type TransferOptions,
} from './model.ts'

export type Picker = {
  parallel: boolean
  policy: MultiPolicy
  choices: Choice[]
  selected: Choice[]
  tasks: number
  changeMode: (mode: 'single' | MultiPolicy) => void
  choose: (card: Choice) => void
  replace: (cards: Choice[]) => void
}

function label(card: Choice) {
  return (card.node?.name || tr('本机')) + ' · GPU ' + card.gpu.index
}

export function GpuMode({ picker }: { picker: Picker }) {
  const { parallel, policy, choices, selected, tasks, changeMode, replace } = picker
  const available = distinctCards(choices)
  const all = available.length > 0 && selected.length === available.length
  return (
    <div className="gpu-mode">
      <Segmented
        label={tr('计算模式')}
        items={[
          ['single', tr('单卡')],
          ['auto', tr('智能多卡')],
          ['guided', tr('强制多卡')],
        ]}
        value={parallel ? policy : 'single'}
        change={changeMode}
      />
      {parallel ? (
        <>
          <div className="gpu-mode-info" role="status">
            <strong>{tr('已选 {0} 张', selected.length)}</strong>
            <span>
              {selected.length > tasks
                ? tr('本次只有 {0} 份任务，后选的 {1} 张待命', tasks, selected.length - tasks)
                : selected.length < 2
                  ? tr('勾选一起回测的显卡')
                  : policy === 'auto'
                    ? tr('共 {0} 份任务，按首批实测速度动态分配', tasks)
                    : tr('全部选中显卡共同完成 {0} 份任务', tasks)}
            </span>
          </div>
          <Button
            type="button"
            className="arc-ui studio-control button compact"
            size="sm"
            variant="secondary"
            disabled={!available.length}
            onClick={() => replace(all ? [] : distinctCards([...selected, ...available]))}
          >
            {all ? tr('清空选择') : tr('全选可用')}
          </Button>
        </>
      ) : (
        <span>{tr('多卡模式可同时使用本机和远程显卡')}</span>
      )}
    </div>
  )
}

export function GpuCheck({
  item,
  picker,
  compact = false,
}: {
  item: Choice
  picker: Picker
  compact?: boolean
}) {
  const index = picker.selected.findIndex((c) => keyOf(c) === keyOf(item))
  const checked = index >= 0
  const duplicate = !checked && picker.selected.some((c) => physicalKey(c) === physicalKey(item))
  const name = label(item) + ' · ' + cardName(item.gpu.name)
  const caption = duplicate
    ? tr('同一卡已选')
    : !item.gpu.available
      ? tr('不可用')
      : checked
        ? index >= picker.tasks
          ? tr('待命')
          : tr('已选')
        : tr('加入并行')
  return (
    <div
      className={'arc-ui studio-control gpu-check' + (compact ? ' gpu-option' : '')}
      data-selected={checked}
    >
      <Checkbox
        checked={checked}
        label={compact ? name : caption}
        description={
          compact
            ? caption + (item.gpu.total ? ' · ' + (item.gpu.total / 1024).toFixed(2) + ' GiB' : '')
            : undefined
        }
        aria-label={compact ? name : caption + ' · ' + name}
        disabled={!item.gpu.available || duplicate}
        onCheckedChange={() => picker.choose(item)}
      />
    </div>
  )
}

export function GpuPicker({
  picker,
  error,
  manage,
  close,
}: {
  picker: Picker
  error?: string | null
  manage: () => void
  close: () => void
}) {
  return (
    <Modal title={tr('选择计算设备')} icon={Gpu} close={close} style="gpu-picker">
      <div className="modal-body">
        <GpuMode picker={picker} />
        <div
          className={picker.parallel ? 'gpu-options' : 'operator-list'}
          role="group"
          aria-label={tr('可用显卡')}
        >
          {picker.choices.map((c) =>
            picker.parallel ? (
              <GpuCheck key={keyOf(c)} item={c} picker={picker} compact />
            ) : (
              <button key={keyOf(c)} type="button" onClick={() => picker.choose(c)}>
                {c.node ? <Server /> : <Monitor />}
                <div>
                  <b>{c.gpu.name}</b>
                  <span>
                    {label(c)} · {c.gpu.total ? (c.gpu.total / 1024).toFixed(2) + ' GiB' : tr('显存未知')}
                  </span>
                </div>
                {picker.selected.some((s) => keyOf(s) === keyOf(c)) && <Check size={18} className="accent" />}
              </button>
            ),
          )}
          {!picker.choices.length && <p>{error || tr('暂无可用设备，请检测显卡。')}</p>}
        </div>
        <div className="row">
          <button type="button" className="plain accent" onClick={manage}>
            {tr('管理本机或远程显卡')} <ArrowRight size={16} />
          </button>
          {picker.parallel && (
            <Button type="button" className="arc-ui studio-control button primary end" onClick={close}>
              {tr('完成')}
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}

export function RunTargets({
  cards,
  policy,
  tasks,
  source,
  options,
  change,
}: {
  cards: Choice[]
  policy: MultiPolicy
  tasks: number
  source?: string
  options: TransferOptions
  change: (options: TransferOptions) => void
}) {
  const systems = [
    ...new Set(cards.flatMap((c) => (c.node && c.gpu.usePackage ? [nodePlatform(c.node)] : []))),
  ]
  const packaged = systems.length > 0
  const installed = cards.some((c) => c.node && !c.gpu.usePackage)
  const synced = cards.filter((c) => c.node && c.gpu.usePackage && options.replicas?.[c.node.id])
  const direct =
    !!options.replicas &&
    !options.requiresReplica &&
    cards.some((c) => c.node && c.gpu.usePackage && !options.replicas?.[c.node.id])
  return (
    <>
      <ul className="gpu-targets" aria-label={tr('本次计算设备')}>
        {cards.map((card) => (
          <li key={keyOf(card)}>
            <div>
              <strong>
                {label(card)} · {cardName(card.gpu.name)}
              </strong>
              {card.node && (
                <code>
                  {tr(
                    'SSH · {0} · 端口 {1} · {2} ·',
                    card.node.host,
                    card.node.port,
                    platformName(card.node),
                  )}{' '}
                  {card.gpu.usePackage ? tr('自动准备') : tr('已有项目')}
                  {card.gpu.usePackage && options.replicas && (
                    <>
                      {' '}
                      ·{' '}
                      {options.replicas[card.node.id]
                        ? tr('读取远端副本')
                        : options.requiresReplica
                          ? tr('需先同步')
                          : tr('按需上传')}
                    </>
                  )}
                </code>
              )}
            </div>
            <span>{cards.length > 1 ? tr('动态分配') : tr('{0} 次', tasks)}</span>
          </li>
        ))}
      </ul>
      {cards.length > 1 && (
        <p>
          {policy === 'auto'
            ? tr('每张卡先跑最多 8 组，结果计入回测。按实测速度分配后续任务，收尾时慢卡可提前停止领取。')
            : tr('全部选中显卡按实测速度持续领取任务，直到任务分完。首批结果计入回测。')}
        </p>
      )}
      {packaged && (
        <fieldset className="gpu-transfer-options">
          <legend>{tr('本次运行选项')}</legend>
          <div className="arc-ui studio-control gpu-check gpu-option" data-selected={options.cache}>
            <Checkbox
              label={tr('在远端缓存行情和 CUDA 内核')}
              description={tr(
                '仅对可信节点启用。保留行情、因子和内核，后续只传变化的部分。每个账号最多 2 GiB，闲置 7 天的内容在下次使用时清理。',
              )}
              checked={options.cache}
              onCheckedChange={(value) => change({ cache: value === true })}
            />
          </div>
        </fieldset>
      )}
      {(packaged || installed) && (
        <div className="warning">
          <div className="package-confirm">
            {packaged && (
              <>
                {systems.map((system) => {
                  const windows = system === 'windows'
                  return (
                    <p key={system}>
                      {windows ? 'Windows' : 'Linux'} {tr('节点会在')}{' '}
                      <code>
                        {windows ? '%LOCALAPPDATA%\\Sandevistan\\workers-v1' : '~/.cache/sandevistan/studio'}
                      </code>{' '}
                      {tr('校验运行包，缺失或损坏时自动创建。')}
                      {options.cache && (
                        <>
                          {tr('允许写入')}{' '}
                          <code>
                            {windows
                              ? '%LOCALAPPDATA%\\Sandevistan\\blocks-v1'
                              : '~/.cache/sandevistan/blocks-v1'}
                          </code>
                          {locale === 'zh-CN' || locale === 'ja-JP' ? '。' : '.'}
                        </>
                      )}
                    </p>
                  )
                })}
                {synced.length > 0 && (
                  <p>
                    <strong>{source}</strong>
                    {' · '}
                    {tr(
                      '已同步节点读取并校验日线副本，接收参数和编译后的程序。不支持的因子由本机计算后发送。',
                    )}
                  </p>
                )}
                {direct && synced.length > 0 && <p>{tr('未同步的自动准备节点按需接收所选时段的数据。')}</p>}
                {direct && !synced.length && (
                  <p>
                    {tr(
                      '本机 GPU 准备「{0}」数据，向参与计算的自动准备节点发送所需行情、因子数据和编译后的计算程序。',
                      source,
                    )}
                    {!options.cache && tr('本次只在远端缓存运行包。')}
                  </p>
                )}
              </>
            )}
            {installed && (
              <p>
                {tr(
                  '向已有项目节点发送策略代码和配置，使用远端同名数据集{0}计算。',
                  source ? tr('「{0}」', source) : '',
                )}
                {cards.length > 1 && tr('请确保各节点的行情和 Studio 版本一致。')}
              </p>
            )}
          </div>
        </div>
      )}
    </>
  )
}
