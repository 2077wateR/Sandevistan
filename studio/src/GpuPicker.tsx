import { ArrowRight, Check, Gpu, Monitor, Server } from 'lucide-react'
import { Button } from './prism/shared/arc/free/button/button'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { Modal, Segmented } from './ui.tsx'
import { cardName, distinctCards, keyOf, physicalKey, taskShare, type Choice } from './model.ts'

export type Picker = {
  parallel: boolean
  choices: Choice[]
  selected: Choice[]
  tasks: number
  changeMode: (parallel: boolean) => void
  choose: (card: Choice) => void
  replace: (cards: Choice[]) => void
}

function label(card: Choice) {
  return (card.node?.name || '本机') + ' · GPU ' + card.gpu.index
}

export function GpuMode({ picker }: { picker: Picker }) {
  const { parallel, choices, selected, tasks, changeMode, replace } = picker
  const available = distinctCards(choices)
  const all = available.length > 0 && selected.length === available.length
  return (
    <div className="gpu-mode">
      <Segmented
        label="计算模式"
        items={[
          ['single', '单卡'],
          ['parallel', '多卡并行'],
        ]}
        value={parallel ? 'parallel' : 'single'}
        change={(mode) => changeMode(mode === 'parallel')}
      />
      {parallel ? (
        <>
          <div className="gpu-mode-info" role="status">
            <strong>已选 {selected.length} 张</strong>
            <span>
              {selected.length > tasks
                ? '本次只有 ' + tasks + ' 份任务，后选的 ' + (selected.length - tasks) + ' 张待命'
                : selected.length < 2
                  ? '勾选本机或已检测的远程显卡，一起回测'
                  : '按参数组合和时段分配 ' + tasks + ' 份任务'}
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
            {all ? '清空选择' : '全选可用'}
          </Button>
        </>
      ) : (
        <span>切换到多卡并行，可同时使用本机和远程显卡</span>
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
  const count = taskShare(picker.tasks, picker.selected.length, index)
  const name = label(item) + ' · ' + cardName(item.gpu.name)
  const caption = duplicate
    ? '同一卡已选'
    : !item.gpu.available
      ? '不可用'
      : checked
        ? count
          ? '分配 ' + count + ' 次'
          : '待命'
        : '加入并行'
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
    <Modal title="选择计算设备" icon={Gpu} close={close} style="gpu-picker">
      <div className="modal-body">
        <GpuMode picker={picker} />
        <div className={picker.parallel ? 'gpu-options' : 'operator-list'} role="group" aria-label="可用显卡">
          {picker.choices.map((c) =>
            picker.parallel ? (
              <GpuCheck key={keyOf(c)} item={c} picker={picker} compact />
            ) : (
              <button key={keyOf(c)} type="button" onClick={() => picker.choose(c)}>
                {c.node ? <Server /> : <Monitor />}
                <div>
                  <b>{c.gpu.name}</b>
                  <span>
                    {label(c)} · {c.gpu.total ? (c.gpu.total / 1024).toFixed(2) + ' GiB' : '显存未知'}
                  </span>
                </div>
                {picker.selected.some((s) => keyOf(s) === keyOf(c)) && <Check size={18} className="accent" />}
              </button>
            ),
          )}
          {!picker.choices.length && <p>{error || '暂无可用设备，请检测显卡。'}</p>}
        </div>
        <div className="row">
          <button type="button" className="plain accent" onClick={manage}>
            管理本机或远程显卡 <ArrowRight size={16} />
          </button>
          {picker.parallel && (
            <Button type="button" className="arc-ui studio-control button primary end" onClick={close}>
              完成
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}

export function RunTargets({ cards, tasks, source }: { cards: Choice[]; tasks: number; source?: string }) {
  const packaged = cards.some((c) => c.node && c.gpu.usePackage)
  const installed = cards.some((c) => c.node && !c.gpu.usePackage)
  return (
    <>
      <ul className="gpu-targets" aria-label="本次计算设备">
        {cards.map((card, index) => (
          <li key={keyOf(card)}>
            <div>
              <strong>
                {label(card)} · {cardName(card.gpu.name)}
              </strong>
              {card.node && (
                <code>
                  SSH · {card.node.host} · 端口 {card.node.port} ·{' '}
                  {card.gpu.usePackage ? '自动准备' : '已有项目'}
                </code>
              )}
            </div>
            <span>{taskShare(tasks, cards.length, index)} 次</span>
          </li>
        ))}
      </ul>
      {(packaged || installed) && (
        <div className="warning">
          <div className="package-confirm">
            {packaged && (
              <>
                <p>
                  自动准备节点会在远端 <code>~/.cache/sandevistan/studio</code>{' '}
                  校验运行包，缺失或损坏时自动创建。
                </p>
                <p>
                  本机 GPU 准备「{source}
                  」数据，向各自动准备节点发送所需行情、因子数据和编译后的计算程序。工作台只在远端缓存运行包。
                </p>
              </>
            )}
            {installed && (
              <p>
                向已有项目节点发送策略代码和配置，使用远端同名数据集{source && '「' + source + '」'}计算。
                {cards.length > 1 && '请确保各节点的行情和 Studio 版本一致。'}
              </p>
            )}
          </div>
        </div>
      )}
    </>
  )
}
