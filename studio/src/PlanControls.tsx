import { Button } from './prism/shared/arc/free/button/button'
import { useId, useState, type ReactNode } from 'react'
import { ThoughtToggle } from './prism/fragments/ThoughtToggle'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { SelectField } from './ui.tsx'
import { tr } from './i18n.ts'
import { datasetLabel } from './display.ts'
import { cardKey, type ResearchSettings } from './mining.ts'
import {
  autoPrepare,
  cardName,
  distinctCards,
  keyOf,
  physicalKey,
  platformName,
  strategyDatasets,
  type Bootstrap,
} from './model.ts'
import type { ToolControls } from './ChatTools.tsx'
import { RunMarketStatus } from './MarketSync.tsx'
import { useMarketSync } from './useMarketSync.ts'

export function Disclosure({
  title,
  children,
  initial = false,
}: {
  title: string
  children: ReactNode
  initial?: boolean
}) {
  const id = useId()
  const [open, setOpen] = useState(initial)
  return (
    <div className="tool-disclosure">
      <ThoughtToggle
        className="studio-control agent-thought"
        labels={{ 'Thought for 4s': title }}
        bind={({ event, args }) => {
          if (!event) return
          args['aria-expanded'] = open
          args['aria-controls'] = id
        }}
        onAction={() => setOpen(!open)}
      />
      <div id={id} hidden={!open}>
        {open && children}
      </div>
    </div>
  )
}

// A new conversation, GPU identity, dataset or time window requires a new transfer decision.
// This state is local to a single rendered plan, never copied to a future request.
export function usePlanDevices(
  { cards, preferred, choices }: ToolControls,
  info: Bootstrap,
  settings: ResearchSettings,
  requested: number,
  width: number,
  research: boolean,
  starting: boolean,
) {
  const [card, setCard] = useState('')
  const [enabled, setEnabled] = useState<string[]>([])
  const [consent, setConsent] = useState('')
  const [override, setOverride] = useState('')
  const gpu = card
    ? cards.find((g) => cardKey(g) === card)
    : (cards.find((g) => preferred && cardKey(g) === cardKey(preferred)) ?? cards[0])
  const sources = strategyDatasets(info, settings.mode)
  const source = sources.find((d) => d.id === settings.dataset)
  const options = distinctCards(
    choices.filter(
      (c) =>
        gpu &&
        c.gpu.available &&
        physicalKey(c) !== physicalKey({ gpu }) &&
        (!c.node ||
          (research ? autoPrepare(c.node) : !settings.dataset.startsWith('csv-') || c.gpu.usePackage)),
    ),
  )
  const extras = options.filter((c) => enabled.includes(keyOf(c)))
  const remote = extras.filter((c) => c.node)
  // Research workers always use the package path, even on legacy dual-mode nodes.
  const targets = research
    ? extras.map((c) => (c.node ? { ...c, gpu: { ...c.gpu, usePackage: true } } : c))
    : extras
  const sync = useMarketSync(
    gpu && remote.length ? 'run' : null,
    info,
    settings.dataset,
    gpu ? [{ gpu }, ...targets] : [],
  )
  const scope = JSON.stringify([
    settings.dataset,
    settings.start,
    settings.end,
    card,
    extras.map((c) => [
      keyOf(c),
      c.node?.host,
      c.node?.port,
      c.gpu.index,
      c.node && platformName(c.node),
      c.gpu.usePackage,
      c.node && sync.replicas[c.node.id],
    ]),
  ])
  const count = extras.length + 1
  const mismatch = requested > 0 && requested !== count
  const tooLarge = remote.some((c) => research || c.gpu.usePackage) && source && source.count > 8192
  const ready = !!(
    gpu &&
    source &&
    count <= width &&
    !tooLarge &&
    !sync.blocked &&
    extras.length === enabled.length &&
    (!remote.length || consent === scope) &&
    (!mismatch || override === scope)
  )
  function reset(next: string[]) {
    setConsent('')
    setOverride('')
    setEnabled(next)
  }
  const selector = (
    <fieldset className="mining-devices gpu-options" disabled={starting}>
      <legend className="sr-only">{tr('计算资源')}</legend>
      {cards.length > 1 && (
        <SelectField
          label={tr('本机 GPU')}
          value={gpu ? cardKey(gpu) : ''}
          onValueChange={(key) => {
            setCard(key)
            reset([])
          }}
          options={cards.map((g) => ({
            value: cardKey(g),
            label: 'GPU ' + g.index + ' · ' + cardName(g.name),
          }))}
        />
      )}
      {!!options.length && (
        <p className="fine">{tr('主卡参与回测。可在计算资源页检测自动准备节点，再勾选额外显卡。')}</p>
      )}
      {options.map((c) => {
        const key = keyOf(c)
        const checked = enabled.includes(key)
        return (
          <div key={key} data-selected={checked} className="arc-ui studio-control gpu-check gpu-option">
            <Checkbox
              checked={checked}
              disabled={starting || (!checked && count >= width)}
              label={(c.node?.name || tr('本机')) + ' · GPU ' + c.gpu.index + ' · ' + cardName(c.gpu.name)}
              description={
                c.node
                  ? [
                      c.node.host + ':' + c.node.port,
                      platformName(c.node),
                      checked &&
                        (research || c.gpu.usePackage) &&
                        !sync.loading &&
                        (sync.replicas[c.node.id]
                          ? research
                            ? tr('已同步')
                            : tr('读取远端副本')
                          : sync.requiresReplica
                            ? tr('需先同步')
                            : tr('按需上传')),
                    ]
                      .filter(Boolean)
                      .join(' · ')
                  : undefined
              }
              onCheckedChange={(v) =>
                reset(v === true ? [...enabled, key] : enabled.filter((x) => x !== key))
              }
            />
          </div>
        )
      })}
      {research && !!options.length && (
        <p className="fine" role="status">
          {tr('每轮按完成速度领取候选，最多可选 {0} 张卡。', width)}
        </p>
      )}
    </fieldset>
  )
  const controls = (
    <>
      {gpu ? (
        <>
          {cards.length > 1 || options.length || requested > 1 ? (
            <Disclosure
              title={tr('计算资源') + ' · ' + cardName(gpu.name) + ' · ' + tr('已选 {0} 张', count)}
              initial={requested > 1}
            >
              {selector}
            </Disclosure>
          ) : (
            <p className="fine">
              {tr('本机 GPU')} · {cardName(gpu.name)}
            </p>
          )}
          {enabled.length !== extras.length && (
            <p role="alert" className="error-text">
              {tr('已选显卡不可用，请重新选择')}
              <Button type="button" variant="ghost" onClick={() => reset([])}>
                {tr('重置')}
              </Button>
            </p>
          )}
          {count > width && (
            <p role="alert" className="error-text">
              {tr('请减少显卡或增加每轮候选数')}
            </p>
          )}
          {mismatch && (
            <div className="arc-ui studio-control gpu-check gpu-option">
              <Checkbox
                label={tr('请求了 {0} 张显卡，改用已选的 {1} 张', requested, count)}
                checked={override === scope}
                disabled={starting}
                onCheckedChange={(v) => setOverride(v === true ? scope : '')}
              />
            </div>
          )}
          {tooLarge ? (
            <p role="alert" className="error-text">
              {tr('轻量运行包最多支持 8192 个标的，请改用已有项目。')}
            </p>
          ) : (
            remote.length > 0 &&
            source && (
              <>
                <RunMarketStatus control={sync} checking={starting} />
                {!sync.blocked && (
                  <div
                    className="arc-ui studio-control gpu-check gpu-option"
                    data-selected={consent === scope}
                  >
                    <Checkbox
                      checked={consent === scope}
                      disabled={starting}
                      onCheckedChange={(v) => setConsent(v === true ? scope : '')}
                      label={
                        research
                          ? tr('允许向所选节点发送「{0}」的行情数值和计算任务', datasetLabel(source, sources))
                          : tr('允许在所选节点运行「{0}」的回测', datasetLabel(source, sources))
                      }
                      description={
                        research
                          ? tr(
                              '含预热、研究和验证期。远端保留已同步的副本和运行包，研究不会额外缓存行情。API 密钥留在本机。',
                            )
                          : remote.every((c) => c.node && sync.replicas[c.node.id])
                            ? tr(
                                '已同步节点读取并校验日线副本，接收参数和编译后的程序。不支持的因子由本机计算后发送。',
                              )
                            : tr(
                                '自动准备节点读取同步副本，已有项目节点接收策略代码和配置，使用项目内的行情。',
                              )
                      }
                    />
                  </div>
                )}
              </>
            )
          )}
        </>
      ) : (
        <p className="error-text">{tr('请在计算资源页检测可用的本机 CUDA 显卡')}</p>
      )}
    </>
  )
  function rejectMarket(e: unknown) {
    if (!sync.rejectMarket(e)) return false
    setConsent('')
    return true
  }
  return { gpu, extras, remote, controls, ready, source, replicas: sync.replicas, rejectMarket }
}
