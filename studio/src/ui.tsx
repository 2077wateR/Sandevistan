import { tr } from './i18n.ts'
import { message } from './model.ts'
import {
  createContext,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from 'react'
import { Select } from './prism/shared/arc/free/select/select'
import { Tooltip } from './prism/shared/arc/free/tooltip/tooltip'
import { EmptyState } from './prism/shared/arc/free/empty-state/empty-state'
import { Button } from './prism/shared/arc/free/button/button'
import { Alert } from './prism/shared/arc/free/alert/alert'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import { Pagination } from './prism/shared/arc/free/pagination/pagination'
import { CircleHelp, LoaderCircle, X, type LucideIcon } from 'lucide-react'

// Portals mounted on document.body cannot receive input inside a native modal.
const ModalHost = createContext<HTMLDialogElement | null>(null)

export function SelectField({
  className = '',
  contentClassName = '',
  ...props
}: Omit<ComponentProps<typeof Select>, 'portalContainer'>) {
  const host = useContext(ModalHost)
  const [expanded, setExpanded] = useState(props.defaultOpen ?? false)
  const open = props.open ?? expanded
  useLayoutEffect(() => {
    // Outside dialogs, Radix portals the list to body and hides the page from
    // screen readers. Keep the same background out of the keyboard tab order.
    if (host || !open) return
    const root = document.getElementById('root')
    if (!root || root.inert) return
    root.inert = true
    return () => {
      root.inert = false
    }
  }, [host, open])
  return (
    <div className={'arc-ui studio-control studio-select ' + className}>
      <Select
        {...props}
        portalContainer={host}
        contentClassName={'arc-ui studio-control studio-menu ' + contentClassName}
        onOpenChange={(next) => {
          setExpanded(next)
          props.onOpenChange?.(next)
        }}
      />
    </div>
  )
}

export function IconButton({
  label,
  icon: Icon,
  size = 17,
  className = '',
  ...props
}: {
  label: string
  icon: LucideIcon
  size?: number
} & Omit<ComponentProps<typeof Button>, 'size'>) {
  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      title={label}
      aria-label={label}
      className={'arc-ui studio-control icon-btn ' + className}
      {...props}
    >
      <Icon size={size} />
    </Button>
  )
}

export function Modal({
  title,
  icon: Icon,
  tools,
  children,
  close,
  style = '',
  drawer: Drawer,
  busy = false,
}: {
  title: string
  icon?: LucideIcon
  tools?: ReactNode
  children: ReactNode
  close: () => void
  style?: string
  drawer?: ComponentType<{ children: ReactNode }>
  busy?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const id = useId()
  const [host, setHost] = useState<HTMLDialogElement | null>(null)
  useLayoutEffect(() => {
    const el = ref.current!
    el.showModal()
    setHost(el)
    const target = el.querySelector<HTMLElement>('[data-focus]')
    if (target) target.focus()
    return () => {
      el.close()
    }
  }, [])
  const content = (
    <>
      <div className="modal-title">
        <h2 id={id}>
          {Icon && <Icon size={19} />}
          {title}
        </h2>
        {tools}
        <IconButton label={tr('关闭')} icon={X} onClick={close} size={19} disabled={busy} />
      </div>
      <ModalHost.Provider value={host}>{children}</ModalHost.Provider>
    </>
  )
  return (
    <dialog
      ref={ref}
      className={Drawer ? 'drawer-layer' : 'modal ' + style}
      aria-labelledby={id}
      closedby="none"
      onKeyDown={(e) => {
        // With no closedby support, repeated Escape can bypass a canceled close request.
        if (e.key === 'Escape') e.preventDefault()
      }}
      onCancel={(e) => {
        if (e.target === e.currentTarget) e.preventDefault()
      }}
    >
      {Drawer ? <Drawer>{content}</Drawer> : content}
    </dialog>
  )
}

export function Actions({
  close,
  children,
  cancel = tr('取消'),
  busy = false,
}: {
  close: () => void
  children: ReactNode
  cancel?: string
  busy?: boolean
}) {
  return (
    <div className="actions">
      <Button
        type="button"
        variant="secondary"
        className="arc-ui studio-control button"
        onClick={close}
        disabled={busy}
      >
        {cancel}
      </Button>
      {children}
    </div>
  )
}

export function ConfirmDelete({
  title,
  detail,
  children,
  close,
  remove,
  confirmLabel = tr('确认删除'),
}: {
  title: string
  detail: string
  children?: ReactNode
  close: () => void
  remove: () => void | Promise<void>
  confirmLabel?: string
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const errorBox = useRef<HTMLDivElement>(null)
  async function confirm() {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await remove()
      close()
    } catch (e) {
      setError(message(e))
      setBusy(false)
      requestAnimationFrame(() => errorBox.current?.focus())
    }
  }
  return (
    <Modal title={title} close={close} busy={busy} style="confirm-delete">
      <div className="modal-body">
        <p>{detail}</p>
        {children}
        {error && (
          <div ref={errorBox} tabIndex={-1}>
            <Alert className="arc-ui studio-control studio-alert" tone="danger" title={error} />
          </div>
        )}
      </div>
      <div className="actions">
        <Button
          data-focus
          type="button"
          variant="secondary"
          className="arc-ui studio-control button"
          disabled={busy}
          onClick={close}
        >
          {tr('取消')}
        </Button>
        <Button
          className="arc-ui studio-control button destructive"
          type="button"
          variant="danger"
          loading={busy}
          onClick={confirm}
        >
          {confirmLabel}
        </Button>
      </div>
    </Modal>
  )
}

export function Segmented<T extends string>({
  label,
  items,
  value,
  change,
  style = '',
}: {
  label: string
  items: readonly (readonly [T, string])[]
  value: T
  change: (v: T) => void
  style?: string
}) {
  return (
    <SegmentedSwitch
      className={'period-segments segmented ' + style}
      label={label}
      options={items.map(([value, label]) => ({ value, label }))}
      value={value}
      onChange={change}
    />
  )
}

export function Pages({
  count,
  size,
  index,
  change,
  summary = tr('共 {0} 组', count),
  loading,
}: {
  count: number
  size: number
  index: number
  change: (n: number) => void
  summary?: string
  loading?: boolean
}) {
  const pages = Math.max(1, Math.ceil(count / size))
  return (
    <div className="pages">
      <div className="page-summary">
        <span aria-live="polite">{summary}</span>
        {loading !== undefined && (
          <span className="page-loading" role="status">
            {loading && (
              <>
                <LoaderCircle size={14} className="spin" aria-hidden="true" />
                <span className="sr-only">{tr('正在加载')}</span>
              </>
            )}
          </span>
        )}
      </div>
      <div className="arc-ui studio-control studio-pager">
        <Pagination
          label={tr('报表分页')}
          page={index + 1}
          pageCount={pages}
          onPageChange={(n) => change(n - 1)}
        />
      </div>
    </div>
  )
}

export function Info({ label, text }: { label: string; text: string }) {
  const host = useContext(ModalHost)
  return (
    <Tooltip
      tapToToggle
      content={text}
      portalContainer={host}
      contentClassName="arc-ui studio-control metric-tip"
    >
      <button type="button" className="help-tip" aria-label={tr('{0}说明', label)}>
        {label}
        <CircleHelp size={13} aria-hidden="true" />
      </button>
    </Tooltip>
  )
}
export function Empty({
  title,
  detail,
  icon: Icon,
  children,
}: {
  title: string
  detail?: string
  icon: LucideIcon
  children?: ReactNode
}) {
  return (
    <EmptyState
      className="arc-ui studio-control empty"
      title={title}
      description={detail ?? ''}
      icon={<Icon size={25} />}
      action={children}
    />
  )
}
export const Loading = ({ label = tr('正在加载') }: { label?: string }) => (
  <div className="loading" role="status">
    <LoaderCircle size={19} className="spin" />
    {label}
  </div>
)
