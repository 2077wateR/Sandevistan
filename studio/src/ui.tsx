import {
  createContext,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentProps,
  type ReactNode,
} from 'react'
import { Select } from './prism/shared/arc/free/select/select'
import { Tooltip } from './prism/shared/arc/free/tooltip/tooltip'
import { EmptyState } from './prism/shared/arc/free/empty-state/empty-state'
import { Button } from './prism/shared/arc/free/button/button'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import { Pagination } from './prism/shared/arc/free/pagination/pagination'
import { CircleHelp, LoaderCircle, X, type LucideIcon } from 'lucide-react'

// Portals mounted on document.body cannot receive input inside a native modal.
const ModalHost = createContext<HTMLDialogElement | null>(null)

export function SelectField({
  className = '',
  ...props
}: Omit<ComponentProps<typeof Select>, 'portalContainer' | 'contentClassName'>) {
  const host = useContext(ModalHost)
  return (
    <div className={'arc-ui studio-control studio-select ' + className}>
      <Select {...props} portalContainer={host} contentClassName="arc-ui studio-control studio-menu" />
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
  children,
  close,
  style = '',
  drawer = false,
}: {
  title: string
  icon?: LucideIcon
  children: ReactNode
  close: () => void
  style?: string
  drawer?: boolean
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
  return (
    <dialog
      ref={ref}
      className={'modal ' + style + (drawer ? ' drawer' : '')}
      aria-labelledby={id}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target !== e.currentTarget) return
        const r = e.currentTarget.getBoundingClientRect()
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) close()
      }}
    >
      <div className="modal-title">
        <h1 id={id}>
          {Icon && <Icon size={19} />}
          {title}
        </h1>
        <IconButton label="关闭" icon={X} onClick={close} size={19} />
      </div>
      <ModalHost.Provider value={host}>{children}</ModalHost.Provider>
    </dialog>
  )
}

export function Actions({
  close,
  children,
  cancel = '取消',
}: {
  close: () => void
  children: ReactNode
  cancel?: string
}) {
  return (
    <div className="actions">
      <Button type="button" variant="secondary" className="arc-ui studio-control button" onClick={close}>
        {cancel}
      </Button>
      {children}
    </div>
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
  label = '条',
}: {
  count: number
  size: number
  index: number
  change: (n: number) => void
  label?: string
}) {
  const pages = Math.max(1, Math.ceil(count / size))
  return (
    <div className="pages">
      <span>
        共 {count} {label}
      </span>
      <div className="arc-ui studio-control studio-pager">
        <Pagination label="报表分页" page={index + 1} pageCount={pages} onPageChange={(n) => change(n - 1)} />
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
      <button type="button" className="help-tip" aria-label={label + '说明'}>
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
export const Loading = ({ label = '正在加载' }: { label?: string }) => (
  <div className="loading" role="status">
    <LoaderCircle size={19} className="spin" />
    {label}
  </div>
)
