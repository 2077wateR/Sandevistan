import { useId, useRef, useState, type ReactNode } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { ScrollArea, type ScrollAreaEdges } from './prism/shared/arc/free/scroll-area/scroll-area'
import { IconButton } from './ui.tsx'
import { tr } from './i18n.ts'

export function TableScroll({
  label,
  children,
  className = '',
  minRows,
}: {
  label: string
  children: ReactNode
  className?: string
  minRows?: number
}) {
  const id = useId()
  const viewport = useRef<HTMLDivElement>(null)
  const [edges, setEdges] = useState<ScrollAreaEdges>()
  const move = (direction: number) => {
    const el = viewport.current
    if (el) el.scrollBy({ left: direction * Math.round(el.clientWidth / 2) })
  }
  return (
    <>
      {(edges?.left || edges?.right) && (
        <div className="row table-navigation">
          <span>{tr('左右滚动查看更多列')}</span>
          <IconButton
            className="end"
            icon={ChevronLeft}
            label={tr('向左滚动表格')}
            aria-controls={id}
            disabled={!edges.left}
            onClick={() => move(-1)}
          />
          <IconButton
            icon={ChevronRight}
            label={tr('向右滚动表格')}
            aria-controls={id}
            disabled={!edges.right}
            onClick={() => move(1)}
          />
        </div>
      )}
      <ScrollArea
        id={id}
        className="table-frame"
        viewportClassName={'table-scroll ' + className}
        viewportStyle={
          minRows
            ? { minBlockSize: `calc(var(--table-header-height) + ${minRows} * var(--table-row-height))` }
            : undefined
        }
        orientation="horizontal"
        label={label}
        fade={0}
        wheelToHorizontal={false}
        viewportRef={viewport}
        onEdgeChange={setEdges}
      >
        {children}
      </ScrollArea>
    </>
  )
}
