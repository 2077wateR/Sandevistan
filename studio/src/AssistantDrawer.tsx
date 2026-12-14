import { useId, useState, type ReactNode } from 'react'
import { tr } from './i18n.ts'
import { getStorage, setStorage } from './storage.ts'
import { ResizablePanel, ResizablePanels } from './prism/shared/arc/free/resizable-panels/resizable-panels'

const widthKey = 'sdv-assistant-width'
const defaultWidth = 430
const minWidth = 320

export function AssistantDrawer({ children, close }: { children: ReactNode; close: () => void }) {
  const id = useId()
  const [width] = useState(() => {
    const saved = getStorage<unknown>(widthKey, null)
    return typeof saved === 'number' && Number.isFinite(saved) && saved >= minWidth ? saved : defaultWidth
  })

  return (
    <ResizablePanels
      label={tr('AI 助手')}
      className="arc-ui studio-control assistant-layout"
      onLayoutChange={(_, widths) => setStorage(widthKey, Math.round(widths[1]))}
    >
      <ResizablePanel id={id + '-backdrop'} label={tr('关闭')} sizing="fill" defaultSize={1} minSize={0}>
        <div className="assistant-backdrop" aria-hidden="true" onClick={close} />
      </ResizablePanel>
      <ResizablePanel
        id={id}
        label={tr('AI 助手宽度')}
        resizeHint={tr('左右拖动或按左右方向键调整宽度，双击恢复默认宽度')}
        sizing="pixels"
        initialSize={width}
        defaultSize={defaultWidth}
        minSize={minWidth}
      >
        <div className="modal assistant drawer">{children}</div>
      </ResizablePanel>
    </ResizablePanels>
  )
}
