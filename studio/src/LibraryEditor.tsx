import { strategyName } from './display.ts'
import { tr } from './i18n.ts'
import { Suspense, useRef, useState } from 'react'
import { Grid2x2, Pencil, SlidersHorizontal } from 'lucide-react'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { Button } from './prism/shared/arc/free/button/button'
import './prism/shared/arc/free/foundation.css'
import type { EditorMethods } from './Editor.tsx'
import { GridForm, OperatorList, Settings } from './Forms.tsx'
import { changeStrategy, countGrid, type Bootstrap, type Config, type RiskFreeCurve } from './model.ts'
import { Actions, Loading, Modal } from './ui.tsx'
import { useStrategyCheck } from './useStrategyCheck.ts'
import { CodeInfo, Editor } from './Workspace.tsx'

export default function LibraryEditor({
  config,
  info,
  close,
  save,
  onCurveImported,
}: {
  config: Config
  info: Bootstrap
  close: () => void
  save: (config: Config) => void
  onCurveImported: (curve: RiskFreeCurve) => void
}) {
  const [draft, setDraft] = useState(config)
  const [tool, setTool] = useState<'grid' | 'operators' | 'settings' | null>(null)
  const editor = useRef<EditorMethods | null>(null)
  const check = useStrategyCheck(draft)
  const name = draft.name.trim()
  const change = (data: Partial<Config>) => setDraft((current) => changeStrategy(current, data))
  const closeTool = () => setTool(null)
  const apply = (data: Partial<Config>) => {
    change(data)
    closeTool()
  }

  return (
    <>
      <Modal title={tr('编辑策略')} style="library-editor" icon={Pencil} close={close}>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (!name) return
            if (draft === config) close()
            else save({ ...draft, name })
          }}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing || !(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== 's') return
            e.preventDefault()
            e.stopPropagation()
            e.currentTarget.requestSubmit()
          }}
        >
          <div className="modal-body">
            <label className="field">
              {tr('策略名称')}
              <Input
                required
                data-focus
                maxLength={60}
                value={draft.name === config.name ? strategyName(config) : draft.name}
                onChange={(e) => change({ name: e.target.value })}
              />
            </label>
            <div className="library-code">
              <Suspense fallback={<Loading label={tr('正在加载编辑器')} />}>
                <Editor wrap config={draft} info={info} handle={editor} onEdit={(code) => change({ code })} />
              </Suspense>
              <CodeInfo validation={check?.error ?? null} operators={() => setTool('operators')} />
            </div>
            <div className="row library-editor-tools">
              <button
                type="button"
                className="button compact"
                aria-haspopup="dialog"
                onClick={() => setTool('grid')}
              >
                <Grid2x2 size={15} />
                {tr('编辑网格')}
              </button>
              <span className="subtle">{tr('{0} 组参数', countGrid(draft.axes))}</span>
              <button
                type="button"
                className="button compact end"
                aria-haspopup="dialog"
                onClick={() => setTool('settings')}
              >
                <SlidersHorizontal size={15} />
                {tr('回测配置')}
              </button>
            </div>
          </div>
          <Actions close={close}>
            <Button type="submit" className="arc-ui button primary" disabled={!name}>
              {tr('保存')}
            </Button>
          </Actions>
        </form>
      </Modal>
      {tool === 'grid' && <GridForm config={draft} info={info} focus={0} apply={apply} close={closeTool} />}
      {tool === 'settings' && (
        <Settings
          config={draft}
          datasets={[...info.datasets, ...(info.draftDatasets ?? [])]}
          curves={info.riskFreeCurves}
          onCurveImported={onCurveImported}
          apply={apply}
          close={closeTool}
        />
      )}
      {tool === 'operators' && (
        <OperatorList
          info={info}
          close={closeTool}
          insert={(text) => {
            closeTool()
            requestAnimationFrame(() => editor.current?.insert(text))
          }}
        />
      )}
    </>
  )
}
