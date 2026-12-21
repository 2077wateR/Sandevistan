import { description, templateCode } from './display.ts'
import { tr, locale } from './i18n.ts'
import { useEffect, useRef } from 'react'
import { Compartment, EditorState, Transaction } from '@codemirror/state'
import {
  EditorView,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
  tooltips,
} from '@codemirror/view'
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands'
import {
  autocompletion,
  completionKeymap,
  closeBrackets,
  closeBracketsKeymap,
  type CompletionContext,
} from '@codemirror/autocomplete'
import { bracketMatching, syntaxHighlighting, HighlightStyle } from '@codemirror/language'
import { tags as t } from '@lezer/highlight'
import { python } from '@codemirror/lang-python'
import type { Bootstrap, Config } from './model.ts'

const syntax = HighlightStyle.define([
  { tag: t.comment, color: 'var(--comment)' },
  { tag: [t.keyword, t.operator, t.definitionOperator], color: 'var(--code-op)' },
  { tag: [t.name, t.variableName], color: 'var(--code-name)' },
  {
    tag: [t.function(t.variableName), t.standard(t.variableName)],
    color: 'var(--code-fn)',
    fontWeight: '550',
  },
  { tag: [t.string, t.number], color: 'var(--code-val)' },
  { tag: [t.paren, t.squareBracket], color: 'var(--muted)' },
])

export type EditorMethods = { insert: (text: string) => void; focus: () => void }
type Props = {
  config: Config
  info: Bootstrap
  onEdit: (text: string) => void
  handle: React.RefObject<EditorMethods | null>
  full?: boolean
  wrap?: boolean
}
const languageAttributes = new Compartment()
const editorAttributes = () =>
  EditorView.contentAttributes.of({
    'aria-label': tr('因子策略代码'),
    spellcheck: 'false',
    tabindex: '0',
  })

export default function Editor(props: Props) {
  const displayed = templateCode(props.config.code, props.info.templates)
  const root = useRef<HTMLDivElement>(null)
  const view = useRef<EditorView | null>(null)
  const current = useRef({ ...props, displayed })
  current.current = { ...props, displayed }
  useEffect(() => {
    function suggest(ctx: CompletionContext) {
      const token = ctx.matchBefore(/\w*/)
      if (!token || (token.from === token.to && !ctx.explicit)) return null
      const { config, info } = current.current
      return {
        from: token.from,
        options: [
          ...['buy', 'sell', 'stop_loss', 'take_profit', 'max_hold_days'].map((label) => ({
            label,
            type: 'keyword',
            detail: tr('条件交易'),
          })),
          { label: 'portfolio', type: 'keyword', detail: tr('组合构建') },
          {
            label: 'long_top_k',
            type: 'function',
            detail: tr('Top K 多头'),
            apply: 'long_top_k(score, k=10, rebalance_every=5)',
          },
          {
            label: 'long_short',
            type: 'function',
            detail: tr('按比例多空'),
            apply: 'long_short(score, long_pct=0.10, short_pct=0.15, rebalance_every=5)',
          },
          ...config.axes.map((a) => ({ label: a.name, type: 'variable', detail: tr('网格参数') })),
          ...info.fields.map((f) => ({ label: f, type: 'property', detail: tr('行情字段') })),
          ...Object.entries(info.functions).map(([label, [, detail]]) => ({
            label,
            type: 'function',
            detail: description(detail),
            apply: (v: EditorView, _: unknown, from: number, to: number) =>
              v.dispatch({
                changes: { from, to, insert: label + '()' },
                selection: { anchor: from + label.length + 1 },
              }),
          })),
        ],
      }
    }
    const v = new EditorView({
      parent: root.current!,
      state: EditorState.create({
        doc: current.current.displayed,
        extensions: [
          lineNumbers(),
          current.current.wrap ? EditorView.lineWrapping : [],
          history(),
          drawSelection(),
          highlightActiveLine(),
          highlightActiveLineGutter(),
          // Keep the editable surface as the keyboard target when the code pane scrolls horizontally.
          languageAttributes.of(editorAttributes()),
          python(),
          bracketMatching(),
          closeBrackets(),
          syntaxHighlighting(syntax),
          // Escape the clipped workbench card, but keep popups inside native dialogs.
          tooltips({ parent: root.current!.closest('dialog') ? undefined : document.body }),
          autocompletion({ override: [suggest], icons: false, activateOnTypingDelay: 150 }),
          keymap.of([...closeBracketsKeymap, ...completionKeymap, ...defaultKeymap, ...historyKeymap]),
          EditorView.updateListener.of((u) => {
            if (u.docChanged) {
              const text = u.state.doc.toString()
              if (current.current.displayed !== text) current.current.onEdit(text)
            }
          }),
        ],
      }),
    })
    view.current = v
    const handle = current.current.handle
    handle.current = {
      focus: () => v.focus(),
      insert: (text) => {
        v.dispatch(v.state.replaceSelection(text))
        v.focus()
      },
    }
    if (current.current.full) v.focus()
    return () => {
      v.destroy()
      view.current = null
      handle.current = null
    }
  }, [])
  useEffect(() => {
    const v = view.current
    if (v && v.state.doc.toString() !== displayed)
      v.dispatch({
        changes: { from: 0, to: v.state.doc.length, insert: displayed },
        annotations: Transaction.addToHistory.of(false),
      })
  }, [displayed])
  useEffect(() => {
    view.current?.dispatch({ effects: languageAttributes.reconfigure(editorAttributes()) })
  }, [locale])
  return <div ref={root} className={'editor' + (props.full ? ' full' : '')} />
}
