'use client';

import {
  createElement, useEffect, useId, useLayoutEffect, useMemo, useRef, useState,
  type CSSProperties, type ReactNode, type MouseEvent as ReactMouseEvent,
  type KeyboardEvent as ReactKeyboardEvent, type FormEvent,
} from 'react';
import { LayoutGroup, MotionConfig, motion, useReducedMotion } from 'motion/react';
import { motionTokens } from '../free/motion-tokens';
import { Illustration, type Painter } from './Illustration';
import { useStudioMotion } from './movement';
import { useStudioGestures } from './gestures';
import type { Controls, Feature, Field } from './features/contract';
import { segments } from './features/Segments';
import './surface.css';
import './features/features.css';

type Attributes = Record<string, string | number | boolean>;
// Children are text or references to earlier records. Repeated marks, icons and
// rows share a single definition. IDs are allocated separately for each mount.
type Part = [tag: string, style: string, attrs: Attributes | null, ...children: (string | number)[]];
export interface Layout {
  name: string;
  desktop: number;
  intro?: number;
  introMobile?: number;
  mobile: number;
  actions: Record<string, number>;
  mobileActions?: Record<string, number>;
  /** Additional detail panels reachable after applying a filter or opening a menu. */
  nested?: Record<string, number>;
  mobileNested?: Record<string, number>;
  nodes: Part[];
}

/** Per-instance bindings for derived content such as totals and cart rows.
 * Props and children are fresh for this render. Layout definitions are immutable. */
export type BindPart = (part: {
  tag: string;
  css: string;
  id: number;
  event: string;
  original: () => string;
  selectSegment: (action:string) => void;
  args: Record<string,unknown>;
  children: ReactNode[];
  compact: boolean;
  view: string;
}) => void;

/** Select a sequence of reusable rows before materializing a list or panel. */
export type ComposeParts = (id:number, compact:boolean, view:string) => readonly (string|number)[] | undefined;

export interface ArcAction {
  action: string;
  label: string;
  value?: string | boolean;
  view: string;
}

export interface ArcSurfaceProps {
  className?: string;
  style?: CSSProperties;
  /** Replace sample text by its original visible string. */
  labels?: Readonly<Record<string, string>>;
  /** Replace individual controls or marked content with application components. */
  slots?: Readonly<Record<string, ReactNode>>;
  /** Controlled view, or omit to use the local example state. */
  view?: string;
  defaultView?: string;
  onViewChange?: (view: string) => void;
  onAction?: (event: ArcAction) => void | boolean;
  onFieldChange?: (name: string, value: string | boolean) => void;
  children?: ReactNode;
}

export function readLayout(raw: string): Layout {
  return JSON.parse(raw) as Layout;
}

// The hosted previews adapt to their container, including when embedded in a narrower parent.
const compactWidths:Readonly<Record<string, number>> = {
  'activity-feed':471, 'support-widget':551, 'feature-voting':439, 'media-player':419, 'checkout-live':831,
  'budget-variance':895, 'eval-suite':895, 'pricing-calculator':895, 'usage-billing':895,
  'mrr-waterfall':895, 'journey-flow':895, 'line-replay':895, 'agent-orchestrator':895
};

const overlaySelector = '[role="dialog"],[role="alertdialog"],[role="menu"],[role="listbox"]:not([data-embedded])';
const focusable = 'button:not(:disabled),input:not(:disabled),textarea,select,a[href],[tabindex="0"],[role=menuitem]';
const fields = 'input,textarea,select,[contenteditable=true]';
const clickable = '[data-event],[role=menuitem],[role=menuitemradio],[role=menuitemcheckbox],[role=option],button,a';
const selectedAttribute = ['aria-selected','aria-checked','aria-pressed','aria-expanded'] as const;
const isKey = (e: ReactKeyboardEvent, ...keys: string[]) => keys.includes(e.key) && !e.nativeEvent.isComposing;
const userText = (el: Element) => el.getAttribute('aria-label') || (el as HTMLElement).innerText?.trim() || el.textContent?.trim() || '';
const normalize = (value: string) => value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0,54);
const visible = (el: HTMLElement) => !!el.getClientRects().length && !el.closest('[inert],[hidden]');
const idProps = new Set(['id','htmlFor','aria-labelledby','aria-controls','aria-owns','aria-details','aria-describedby','aria-activedescendant']);
const isMenuItem = (el: Element) => el.matches('[role=menuitem],[role=menuitemradio],[role=menuitemcheckbox],[role=option]');
const closeIntent = /^(close|cancel|dismiss|done|back|go back|return to|reset|clear all|show all|collapse|exit|hide details|restore|restart|undo)\b/i;

function matchAction(actions: Layout['actions'], key: string) {
  if (Object.hasOwn(actions, key)) return key;
  // Counts and amounts in accessible names can change after a filter or sort.
  const stem = key.split(/-\d/)[0];
  const options = Object.keys(actions).filter(k => k.split(/-\d/)[0] === stem);
  return stem.length > 4 && options.length === 1 ? options[0] : '';
}

// Fixed-coordinate SVG labels, selection handles and canvas particles share
// one artboard. Scale only this layer when the surrounding grid changes width.
function PlotFrame({size,margin,children}:{size:string; margin?:string; children:ReactNode}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width,height] = size.split(' ').map(Number);
  useLayoutEffect(() => {
    const node=ref.current!;
    const resize=() => {
      const scale=node.getBoundingClientRect().width/width;
      node.style.setProperty('--plot-transform',scale===1?'none':'scale('+scale+')');
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(node);
    return () => observer.disconnect();
  },[width]);
  return <div ref={ref} className="arc-plot-frame" style={{aspectRatio:width+'/'+height,margin}}>
    <div style={{width,height}}>{children}</div>
  </div>;
}

export function ArcSurface({ layout, draw, feature, bind, compose, labels, slots, className, style, children,
  view, defaultView = '', onViewChange, onAction, onFieldChange }: ArcSurfaceProps & { layout: Layout; draw?: Painter; feature?: Feature; bind?: BindPart; compose?: ComposeParts }) {
  const host = useRef<HTMLDivElement>(null);
  const key = useId().replace(/[^A-Za-z0-9]/g, '') + '-';
  const [compact, setCompact] = useState(false);
  const [selection, select] = useState(defaultView);
  const active = view ?? selection;
  const [notice, notify] = useState('');
  const [values, setValues] = useState<Record<string,string>>({});
  const [changes, update] = useState<Record<string,boolean>>({});
  const [messages, send] = useState<string[]>([]);
  const opener = useRef<HTMLElement | null>(null);
  const reduced = useReducedMotion();
  const actions = compact ? layout.mobileActions ?? layout.actions : layout.actions;
  const current = matchAction(actions, active);
  const intro = compact ? layout.introMobile : layout.intro;
  const [started,setStarted]=useState(true);
  const playing=started && !reduced && !active && intro!==undefined;
  const index = current ? actions[current] : playing ? intro : compact ? layout.mobile : layout.desktop;
  useStudioMotion(host,layout.name,index,!!reduced);
  useEffect(()=>{
    if (!playing){setStarted(false); return;}
    const delay:Record<string,number> = {'webhook-tester':620,'smart-scheduler':760,'ai-search-bar':1100,
      'ai-chat':1950,'agent-run':2600,'model-arena':1750,'ai-answer':2100,'research-run':2800};
    const timer=setTimeout(()=>setStarted(false),delay[layout.name]??1200);
    return ()=>clearTimeout(timer);
  },[playing,layout.name]);

  useLayoutEffect(() => {
    const node = host.current!;
    const compactWidth = compactWidths[layout.name] ?? 680;
    const resize = () => setCompact(node.clientWidth <= compactWidth);
    resize();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', resize);
      return () => window.removeEventListener('resize', resize);
    }
    const observer = new ResizeObserver(resize);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => notify(''), 2150);
    return () => clearTimeout(timer);
  }, [notice]);

  function change(next: string) {
    if (view === undefined) select(next);
    onViewChange?.(next);
  }

  useLayoutEffect(() => {
    const root = host.current!;
    if (!active) {
      const before = opener.current;
      if (before) {
        const target = before.isConnected ? before : Array.from(root.querySelectorAll<HTMLElement>('[data-event]')).find(e => e.dataset.event === before.dataset.event);
        target?.focus({ preventScroll: true });
        opener.current = null;
      }
      return;
    }
    const popup = Array.from(root.querySelectorAll<HTMLElement>(overlaySelector)).filter(el=>visible(el)&&el.getAttribute('aria-hidden')!=='true').at(-1);
    if (popup) {
      const items = Array.from(popup.querySelectorAll<HTMLElement>(focusable)).filter(visible);
      (items.find(e => e.matches('input,textarea')) ?? items[0] ?? popup).focus({preventScroll:true});
      const dismiss = (e: PointerEvent) => {
        if (!popup.contains(e.target as Node) && !opener.current?.contains(e.target as Node) && !controls.current.dismiss?.()) change('');
      };
      document.addEventListener('pointerdown', dismiss);
      return () => document.removeEventListener('pointerdown', dismiss);
    }
  }, [active, index]);

  useEffect(() => {
    if (!active || view !== undefined && !onViewChange) return;
    const outside = (e: KeyboardEvent) => {
      if(e.defaultPrevented || e.isComposing || e.key !== 'Escape') return;
      const target=e.target as Node;
      if (target===document.body || target===document.documentElement) {
        e.preventDefault();
        change('');
      }
    };
    document.addEventListener('keydown',outside);
    return () => document.removeEventListener('keydown',outside);
  }, [active,view,onViewChange]);

  const controls=useRef<Controls>({});
  const session=useRef(new Map<string,unknown>());
  const onNavigate=useRef(change);
  useLayoutEffect(()=>{onNavigate.current=change});
  useLayoutEffect(()=>{
    if(!feature)return;
    const lifecycle=new AbortController();
    controls.current=feature({
      root:host.current!,signal:lifecycle.signal,session:session.current,view:active,
      name:layout.name,reduced:!!reduced,change:next=>onNavigate.current(next),
      notify,screens:Object.keys(actions)
    }) || {};
    return ()=>{lifecycle.abort();controls.current={}};
  },[index,feature,reduced,active,layout,actions]);

  useEffect(()=>{
    const root=host.current!;
    function valueChanged(event: Event){
      const handle=event.target as HTMLElement;
      const number=(event as CustomEvent<number>).detail;
      onFieldChange?.(handle.dataset.event??'',String(number));
    }
    root.addEventListener('arc-value',valueChanged);
    return ()=>root.removeEventListener('arc-value',valueChanged);
  },[onFieldChange]);

  useStudioGestures(host, layout.name, index, !!reduced);

  function submitMessage() {
    const input = host.current?.querySelector<HTMLTextAreaElement>('textarea');
    const value = input?.value.trim();
    if (!input || !value) return;
    send(prev => [...prev, value]);
    input.value = '';
    input.focus();
    change('');
  }

  function activate(event: ReactMouseEvent<HTMLDivElement>) {
    const control = (event.target as Element).closest<HTMLElement>(clickable);
    if (!control || !host.current?.contains(control)) return;
    if (control.closest('.arc-native-segments')) return;
    if (control.matches('a[data-arc-reference]')) {
      const action=control.dataset.event ?? '';
      if (onAction?.({action,label:userText(control),view:active})===false) event.preventDefault();
      return;
    }
    if (control.matches('a')) event.preventDefault();
    routeAction(control,event.shiftKey);
  }

  function routeAction(control:HTMLElement,shiftKey=false) {
    if (!host.current) return;
    if (playing) setStarted(false);
    const label = userText(control);
    const action = control.dataset.event || normalize(label);
    if (!action || control.getAttribute('aria-disabled') === 'true') return;
    if (onAction?.({action, label, view: active}) === false) return;
    if (controls.current.activate?.(action,control,label)) return;
    if (control.matches(fields) && (action !== 'search' || !Object.hasOwn(actions,action) || active === 'search')) return;
    if (draw && /^(?:zoom-in|zoom-out|fit-all-accounts|show-the-whole-studio|reset-view|live-pause)$/.test(action)) return;
    const next = matchAction(actions, action);
    const chosen = selectedAttribute.find(k => control.hasAttribute(k));
    if (next && active === next && (chosen === 'aria-selected' || control.matches('[role=tab],[role=radio]'))) return;
    if (next) {
      if (!active) opener.current = control;
      change(active === next ? '' : next);
      return;
    }
    const dialog = control.closest(overlaySelector);
    if (layout.name === 'emoji-picker' && dialog && /\p{Extended_Pictographic}/u.test(control.textContent ?? '')) {
      const input = host.current.querySelector('textarea');
      if (input) {
        input.value += control.textContent?.trim() ?? '';
        setValues(v => ({ ...v, [input.dataset.event!]: input.value }));
      }
      if (!shiftKey) change('');
      return;
    }
    if (isMenuItem(control)) {
      if (active && label) setValues(prev => ({ ...prev, [active]: label.split('\n')[0] }));
      change('');
      return;
    }
    if (active && (closeIntent.test(label) || action === active || chosen && !dialog)) {
      change('');
      return;
    }
    if (/^send( message)?$|^post$|^reply$/i.test(label) && host.current.querySelector('textarea')) {
      submitMessage();
      return;
    }
    if (/^copy\b/i.test(label)) {
      const value = control.parentElement?.querySelector('pre,code')?.textContent || host.current.querySelector('pre,code')?.textContent;
      if (value && navigator.clipboard) navigator.clipboard.writeText(value).then(() => notify('Copied'), () => notify('Copy unavailable'));
      else notify('Select text to copy');
      return;
    }
    if (chosen) {
      update(prev => {
        const result = {...prev};
        if (control.matches('[role=tab],[role=radio]')) {
          for (const peer of control.parentElement?.querySelectorAll<HTMLElement>('[data-event]') ?? []) {
            if (peer.dataset.event) result[peer.dataset.event] = false;
          }
        }
        result[action] = control.getAttribute(chosen) !== 'true';
        return result;
      });
    }
  }

  function keydown(e: ReactKeyboardEvent<HTMLDivElement>) {
    if (e.defaultPrevented || e.nativeEvent.isComposing || (e.key === 'Enter' && e.nativeEvent.keyCode === 229)) return;
    const target = e.target as HTMLElement;
    if (controls.current.keydown?.(e.nativeEvent)) {e.preventDefault();return;}
    if (isKey(e,'Escape') && active) { e.preventDefault(); change(''); return; }
    if ((e.metaKey || e.ctrlKey) && isKey(e, 'k', 'K')) {
      const field = host.current?.querySelector<HTMLElement>('input[type=search],input[placeholder*=Search],button[data-event^=search]');
      if (field) { e.preventDefault(); field.focus(); if (field.tagName === 'BUTTON' || field.dataset.event==='search') field.click(); }
    }
    if (target.matches('textarea') && !e.shiftKey && isKey(e,'Enter') && /^(ai-chat|ai-composer|emoji-picker)$/.test(layout.name)) {
      e.preventDefault(); submitMessage(); return;
    }
    const parent = target.closest<HTMLElement>('[role=tablist],[role=radiogroup],[role=dialog],[role=menu],[role=listbox]');
    if (parent && (isKey(e,'Tab') || (!target.matches(fields) && isKey(e,'ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End')))) {
      if (isKey(e,'Tab') && !parent.matches('[role=dialog]')) return;
      const options = Array.from(parent.querySelectorAll<HTMLElement>(focusable+', [role=tab], [role=radio]')).filter(visible);
      const count = options.length;
      if (count) {
        const step = e.shiftKey || isKey(e,'ArrowLeft','ArrowUp') ? -1 : 1;
        const next = isKey(e,'Home') ? 0 : isKey(e,'End') ? count-1 : (options.indexOf(target)+count+step)%count;
        e.preventDefault(); options[next].focus();
        if (options[next].matches('[role=radio],[role=tab]')) options[next].click();
      }
    }
    if (!target.matches('button,input,textarea,select,a,[contenteditable]') && target.matches(clickable) && isKey(e,'Enter',' ')) {
      e.preventDefault(); target.click();
    }
  }

  function input(e: FormEvent<HTMLDivElement>) {
    const target = e.target as HTMLInputElement;
    const name = target.dataset.event ?? target.getAttribute('aria-label') ?? '';
    if (!target.matches(fields)) return;
    const value = target.type === 'checkbox' ? target.checked : target.value ?? target.textContent ?? '';
    onFieldChange?.(name, value);
    if (controls.current.input?.(name,target as Field)) return;
    if (typeof value !== 'string') return;
    if (target.matches('textarea')) {
      const button = host.current?.querySelector('[data-event^="send-message"]');
      button?.setAttribute('aria-disabled',String(!value.trim()));
    }
    if (target.type === 'search' || /search|filter|find-a-person/.test(name)) {
      const scope = target.closest(overlaySelector) || host.current;
      for (const row of scope?.querySelectorAll<HTMLElement>('tbody tr,[role=option], [role=menuitem], [role=menuitemradio], [role=listitem], li') ?? []) {
        row.hidden = !!value && !(row.textContent+' '+userText(row)).toLowerCase().includes(value.toLowerCase());
      }
    }
  }

  const currentRoute=useRef(routeAction);
  useLayoutEffect(()=>{currentRoute.current=routeAction});
  const content = useMemo(() => {
    function selectSegment(event:string){
      const el=host.current?.querySelector<HTMLElement>('.arc-native-segments [data-event="'+CSS.escape(event)+'"]');
      if(el)currentRoute.current(el);
    }
    function textOf(id:number|string):string {
      if (typeof id==='string')return id;
      const [tag,,attrs,...children]=layout.nodes[id];
      if (attrs?.['aria-hidden']==='true'||tag==='svg'||tag==='canvas')return '';
      return children.map(textOf).join('');
    }
    function build(id: number | string, order = 0): ReactNode {
      if (typeof id === 'string') return labels && Object.hasOwn(labels,id) ? labels[id] : id;
      const [tag, css, attrs, ...items] = layout.nodes[id];
      const props: Record<string, unknown> = { ...attrs, className: css || undefined, key: id===index&&layout.name.endsWith('-range') ? String(compact) : order };
      for (const [k,v] of Object.entries(attrs ?? {})) {
        if (typeof v !== 'string') continue;
        if (idProps.has(k)) props[k] = v.replaceAll('@', key);
        else if (k === 'href' && v.startsWith('#@')) props[k] = v.replace('#@', '#' + key);
        else if (v.includes('url(#@')) props[k] = v.replaceAll('url(#@', 'url(#'+key);
        if (labels && ['title','aria-label','alt','placeholder','defaultValue'].includes(k) && Object.hasOwn(labels,v)) props[k] = labels[v];
      }
      const event = attrs?.['data-event'] as string | undefined;
      if (event && slots && Object.hasOwn(slots,event)) return <span key={order}>{slots[event]}</span>;
      if (event && Object.hasOwn(changes,event)) {
        const attr = selectedAttribute.find(k => k in props);
        if (attr) props[attr] = String(changes[event]);
        props['data-changed'] = String(changes[event]);
      }
      if (event && Object.hasOwn(values,event)) {
        if (tag === 'textarea' || tag === 'input') props.defaultValue = values[event];
        else if (tag === 'button') return createElement(tag,props,values[event]);
      }
      if (tag === 'canvas') return <Illustration {...attrs} key={order} name={layout.name} className={css} action={active} draw={draw} />;
      if (tag === 'form') props.onSubmit = (e: FormEvent<HTMLFormElement>) => {
        e.preventDefault();
        if (controls.current.submit) controls.current.submit(e.currentTarget);
        else submitMessage();
      };
      if (props.contentEditable) props.suppressContentEditableWarning = true;
      if (tag === 'button' && !props['aria-label'] && !items.length && !props.title) props['aria-label'] = event?.replaceAll('-',' ');
      const nodes = (compose?.(id,compact,active) ?? items).map(build);
      bind?.({tag,css,id,event:event??'',selectSegment,original:()=>textOf(id),args:props,children:nodes,compact,view:active});
      if (tag==='div'&&props.role==='group'&&props['aria-label']&&Object.keys(props).every(k=>['aria-label','role','className','key'].includes(k))) {
        const native=segments(nodes,props,selectSegment);
        if(native)return native;
      }
      const element=createElement(tag,props,...nodes);
      const plane=attrs?.['data-arc-plane'];
      if (plane) return <PlotFrame key={order+"-"+String(plane)} size={String(plane)} margin={String(attrs?.['data-plane-margin'] || '0')}>{element}</PlotFrame>;
      return element;
    }
    return build(index);
  }, [layout,index,active,key,labels,slots,values,changes,draw,compact,bind,compose]);

  return <MotionConfig reducedMotion="user">
    <LayoutGroup id={key}>
      <div className={['arc-ui','arc-studio',className].filter(Boolean).join(' ')} style={style}
        data-arc-surface={layout.name} data-intro={playing || undefined} data-compact={compact || undefined} data-view={active || undefined} ref={host}
        onClick={activate} onKeyDown={keydown} onInput={input}>
        {content}
        {children}
        {messages.length > 0 && <div className="arc-studio-messages" role="log">
          {messages.map((text,i) => <motion.p key={i} initial={{opacity:0,y:8}} animate={{opacity:1,y:0}}
            transition={motionTokens.spring.snappy}>{text}</motion.p>)}
        </div>}
        {notice && <div className="arc-studio-notice" role="status">{notice}</div>}
      </div>
    </LayoutGroup>
  </MotionConfig>;
}
