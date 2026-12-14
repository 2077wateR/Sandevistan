'use client';

import { useLayoutEffect, useRef } from 'react';
import type { CanvasHTMLAttributes } from 'react';

export interface Plot {
  ctx: CanvasRenderingContext2D;
  host: HTMLElement;
  width: number;
  height: number;
  dark: boolean;
  inset: boolean;
  elapsed: number;
  paused: boolean;
  action: string;
  cursor: Point | null;
  pan: Point;
  zoom: number;
}
interface Point { x: number; y: number }
export type Painter = (plot: Plot) => void;
interface IllustrationProps extends CanvasHTMLAttributes<HTMLCanvasElement> {
  name: string;
  action: string;
  draw?: Painter;
  'data-inset'?: number;
}

/** Measurements use CSS pixels. Store the backing buffer at device resolution and
 * repaint on zoom, theme or size changes, even while motion is paused. */
export function Illustration({ name, action, draw, ...attrs }: IllustrationProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const inset = !!attrs['data-inset'];
  const viewport = useRef({ x: 0, y: 0, zoom: 1 });
  useLayoutEffect(() => {
    const canvas = ref.current!;
    const painter = draw;
    const ctx = canvas.getContext('2d');
    if (!ctx || !painter) return;
    const host = canvas.closest<HTMLElement>('[data-arc-surface]')!;
    const reduce = matchMedia('(prefers-reduced-motion: reduce)');
    const controller = new AbortController();
    const { signal } = controller;
    const bounds = viewport.current;
    const spinning = /^(activity-terrain|revenue-globe)$/.test(name);
    const zoomable = /^(semantic-zoom|customer-galaxy|market-terminal)$/.test(name);
    const live = /^(realtime-stream|hero-signup|sankey-flow|funnel-chart|revenue-globe)$/.test(name);
    let visible = true;
    let cursor: Point | null = null;
    let drag: Point | null = null;
    let anchor: Point | null = null;
    let initialDistance = 0;
    const touches = new Map<number, Point>();
    let elapsed = 0;
    let previous = 0;
    let handle = 0;
    const tour = name === 'semantic-zoom' && action.startsWith('take-the-tour');
    let lastViewport = '';
    let glide: { start: number; from: typeof bounds; to: typeof bounds } | undefined;
    function fly(x: number, y: number, zoom: number) {
      const to = {x, y, zoom: Math.min(10, Math.max(.45, zoom))};
      if (reduce.matches) Object.assign(bounds, to);
      else glide = { start: performance.now(), from: {...bounds}, to };
      request();
    }
    function center(p: Point, scale: number) {
      const target = Math.min(10, Math.max(.45, bounds.zoom * scale));
      fly((canvas.clientWidth/2 + bounds.x - p.x) * target/bounds.zoom,
        (canvas.clientHeight/2 + bounds.y - p.y) * target/bounds.zoom, target);
    }
    if (inset) {
      host.addEventListener('arc-viewport', event => {
        Object.assign(bounds,(event as CustomEvent).detail);
        request();
      }, {signal});
    }
    if (tour && !inset) {
      let slide = 0;
      function advance() {
        const [x,y,k] = [[.19,.35,2.1],[.26,.31,4.3],[.71,.68,2.4],[.5,.5,1]][slide%4];
        fly((.5-x)*k*canvas.clientWidth,(.5-y)*k*canvas.clientHeight,k);
        slide++;
      }
      advance();
      const timer = reduce.matches ? 0 : window.setInterval(advance,3100);
      signal.addEventListener('abort', () => {clearInterval(timer); Object.assign(bounds,{x:0,y:0,zoom:1});});
    }
    function request() {
      if (!handle && visible && !document.hidden) handle = requestAnimationFrame(paint);
    }
    function paint(time: number) {
      handle = 0;
      const rect = canvas.getBoundingClientRect();
      const scaled=canvas.closest('.arc-plot-frame');
      const width = scaled?canvas.clientWidth:rect.width;
      const height = scaled?canvas.clientHeight:rect.height;
      if (!width || !height || !ctx || !painter) return;
      const ratio = Math.min(3, window.devicePixelRatio || 1);
      const w = Math.round(width * ratio), h = Math.round(height * ratio);
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const paused = reduce.matches || !!drag || canvas.dataset.flow === 'off' || /^(pause|stop|freeze)/.test(action);
      if (!paused && previous) elapsed += Math.min(64, time - previous);
      previous = time;
      if (glide) {
        const t = Math.min(1, Math.max(0, (time-glide.start)/520));
        const eased = 1-(1-t)**4;
        for (const key of ['x','y','zoom'] as const) bounds[key] = glide.from[key] + (glide.to[key]-glide.from[key])*eased;
        if (t >= 1) glide = undefined;
      }
      if (name === 'semantic-zoom' && !inset && JSON.stringify(bounds) !== lastViewport) {
        lastViewport = JSON.stringify(bounds);
        host.dispatchEvent(new CustomEvent('arc-viewport', {detail: bounds}));
      }
      ctx.save();
      ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const dark = document.documentElement.dataset.theme === 'dark';
      painter({ ctx, width, height, dark, host, action, inset, elapsed, paused, cursor, pan: bounds, zoom: bounds.zoom });
      ctx.restore();
      if ((live && !paused) || glide) request();
    }
    const point = (e: PointerEvent | WheelEvent) => {
      const box = canvas.getBoundingClientRect();
      return {x:e.clientX - box.left, y:e.clientY - box.top};
    };
    const inside = (p: Point) => p.x >= 0 && p.y >= 0 && p.x < canvas.clientWidth && p.y < canvas.clientHeight;
    function zoom(scale: number, pivot?: Point) {
      glide = undefined;
      const old = bounds.zoom;
      bounds.zoom = Math.max(.45, Math.min(8, old * scale));
      if (pivot) {
        bounds.x += (pivot.x - canvas.clientWidth / 2 - bounds.x) * (1 - bounds.zoom / old);
        bounds.y += (pivot.y - canvas.clientHeight / 2 - bounds.y) * (1 - bounds.zoom / old);
      }
      request();
    }
    function overControl(e:Event){
      const node=e.target as Element;
      return !!node.closest('button,a,input,select,textarea,[role=menu],[role=dialog],[role=listbox]')||
        name==='market-terminal'&&!canvas.parentElement?.contains(node);
    }
    if (!inset) {
      host.addEventListener('arc-redraw',request,{signal});
      host.addEventListener('click', e => {
        const button = (e.target as Element).closest<HTMLElement>('[data-event]');
        if (!button) return;
        request();
      }, {signal});
      host.addEventListener('pointermove', e => {
        const p = point(e);
        if(!drag&&overControl(e)){if(cursor){cursor=null;request()}return}
        if(name==='market-terminal'&&inside(p)&&canvas.parentElement)delete canvas.parentElement.dataset.candle;
        if (touches.has(e.pointerId)) touches.set(e.pointerId,p);
        if (touches.size === 2 && zoomable) {
          const [a,b] = Array.from(touches.values());
          const d = Math.max(2,Math.hypot(a.x-b.x,a.y-b.y));
          if (initialDistance) zoom(d/initialDistance,{x:(a.x+b.x)/2,y:(a.y+b.y)/2});
          initialDistance = d;
          drag = anchor = null;
        }
        if (drag) {
          bounds.x += p.x - drag.x;
          bounds.y += p.y - drag.y;
          drag = p;
        }
        cursor = inside(p) ? p : null;
        request();
      }, { signal });
      host.addEventListener('pointerleave', () => { cursor = null; request(); }, { signal });
      if (spinning || zoomable) {
        host.addEventListener('pointerdown', e => {
          if (e.button||overControl(e))return;
          const p = point(e);
          if (inside(p)) {
            glide = undefined;
            drag = anchor = p;
            touches.set(e.pointerId,p);
            host.setPointerCapture(e.pointerId);
          }
        }, {signal});
        const end = (event: Event) => {
          const pointer = event as PointerEvent;
          touches.delete(pointer.pointerId); initialDistance = 0;
          if (anchor && event.type === 'pointerup' && name === 'semantic-zoom') {
            const p = point(pointer);
            if (Math.hypot(anchor.x - p.x, anchor.y - p.y)<5) {
              cursor = p;
              if (host.dataset.mapTarget) host.dataset.mapSelection = host.dataset.mapTarget;
              if (bounds.zoom < 6) center(p, 2.2);
              else host.dispatchEvent(new CustomEvent('arc-task-toggle',{detail:p}));
            }
          }
          anchor = drag = null;
          request();
        };
        for (const ev of ['pointercancel','pointerup','lostpointercapture']) host.addEventListener(ev, end, {signal});
        host.addEventListener('click', e => {
          const control = (e.target as Element).closest<HTMLElement>('[data-event]')?.dataset.event || '';
          if (/^zoom-in/.test(control)) zoom(1.4);
          if (/^zoom-out/.test(control)) zoom(1/1.4);
          if (name === 'revenue-globe') {
            const city = control.match(/^(london|new|tokyo|paris|berlin)/)?.[1];
            if (city) {
              host.dataset.globeCity = city;
              Object.assign(bounds,{x:0,y:0}); elapsed = 0;
            } else if (/^(americas|emea|apac|now)/.test(control)) delete host.dataset.globeCity;
          }
          if (name === 'activity-terrain') {
            const slot = control.match(/^(monday|tuesday|wednesday|thursday|friday|saturday|sunday)-(\d+)-/);
            if (slot) {
              const day = ['monday','tuesday','wednesday','thursday','friday','saturday','sunday'].indexOf(slot[1]);
              const key = slot[2] + ' ' + day;
              if (host.dataset.terrainFocus === key) delete host.dataset.terrainFocus;
              else host.dataset.terrainFocus = key;
              request();
            }
          }
          if (/reset|whole-studio|fit-to|fit-all|recenter/.test(control)) {
            delete host.dataset.terrainFocus;
            delete host.dataset.mapSelection;
            fly(0,0,1);
            request();
          }
        }, {signal});
        host.addEventListener('dblclick', e => {
          if (!zoomable||overControl(e))return;
          const box = canvas.getBoundingClientRect();
          const pivot = {x:e.clientX-box.left, y:e.clientY-box.top};
          if (inside(pivot)) zoom(1.8,pivot);
        }, {signal});
        host.addEventListener('keydown', e => {
          if (!(e.target as Element).closest('[role=application],canvas,[aria-roledescription*="interactive"]')) return;
          if(name==='market-terminal'){
            const chart=canvas.parentElement!;
            if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
              const end=Number(chart.dataset.lastCandle);
              if(!Number.isFinite(end))return;
              const now=Number(chart.dataset.candle??end);
              const by=(e.shiftKey?10:1)*(e.key==='ArrowLeft'?-1:1);
              chart.dataset.candle=String(Math.max(0,Math.min(end,now+by)));
              cursor=null;e.preventDefault();request();return;
            }
            if(['0','Home','Escape'].includes(e.key))delete chart.dataset.candle;
          }
          if (e.key === '+' || e.key === '=') zoom(1.25);
          else if (e.key === '-') zoom(.8);
          else if (e.key === '0' || e.key === 'Home') fly(0,0,1);
          else if (e.key === 'Escape') { if (bounds.zoom>1) zoom(1/2.2); else fly(0,0,1); }
          else if (e.key === 'Enter' && zoomable) center(cursor || {x:canvas.clientWidth/2, y:canvas.clientHeight/2},1.8);
          else if (e.key === 'ArrowDown') bounds.y += 18;
          else if (e.key === 'ArrowUp') bounds.y -= 18;
          else if (e.key === 'ArrowLeft') bounds.x -= 18;
          else if (e.key === 'ArrowRight') bounds.x += 18;
          else return;
          e.preventDefault(); request();
        }, {signal});
      }
      if (zoomable) host.addEventListener('wheel', e => {
        const p = point(e);
        if (overControl(e)||!inside(p)||e.ctrlKey||e.metaKey)return;
        e.preventDefault();
        zoom(Math.exp(-Math.max(-100, Math.min(100, e.deltaY)) * .0035), p);
      }, {passive:false, signal});
    }
    canvas.addEventListener('arc-redraw', request, {signal});
    const observer = new MutationObserver(request);
    observer.observe(document.documentElement, {attributes:true, attributeFilter:['data-theme','data-accent']});
    const resize = new ResizeObserver(request);
    resize.observe(canvas);
    const intersection = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; request(); });
    intersection.observe(canvas);
    reduce.addEventListener('change', request, {signal});
    document.addEventListener('visibilitychange', request, {signal});
    request();
    return () => {
      host.querySelector('[data-arc-chart-hint]')?.remove();
      controller.abort();
      cancelAnimationFrame(handle);
      observer.disconnect(); resize.disconnect(); intersection.disconnect();
    };
  }, [action, name, draw, inset]);
  return <canvas {...attrs} ref={ref} />;
}
