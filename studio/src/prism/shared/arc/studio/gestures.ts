import { useLayoutEffect, useRef, type RefObject } from 'react';
import {attachPanel} from './features/panel';

const clamp = (n: number, min = 0, max = 1) => Math.min(max, Math.max(min, n));
const slider = '[role="slider"]';

function attachSliders(host: HTMLElement, signal: AbortSignal) {
  const handles = Array.from(host.querySelectorAll<HTMLElement>(slider));
  for (const item of handles) {
    if(item.dataset.composite)continue;
    const min = Number(item.getAttribute('aria-valuemin') || 0);
    const max = Number(item.getAttribute('aria-valuemax') || 100);
    const original = Number(item.getAttribute('aria-valuenow') || 0);
    const sample = item.getAttribute('aria-valuetext') || '';
    const step = max >= 10000 ? 1000 : max <= 1 ? .01 : 1;
    const vertical = item.getAttribute('aria-orientation') === 'vertical';
    let current = original;
    function span() {
      const rect = item.parentElement!.getBoundingClientRect();
      return Math.max(40, vertical ? rect.height : rect.width);
    }
    function update(n: number) {
      current = clamp(Math.round(n/step)*step, min, max);
      const fraction = (current - original) / Math.max(max - min, .01);
      const delta = fraction * span();
      item.style.translate = vertical ? '0 ' + -delta + 'px' : delta + 'px 0';
      item.setAttribute('aria-valuenow', String(current));
      const text = sample.includes('€') ? '€' + current / 1000 + 'k' : sample.includes('%') ? current+'%' : String(current);
      item.setAttribute('aria-valuetext',text);
      if (sample) {
        for (const el of host.querySelectorAll<HTMLElement>('output,span,strong')) {
          if (el.childElementCount || !el.textContent) continue;
          if (el.textContent.trim() === sample || el.dataset.bound === item.dataset.event) {
            el.dataset.bound = item.dataset.event;
            el.textContent = text;
          }
        }
      }
      item.dispatchEvent(new CustomEvent('arc-value',{bubbles:true,detail:current}));
    }
    let start = 0, initial = 0;
    item.addEventListener('pointerdown', e => {
      if (e.button) return;
      item.setPointerCapture(e.pointerId);
      start = vertical ? -e.clientY : e.clientX;
      initial = current;
      item.focus({preventScroll:true});
    }, {signal});
    item.addEventListener('pointermove', e => {
      if (!item.hasPointerCapture(e.pointerId)) return;
      const dx = (vertical ? -e.clientY : e.clientX) - start;
      update(initial + dx / span() * (max-min));
    }, {signal});
    item.addEventListener('keydown', e => {
      const keys: Record<string, number> = {Home:min, End:max, ArrowUp:current+step, ArrowRight:current+step,
        ArrowDown:current-step, ArrowLeft:current-step, PageUp:current+10*step, PageDown:current-10*step};
      if (!Object.hasOwn(keys,e.key)) return;
      e.preventDefault(); e.stopPropagation(); update(keys[e.key]);
    }, {signal});
  }
}

function attachManifesto(host: HTMLElement, signal: AbortSignal) {
  const words = Array.from(host.querySelectorAll<HTMLElement>('p span')).filter(el =>
    el.children.length === 3 && el.firstElementChild?.textContent === el.lastElementChild?.textContent);
  const sticky = Array.from(host.querySelectorAll<HTMLElement>('div')).find(el => getComputedStyle(el).position === 'sticky');
  const section = sticky?.parentElement;
  if (!sticky || !section || !words.length) return;
  let frame = 0;
  function update() {
    frame = 0;
    const sectionRect = section!.getBoundingClientRect();
    const offset = parseFloat(getComputedStyle(sticky!).top) || 0;
    const progress = clamp((offset - sectionRect.top) / Math.max(1,sectionRect.height-sticky!.offsetHeight));
    for (const [i,word] of words.entries()) {
      const amount = clamp(progress * (words.length+2) - i);
      const [first,second,third] = Array.from(word.children) as HTMLElement[];
      first.style.opacity = String(.16 * (1-amount));
      second.style.opacity = String(Math.sin(Math.PI*amount));
      third.style.opacity = String(amount);
    }
  }
  const request = () => { if (!frame) frame = requestAnimationFrame(update); };
  window.addEventListener('scroll',request,{signal,capture:true,passive:true});
  window.addEventListener('resize',request,{signal});
  signal.addEventListener('abort', () => cancelAnimationFrame(frame));
  update();
}

function initialScroll(root: HTMLElement, signal: AbortSignal) {
  // Keep the last message, the morning or the current week in view on first
  // render. Defer the second measurement until the variable fonts resolve.
  const nodes = Array.from(root.querySelectorAll<HTMLElement>('[data-scroll-origin]'));
  if (!nodes.length) return;
  function place() {
    if (signal.aborted) return;
    for (const node of nodes) {
      switch (node.dataset.scrollOrigin) {
        case 'timeline': node.scrollLeft = Math.max(0, Math.round((root.clientWidth<=680 ? 906 : 1100) - node.clientWidth/2)); break;
        case 'week': node.scrollTop = 7*52 + (root.clientWidth <= 680 ? 40 : 44); break;
        case 'thread': node.scrollTop = Math.round((node.scrollHeight-node.clientHeight)*.403); break;
        case 'end': node.scrollTop = node.scrollHeight; break;
      }
    }
  }
  place();
  document.fonts?.ready.then(() => {
    if (signal.aborted) return;
    requestAnimationFrame(() => {if (!signal.aborted) requestAnimationFrame(place);});
  });
}

export function useStudioGestures(host: RefObject<HTMLDivElement | null>, name: string, state: number,
  reduced: boolean) {
  const sizes=useRef(new Map<string,number>());
  useLayoutEffect(() => {
    const root = host.current;
    if (!root) return;
    const controller = new AbortController();
    const {signal} = controller;
    initialScroll(root, signal);
    attachPanel(root,signal,sizes.current);
    if (root.querySelector(slider)) attachSliders(root, signal);
    if (name === 'manifesto-scroll') attachManifesto(root,signal);
    return () => controller.abort();
  }, [host, name, state, reduced]);
}
