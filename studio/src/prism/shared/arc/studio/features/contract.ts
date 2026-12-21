/** A mounted example can own more than a discrete view. Inputs, menus and
 * gestures always stay within this instance. Only the host may persist data. */
export interface Scope {
  root: HTMLElement;
  name: string;
  signal: AbortSignal;
  reduced: boolean;
  view: string;
  change: (view: string) => void;
  notify: (message:string)=>void;
  screens: readonly string[];
  session: Map<string,unknown>;
}
export type Field = HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement;
export interface Controls {
  dismiss?: () => boolean;
  /** Return true when the feature has handled the action locally. */
  activate?: (key:string, control:HTMLElement, label:string) => boolean | void;
  input?: (name:string, field:Field) => boolean | void;
  submit?: (form:HTMLFormElement) => void;
  keydown?: (event:KeyboardEvent) => boolean | void;
}
export type Feature = (scope:Scope) => void | Controls;

export function later(signal:AbortSignal, action:()=>void, delay:number) {
  const timer=window.setTimeout(() => {if (!signal.aborted) action()},delay);
  signal.addEventListener('abort',()=>clearTimeout(timer),{once:true});
  return timer;
}
export function copyText(value:string, notify:Scope['notify']) {
  if (!value || !navigator.clipboard) return notify('Select the text to copy');
  void navigator.clipboard.writeText(value).then(()=>notify('Copied'),()=>notify('Copy unavailable'));
}
export function fadeIn(element: Element | null, reduced: boolean, duration=210) {
  if (reduced || !element?.animate) return;
  element.animate([{opacity:0,transform:'translateY(5px)',filter:'blur(2px)'},{opacity:1,transform:'none',filter:'blur(0)'}],
    {duration,easing:'cubic-bezier(.2,.8,.2,1)'});
}
export function read<T>(session:Map<string,unknown>, name:string, initial:T):T {
  if(!session.has(name))session.set(name,initial);
  return session.get(name) as T;
}

