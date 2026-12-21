import { Children, cloneElement, createElement, isValidElement, type ReactElement,type ReactNode } from 'react';
import type { Layout } from '../Surface';

export type ElementProps=Record<string,unknown>&{children?:ReactNode};
export type Item=ReactElement<ElementProps>;
export function elements(children:ReactNode) {
  const output:Item[]=[];
  Children.forEach(children,child=>{if(isValidElement<ElementProps>(child))output.push(child)});
  return output;
}
export function inside(item:Item) {return elements(item.props.children)}
export function replace(item:Item,children:ReactNode[],props?:ElementProps) {
  return cloneElement(item,props,...children);
}
/** With asChild, even an undefined child attribute hides the primitive's
 * dynamic value. Let the primitive own its trigger/control relationship. */
export function asTrigger(button:Item,children:ReactNode[],extra?:ElementProps):Item {
  const props={...button.props,...extra,key:button.key} as ElementProps;
  for(const name of ['id','aria-expanded','aria-controls','aria-haspopup'])delete props[name];
  return createElement(button.type,props,...children) as Item;
}
export function tree({nodes}:Layout){
  function children(id:number):number[]{
    return nodes[id].slice(3).filter((x):x is number=>typeof x==='number');
  }
  function* walk(id:number):Generator<number> {
    yield id;
    for(const child of children(id))yield* walk(child);
  }
  function text(id:number):string{
    const [tag,,attrs,...content]=nodes[id];
    if(tag==='svg'||tag==='canvas'||attrs?.['aria-hidden']==='true')return '';
    return content.map(x=>typeof x==='string'?x:text(x)).join('');
  }
  const event=(id:number)=>String(nodes[id][2]?.['data-event']||'');
  const css=(id:number)=>nodes[id][1];
  const attr=(id:number,name:string)=>String(nodes[id][2]?.[name]??'');
  return {children,walk,text,event,css,attr};
}

