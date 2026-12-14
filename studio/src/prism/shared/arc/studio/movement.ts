import { useLayoutEffect, useRef, type RefObject } from 'react';

type Bounds = Map<string, DOMRect>;
const easing='cubic-bezier(.2,.8,.2,1)';
const changeable=/^(?:project-board|kanban-board|selection-toolbar|product-listing|inbox-triage|team-directory|feature-voting|feedback-board|agent-gallery|product-detail|exploded-view|presence-stack|lead-scoring|small-multiples)$/;
function animateHero(root:HTMLElement,signup:boolean,records:Animation[]){
  const heading=root.querySelector('h1');
  if(!heading)return;
  const enter=(el:Element|null,delay:number,duration:number,blur=0)=>{
    if(!el)return;
    records.push(el.animate([{opacity:0,filter:'blur('+blur+'px)',translate:'0 6px'},{opacity:1,filter:'blur(0)',translate:'0 0'}],
      {duration,delay,easing:'cubic-bezier(.16,.72,.18,1)',fill:'backwards'}));
  };
  heading.querySelectorAll(':scope > span > span').forEach((word,i)=>
    enter(word,signup?60*(i+1):100+64*i,signup?800:900,signup?6:8));
  const paragraph=heading.nextElementSibling;
  const controls=paragraph?.nextElementSibling ?? null;
  enter(paragraph,signup?300:340,signup?700:800,4);
  enter(controls,signup?420:440,signup?700:800);
  enter(controls?.nextElementSibling ?? null,signup?540:520,signup?700:800);
  if(signup)return;
  const field=Array.from(root.querySelectorAll<HTMLElement>('div[aria-hidden=true]')).find(n=>
    n.children.length===8 && n.firstElementChild?.tagName==='SPAN');
  if(!field)return;
  const rays=[[-38,-34,19,4],[-24,-21,23,11],[-9,-11,29,6],[2,-1,17,2],[13,15,25,17],[25,29,27,15],[38,34,21,8]];
  for(const [i,node]of Array.from(field.children).slice(1).entries()){
    const [start,end,duration,delay]=rays[i];
    const strength=Number(getComputedStyle(node).opacity);
    records.push(node.animate([
      {transform:'rotate('+start+'deg) scaleY(.92)',opacity:strength*.7},
      {transform:'rotate('+end+'deg) scaleY(1.05)',opacity:strength}
    ],{duration:duration*1000,delay:-delay*1000,direction:'alternate',iterations:Infinity,easing:'ease-in-out'}));
  }
  enter(field,100,2200);
  enter(field.nextElementSibling,380,1400);
}

/** Capture positions before React changes the view. Only moved, matching
 * controls animate. Keep keyboard focus and hit targets on the actual nodes. */
export function useStudioMotion(host:RefObject<HTMLDivElement|null>,name:string,index:number,reduced:boolean){
  const old=useRef<Bounds>(new Map());
  const entered=useRef(false);
  useLayoutEffect(()=>{
    const root=host.current;
    if(!root || reduced || !root.animate)return;
    const records:Animation[]=[];
    const signal=new AbortController();
    const controls=()=>Array.from(root.querySelectorAll<HTMLElement>('[data-event]'));
    if(changeable.test(name)){
      for(const el of controls()){
        const box=old.current.get(el.dataset.event!);
        if(!box||!el.offsetWidth)continue;
        const end=el.getBoundingClientRect();
        const dx=box.x-end.x,dy=box.y-end.y;
        if(Math.abs(dx)+Math.abs(dy)<1||Math.abs(dy)>innerHeight)continue;
        records.push(el.animate([{translate:dx+'px '+dy+'px'},{translate:'0 0'}],{duration:390,easing}));
      }
      old.current.clear();
      const before=()=>{
        const next:Bounds=new Map();
        for(const el of controls()){
          if(el.offsetWidth&&el.offsetHeight)next.set(el.dataset.event!,el.getBoundingClientRect());
        }
        old.current=next;
      };
      root.addEventListener('click',before,{capture:true,signal:signal.signal});
      root.addEventListener('drop',before,{capture:true,signal:signal.signal});
    }
    if(name==='hero-aurora'||name==='hero-signup'){
      if(!root.dataset.view)animateHero(root,name==='hero-signup',records);
    }
    if(entered.current && root.dataset.view){
      for(const el of root.querySelectorAll<HTMLElement>('[role=menu],[role=listbox],[role=dialog]')){
        if(!el.offsetWidth||el.getAttribute('aria-hidden')==='true')continue;
        const panel=el.getBoundingClientRect();
        const side=panel.height>innerHeight*.7&&panel.width<innerWidth*.8;
        if(side) records.push(el.animate([{translate:(panel.x<10?'-100%':'100%')+' 0'},{translate:'0 0'}],
          {duration:360,easing}));
      }
    }
    entered.current=true;
    return ()=>{signal.abort();for(const animation of records)animation.cancel()};
  },[host,name,index,reduced]);
};
