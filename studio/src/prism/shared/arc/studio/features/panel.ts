const handleSelector='aside > [role=separator][aria-orientation=vertical][aria-valuenow]';

/** The pane sits at the right edge. Moving its inner edge left grows it.
 * Remember user width across view changes, never share it with another instance. */
export function attachPanel(root:HTMLElement,signal:AbortSignal,sizes:Map<string,number>){
 const handle=root.querySelector<HTMLElement>(handleSelector);
 if(!handle)return;
 const panel=handle.parentElement!;
 const key=handle.getAttribute('aria-label')||'panel';
 const min=Number(handle.getAttribute('aria-valuemin'));
 const max=Number(handle.getAttribute('aria-valuemax'));
 const start=Number(handle.getAttribute('aria-valuenow'));
 let origin:{pointer:number,x:number,width:number}|undefined;
 let value=sizes.get(key)??start;
 const initialWidth=panel.style.width;
 function set(next:number,remember=true){
   const edge=panel.parentElement?.clientWidth||root.clientWidth;
   const limit=Math.max(min,Math.min(max,edge-260));
   value=Math.round(Math.min(limit,Math.max(min,next)));
   handle!.setAttribute('aria-valuenow',String(value));
   handle!.setAttribute('aria-valuetext',value+' pixels');
   panel.style.width=value+'px';
   if(remember)sizes.set(key,value);
 }
 if(sizes.has(key))set(value,false);
 const cancel=()=>{origin=undefined;delete handle.dataset.resizing};
 handle.addEventListener('pointerdown',e=>{
   if(e.button!==0||!e.isPrimary||origin)return;
   origin={pointer:e.pointerId,x:e.clientX,width:value};
   handle.focus({preventScroll:true});
   handle.setPointerCapture(e.pointerId);
   handle.dataset.resizing='true';
 },{signal});
 handle.addEventListener('pointermove',e=>{
   if(origin?.pointer===e.pointerId)set(origin.width+origin.x-e.clientX);
 },{signal});
 handle.addEventListener('lostpointercapture',cancel,{signal});
 handle.addEventListener('pointercancel',cancel,{signal});
 handle.addEventListener('dblclick',()=>set(start),{signal});
 handle.addEventListener('keydown',e=>{
   const step=e.shiftKey?48:16;
   const widths:Record<string,number>={ArrowLeft:value+step,ArrowRight:value-step,Home:max,End:min};
   if(e.key==='Escape'&&origin){
     set(origin.width);cancel();
   }else if(Object.hasOwn(widths,e.key))set(widths[e.key]);else return;
   e.preventDefault();e.stopPropagation();
 },{signal});
 let observer:ResizeObserver|undefined;
 if(typeof ResizeObserver!=='undefined'){
   observer=new ResizeObserver(()=>{if(sizes.has(key))set(sizes.get(key)!,false)});
   observer.observe(root);
 }
 signal.addEventListener('abort',()=>{
   cancel();observer?.disconnect();
   panel.style.width=initialWidth;
   handle.setAttribute('aria-valuenow',String(start));
   handle.removeAttribute('aria-valuetext');
 },{once:true});
}
